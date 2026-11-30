"""BTC minute-bar scalping bot for the agent-fun/bars-replay/v1 protocol.

Speaks newline-delimited JSON on stdin/stdout: the harness sends one hello,
then one batch per minute bar, then done. Every batch is answered with exactly
one reply echoing its seq, carrying at most one order.

Strategy: long-only momentum with scale-out exits. While flat, the bot buys a
fixed notional when the fast EMA sits above the slow EMA, the return over the
last few bars is positive enough, and recent per-bar volatility clears a gate
set above the round-trip cost hurdle. While holding, it banks half of the
position at a first take-profit and a further slice at a second, and sells
the rest on a final take-profit, a stop-loss, a trailing stop under the peak
close since entry, a maximum hold time, or the EMA spread turning negative.
Parameters were tuned on the kit's dev window with a local replay of the
fill model, and sit in the middle of a profitable plateau rather than on a
knife-edge. All decisions use only the bars seen so far; there is no clock,
file, network or environment access, so two runs on the same data produce
byte-identical orders.
"""

import json
import sys

PARAMS = {
    "ema_fast": 12,         # fast EMA span in bars
    "ema_slow": 55,         # slow EMA span in bars
    "mom_bars": 5,          # momentum lookback in bars
    "mom_min_bps": 15.0,    # entry: momentum over mom_bars must exceed this
    "spread_min_bps": 3.0,  # entry: fast/slow EMA spread must exceed this
    "vol_bars": 30,         # volatility lookback in bars
    "vol_min_bps": 1.0,     # entry: mean |1-bar return| must exceed this
    "notional_usd": 400,    # fixed spend per buy, in USDC
    "tp1_bps": 60.0,        # first take-profit versus average cost
    "tp1_frac_pct": 50,     # percent of the entry quantity sold at tp1
    "tp2_bps": 120.0,       # second take-profit versus average cost
    "tp2_frac_pct": 40,     # percent of the entry quantity sold at tp2
    "tp_bps": 160.0,        # take-profit for the remainder versus average cost
    "sl_bps": 50.0,         # stop-loss versus average cost
    "trail_bps": 50.0,      # trailing stop below the peak close since entry
    "trail_arm_bps": 30.0,  # trailing stop arms once the peak is this far up
    "max_hold": 90,         # sell after this many bars in the position
    "cooldown": 15,         # bars to wait after an exit before re-entering
    "max_slippage_bps": 300,
}


class Bot:
    def __init__(self, hello):
        self.symbol = hello["symbols"][0]["symbol"]
        self.price_scale = hello["symbols"][0]["price_scale"]
        self.qty_scale = hello["symbols"][0]["qty_scale"]
        self.quote_scale = hello["capital"]["quote_scale"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup_bars = hello.get("warmup_bars", 0)
        self.closes = []          # close of each bar seen, in USDC (float)
        self.ema_fast = None
        self.ema_slow = None
        self.qty = 0              # held quantity, raw units (from the account)
        self.cost = 0             # cost basis of the held quantity, quote units
        self.entry_bar = -1       # batch index where the position was first seen
        self.entry_qty = 0        # quantity when the position was first seen
        self.last_qty = 0         # quantity seen at the previous batch
        self.partials = 0         # partial sells observed filled on this position
        self.peak_close = 0.0     # highest close since entry
        self.cooldown_until = -1  # no entries at batch indices <= this
        self.next_id = 1
        self.bar_index = -1       # batches answered so far, minus one

    # -- indicator helpers -------------------------------------------------
    def _push_close(self, close):
        self.closes.append(close)
        kf = 2.0 / (PARAMS["ema_fast"] + 1)
        ks = 2.0 / (PARAMS["ema_slow"] + 1)
        if self.ema_fast is None:
            self.ema_fast = close
            self.ema_slow = close
        else:
            self.ema_fast += kf * (close - self.ema_fast)
            self.ema_slow += ks * (close - self.ema_slow)

    def _spread_bps(self):
        if not self.ema_slow:
            return 0.0
        return (self.ema_fast / self.ema_slow - 1.0) * 10000.0

    def _momentum_bps(self):
        k = PARAMS["mom_bars"]
        if len(self.closes) <= k or self.closes[-1 - k] == 0:
            return 0.0
        return (self.closes[-1] / self.closes[-1 - k] - 1.0) * 10000.0

    def _volatility_bps(self):
        k = PARAMS["vol_bars"]
        if len(self.closes) <= k:
            return 0.0
        total = 0.0
        for i in range(len(self.closes) - k, len(self.closes)):
            prev = self.closes[i - 1]
            if prev:
                total += abs(self.closes[i] / prev - 1.0)
        return total / k * 10000.0

    # -- order helpers ------------------------------------------------------
    def _buy(self, cash):
        spend = min(PARAMS["notional_usd"] * 10 ** self.quote_scale, cash)
        if spend < self.min_notional or spend <= 0:
            return None
        cid = "o%d" % self.next_id
        self.next_id += 1
        return {"side": "buy", "client_id": cid, "symbol": self.symbol,
                "notional_quote_units": str(spend),
                "max_slippage_bps": PARAMS["max_slippage_bps"]}

    def _sell(self, qty):
        cid = "o%d" % self.next_id
        self.next_id += 1
        return {"side": "sell", "client_id": cid, "symbol": self.symbol,
                "qty": str(qty),
                "max_slippage_bps": PARAMS["max_slippage_bps"]}

    def _sell_all(self):
        return self._sell(self.qty)

    # -- the per-batch decision ---------------------------------------------
    def on_batch(self, batch):
        self.bar_index += 1
        seq = batch["seq"]
        bar = None
        for b in batch["bars"]:
            if b["symbol"] == self.symbol:
                bar = b
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        held_qty = 0
        held_cost = 0
        for p in account["positions"]:
            if p["symbol"] == self.symbol:
                held_qty = int(p["qty"])
                held_cost = int(p["cost_quote_units"])
        was_holding = self.qty > 0
        self.qty = held_qty
        self.cost = held_cost
        if self.qty > 0 and not was_holding:
            self.entry_bar = self.bar_index
            self.entry_qty = self.qty
            self.partials = 0
            self.peak_close = self.closes[-1] if self.closes else 0.0
        elif self.qty > 0 and self.qty < self.last_qty:
            self.partials += 1  # a partial sell filled since the last batch
        self.last_qty = self.qty
        if self.qty == 0 and was_holding:
            self.cooldown_until = self.bar_index + PARAMS["cooldown"]
        if bar is None:
            return []
        close = int(bar["c"]) / 10 ** self.price_scale
        self._push_close(close)
        if self.qty > 0 and close > self.peak_close:
            self.peak_close = close
        if seq < self.warmup_bars:
            return []

        if self.qty > 0:
            # Average entry price in USDC from the account's cost basis.
            avg_cost = (self.cost / 10 ** self.quote_scale) / \
                       (self.qty / 10 ** self.qty_scale)
            pnl_bps = (close / avg_cost - 1.0) * 10000.0 if avg_cost else 0.0
            peak_bps = (self.peak_close / avg_cost - 1.0) * 10000.0 if avg_cost else 0.0
            # Scale out in two steps: bank a slice of the entry quantity at
            # the first take-profit and another at the second; the rest rides
            # to the final take-profit or another exit. A step counts as done
            # once the account shows a smaller quantity than the last batch.
            if self.partials == 0 and pnl_bps >= PARAMS["tp1_bps"]:
                part = self.entry_qty * PARAMS["tp1_frac_pct"] // 100
                if 0 < part < self.qty:
                    return [self._sell(part)]
            if self.partials == 1 and pnl_bps >= PARAMS["tp2_bps"]:
                part = self.entry_qty * PARAMS["tp2_frac_pct"] // 100
                if 0 < part < self.qty:
                    return [self._sell(part)]
            exit_now = (
                pnl_bps >= PARAMS["tp_bps"]
                or pnl_bps <= -PARAMS["sl_bps"]
                or (peak_bps >= PARAMS["trail_arm_bps"]
                    and close <= self.peak_close * (1.0 - PARAMS["trail_bps"] / 10000.0))
                or self.bar_index - self.entry_bar >= PARAMS["max_hold"]
                or self._spread_bps() < 0.0
            )
            return [self._sell_all()] if exit_now else []

        # Flat: look for an entry once the indicators have enough history.
        need = max(PARAMS["ema_slow"], PARAMS["mom_bars"], PARAMS["vol_bars"]) + 2
        if len(self.closes) < need or self.bar_index <= self.cooldown_until:
            return []
        if (self._spread_bps() > PARAMS["spread_min_bps"]
                and self._momentum_bps() > PARAMS["mom_min_bps"]
                and self._volatility_bps() > PARAMS["vol_min_bps"]):
            order = self._buy(cash)
            return [order] if order else []
        return []


def main():
    bot = None
    out = sys.stdout
    for raw in sys.stdin.buffer:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line.decode("utf-8"))
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
