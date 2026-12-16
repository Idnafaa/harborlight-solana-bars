"""Harborlight: a lighthouse-keeper bot for hourly Solana bars.

The scored window is only seventy-two bars and a prize needs beating an
equal-weight buy-and-hold basket, so Harborlight treats cash as the
default harbour and sails out only as far as the weather allows.

How it sails:
  * A small anchor position in the three deepest majors (SOL, JITOSOL,
    WETH) goes on at the first bar, so an immediate lift is never missed
    entirely, while the memecoin tail is left alone until it proves
    itself.
  * Every eight bars from bar thirteen it re-reads the tape. Each symbol
    is scored on two volatility-normalised drifts (six and eighteen
    bars), a breakout term measuring how close the close sits to its
    trailing day high, and a penalty for downside-only volatility. The
    best three scores clear of a quality floor form the crew.
  * Total exposure is a ramp, not a switch: it follows the share of the
    universe trading above its own twelve-bar EMA, sliding from a tenth
    of capital in a dead tape to two-thirds when breadth is broad. Crew
    weights come from a softmax over scores, capped under the harness
    weight limit.
  * Every holding carries a trailing give-back stop scaled by its own
    hourly volatility and a plain cost stop; a stopped symbol rests for
    six bars before it can be bought again, so a falling knife is not
    caught twice in a row.

Deterministic: only harness bars drive every decision.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars  # noqa: E402

ANCHORS = ("SOL", "JITOSOL", "WETH")
ANCHOR_SHARE = 0.09
FIRST_REVIEW = 13
REVIEW_EVERY = 8
CREW_SIZE = 3
WEIGHT_CAP = 0.235
SCORE_FLOOR = 0.35
W_FAST = 0.55
W_SLOW = 0.45
W_BREAKOUT = 2.2
W_DOWNSIDE = 1.4
SOFTMAX_TEMP = 0.45
EXPOSURE_FLOOR = 0.10
EXPOSURE_CEIL = 0.65
BREADTH_LO = 0.40
BREADTH_HI = 0.90
COST_STOP = 0.045
GIVEBACK_MIN = 0.04
GIVEBACK_VOL_MULT = 3.2
REST_BARS = 6
DUST_SHARE = 0.015
MIN_BUY_UNITS = 15_000_000
SLIPPAGE_BPS = 700


def _ema_last(values, span):
    step = 2.0 / (span + 1)
    level = values[0]
    for value in values[1:]:
        level += step * (value - level)
    return level


def _log_steps(series):
    return [math.log(series[i + 1] / series[i]) for i in range(len(series) - 1)]


class Harborlight:
    def __init__(self):
        self.closes = {}
        self.peaks = {}
        self.resting_until = {}
        self.anchored = False
        self.pending = None
        self.bar = -1

    # -- reading the tape -------------------------------------------------

    def _score(self, symbol):
        series = self.closes.get(symbol) or []
        if len(series) < 7:
            return None
        parts = []
        for span, weight in ((6, W_FAST), (18, W_SLOW)):
            use = min(span, len(series) - 1)
            window = series[-(use + 1):]
            drift = math.log(window[-1] / window[0])
            steps = _log_steps(window)
            vol = statistics.pstdev(steps) * math.sqrt(use) if use > 2 else 0.01
            parts.append(weight * drift / max(vol, 0.006))
        day = series[-24:]
        breakout = series[-1] / max(day) - 1.0
        recent = _log_steps(series[-13:]) if len(series) > 13 else _log_steps(series)
        downside = [min(step, 0.0) for step in recent]
        down_vol = math.sqrt(sum(d * d for d in downside) / max(len(downside), 1))
        return sum(parts) + W_BREAKOUT * breakout - W_DOWNSIDE * down_vol * 10.0

    def _hourly_vol(self, symbol):
        series = self.closes.get(symbol) or []
        if len(series) < 5:
            return 0.01
        steps = _log_steps(series[-13:])
        return max(statistics.pstdev(steps), 0.002)

    def _exposure(self, symbols):
        above = 0
        counted = 0
        for symbol in symbols:
            series = self.closes.get(symbol) or []
            if len(series) >= 8:
                counted += 1
                if series[-1] > _ema_last(series, 12):
                    above += 1
        if counted == 0:
            return EXPOSURE_FLOOR
        breadth = above / counted
        ramp = (breadth - BREADTH_LO) / (BREADTH_HI - BREADTH_LO)
        ramp = min(1.0, max(0.0, ramp))
        return EXPOSURE_FLOOR + (EXPOSURE_CEIL - EXPOSURE_FLOOR) * ramp

    def _desired_weights(self, symbols):
        scored = {}
        for symbol in symbols:
            if self.bar < self.resting_until.get(symbol, -1):
                continue
            value = self._score(symbol)
            if value is not None:
                scored[symbol] = value
        order = sorted(scored, key=lambda s: (-scored[s], s))
        crew = [s for s in order if scored[s] > SCORE_FLOOR][:CREW_SIZE]
        desired = {s: 0.0 for s in symbols}
        if not crew:
            return desired
        exposure = self._exposure(symbols)
        logits = {s: math.exp(scored[s] / SOFTMAX_TEMP) for s in crew}
        total = sum(logits.values())
        for symbol in crew:
            desired[symbol] = min(WEIGHT_CAP, exposure * logits[symbol] / total)
        return desired

    # -- placing orders ---------------------------------------------------

    def _held_share(self, state, symbol):
        holding = state.positions.get(symbol)
        if holding is None or state.equity <= 0:
            return 0.0
        return state.value(symbol, holding.qty) / state.equity

    def _anchor_orders(self, state, symbols):
        priced = [s for s in ANCHORS if s in symbols and state.close(s) is not None]
        if not priced:
            priced = [s for s in symbols if state.close(s) is not None][:3]
        if not priced:
            return []
        each = int(state.equity * ANCHOR_SHARE) // len(priced)
        floor = int(state.hello["fees"]["min_notional_quote_units"])
        if each < floor:
            return []
        return [{"side": "buy", "symbol": s, "notional_quote_units": each,
                 "max_slippage_bps": SLIPPAGE_BPS} for s in priced]

    def _stop_orders(self, state):
        orders = []
        for symbol in sorted(state.positions):
            holding = state.positions[symbol]
            close = state.close(symbol)
            if close is None:
                continue
            self.peaks[symbol] = max(self.peaks.get(symbol, close), close)
            worth = state.value(symbol, holding.qty)
            cost_hit = holding.cost > 0 and worth / holding.cost - 1.0 < -COST_STOP
            giveback = max(GIVEBACK_MIN, GIVEBACK_VOL_MULT * self._hourly_vol(symbol))
            peak_hit = close / self.peaks[symbol] - 1.0 < -giveback
            if cost_hit or peak_hit:
                orders.append({"side": "sell", "symbol": symbol,
                               "qty": holding.qty, "max_slippage_bps": SLIPPAGE_BPS})
                self.peaks.pop(symbol, None)
                self.resting_until[symbol] = self.bar + REST_BARS
        return orders

    def _buy_orders(self, state, desired):
        orders = []
        budget = int(state.cash * 0.98)
        floor = int(state.hello["fees"]["min_notional_quote_units"])
        for symbol in sorted(desired, key=lambda s: (-desired[s], s)):
            goal = desired[symbol]
            if goal <= 0 or self.bar < self.resting_until.get(symbol, -1):
                continue
            shortfall = (goal - self._held_share(state, symbol)) * state.equity
            if shortfall <= state.equity * DUST_SHARE:
                continue
            amount = int(min(shortfall, budget, state.weight_room(symbol)))
            if amount < max(floor, MIN_BUY_UNITS):
                continue
            orders.append({"side": "buy", "symbol": symbol,
                           "notional_quote_units": amount,
                           "max_slippage_bps": SLIPPAGE_BPS})
            budget -= amount
            if budget <= 0:
                break
        return orders

    def _review(self, state, symbols):
        desired = self._desired_weights(symbols)
        sells = []
        for symbol in sorted(state.positions):
            goal = desired.get(symbol, 0.0)
            share = self._held_share(state, symbol)
            holding = state.positions[symbol]
            if goal <= 0:
                sells.append({"side": "sell", "symbol": symbol,
                              "qty": holding.qty, "max_slippage_bps": SLIPPAGE_BPS})
                self.peaks.pop(symbol, None)
            elif share > goal * 1.45:
                trim = int(holding.qty * (1.0 - goal / share))
                if trim > 0:
                    sells.append({"side": "sell", "symbol": symbol,
                                  "qty": trim, "max_slippage_bps": SLIPPAGE_BPS})
        buys = self._buy_orders(state, desired)
        if sells and buys and sum(o["notional_quote_units"] for o in buys) > state.cash * 0.98:
            self.pending = desired
            return sells
        return sells + buys

    # -- harness entry ------------------------------------------------------

    def on_batch(self, state, batch):
        symbols = [entry["symbol"] for entry in state.hello["symbols"]]
        for symbol in symbols:
            close = state.close(symbol)
            if close is not None:
                self.closes.setdefault(symbol, []).append(close)
                if symbol in state.positions:
                    self.peaks[symbol] = max(self.peaks.get(symbol, close), close)
        if state.warming_up:
            return []
        self.bar = batch["seq"] - state.warmup_bars
        if not self.anchored:
            self.anchored = True
            return self._anchor_orders(state, symbols)
        if self.pending is not None:
            desired, self.pending = self.pending, None
            return self._buy_orders(state, desired)
        stops = self._stop_orders(state)
        if stops:
            return stops
        if self.bar >= FIRST_REVIEW and (self.bar - FIRST_REVIEW) % REVIEW_EVERY == 0:
            return self._review(state, symbols)
        return []


_bot = Harborlight()


def on_batch(state, batch):
    return _bot.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
