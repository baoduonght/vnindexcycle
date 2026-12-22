"""Causal entry and execution rules. No model or numerical dependencies."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EntryPolicy:
    name: str
    candle_filter: bool = False
    index_slopes: bool = False
    min_close_location: float = 0.60
    max_open_gap_atr: float = 0.75
    max_open_gap_pct: float = 0.04
    risk_per_trade: float | None = None
    profit_guard: bool = False


POLICIES = {
    "baseline": EntryPolicy("baseline"),
    "quality": EntryPolicy("quality", candle_filter=True),
    "balanced": EntryPolicy("balanced", candle_filter=True, risk_per_trade=0.015),
    "profit_guard": EntryPolicy("profit_guard", candle_filter=True, risk_per_trade=0.015,
                                profit_guard=True),
    "index_trend": EntryPolicy("index_trend", index_slopes=True),
}


def get_policy(name):
    if name not in POLICIES:
        raise ValueError(f"Unknown ENTRY_MODE {name!r}; choose {', '.join(POLICIES)}")
    return POLICIES[name]


def _price(value):
    # bool subclasses int. NumPy's boolean scalars also cast to 0/1.
    if isinstance(value, bool) or getattr(getattr(value, 'dtype', None), 'kind', None) == 'b':
        raise ValueError('Boolean price')
    return float(value)


def valid_prices(*values):
    try:
        return all(math.isfinite(v) and v > 0 for v in map(_price, values))
    except (ValueError, TypeError, OverflowError):
        return False


def _numeric_bar(open_price, high, low, close):
    try:
        open_price, high, low, close = map(_price, (open_price, high, low, close))
    except (TypeError, ValueError, OverflowError):
        return None
    if (valid_prices(open_price, high, low, close)
            and low <= min(open_price, close) <= max(open_price, close) <= high):
        return open_price, high, low, close
    return None


def valid_bar(open_price, high, low, close):
    return _numeric_bar(open_price, high, low, close) is not None


def signal_rejection(policy, open_price, high, low, close):
    bar = _numeric_bar(open_price, high, low, close)
    if bar is None:
        return "invalid_signal_ohlc"
    if not policy.candle_filter:
        return None
    open_price, high, low, close = bar
    if high <= low:
        return "zero_range_signal"
    if close < open_price:
        return "red_breakout_candle"
    if (close - low) / (high - low) < policy.min_close_location:
        return "weak_breakout_close"
    return None


def open_rejection(policy, open_price, signal_close, signal_atr, breakout_level):
    if not valid_prices(open_price):
        return "missing_open"
    if not policy.candle_filter:
        return None
    if not valid_prices(signal_close, signal_atr, breakout_level):
        return "missing_signal_reference"
    if open_price < breakout_level:
        return "open_below_breakout"
    ceiling = min(signal_close + policy.max_open_gap_atr * signal_atr,
                  signal_close * (1.0 + policy.max_open_gap_pct))
    if open_price > ceiling:
        return "open_gap_too_large"
    return None


def stop_fraction(atr, reference_close, floor=-0.085, multiple=2.2):
    if not (-1.0 < floor < 0) or not math.isfinite(multiple) or multiple <= 0:
        raise ValueError("Stop floor must be between -1 and 0; multiplier must be positive")
    if not valid_prices(atr, reference_close):
        return max(floor, -0.065)
    return max(floor, -multiple * atr / reference_close)


def profit_floor_price(buy_price, known_high, previous_floor=None,
                       trigger=0.10, floor=0.02,
                       super_trigger=0.20, super_floor=0.05):
    """Latch existing gross profit floors using only a prior-session peak.

    This is an activation level, not a guaranteed fill or net return. The
    caller must freeze it before observing today's OHLC and respect settlement,
    gaps and unavailable liquidity. No fixed take-profit caps an upward trend.
    """
    try:
        valid_configuration = (
            all(math.isfinite(float(v)) for v in (trigger, floor, super_trigger, super_floor))
            and 0 <= floor < trigger < super_trigger
            and floor <= super_floor < super_trigger
        )
    except (ValueError, TypeError):
        valid_configuration = False
    if not valid_configuration:
        raise ValueError('Profit guard requires finite 0 <= floor < trigger < super_trigger '
                         'and floor <= super_floor < super_trigger')
    armed_floor = float(previous_floor) if valid_prices(previous_floor) else None
    if not valid_prices(buy_price, known_high):
        return armed_floor
    buy_price, known_high = float(buy_price), float(known_high)

    def reached(level):
        return known_high >= level or math.isclose(known_high, level, rel_tol=1e-12, abs_tol=1e-12)

    if reached(buy_price * (1 + super_trigger)):
        candidate = buy_price * (1 + super_floor)
    elif reached(buy_price * (1 + trigger)):
        candidate = buy_price * (1 + floor)
    else:
        return armed_floor
    return max(candidate, armed_floor) if armed_floor is not None else candidate


def position_budget(policy, nav, slot, stop, buy_friction, sell_friction):
    """Limit modeled loss at the trigger, including both sides' costs."""
    if policy.risk_per_trade is None:
        return slot
    loss_fraction = 1 - (1 + stop) * (1 - sell_friction) / (1 + buy_friction)
    return min(slot, nav * policy.risk_per_trade / loss_fraction)


LEADER_SALE = 'SELL (Hoán đổi 50% tỷ trọng cho Leader)'
MACRO_SALE = 'SELL (Cắt Macro gãy MA100)'


def merge_pending_sells(orders):
    """One order per ticker. A whole-position exit wins in either input order."""
    result = {}
    for ticker, reason in orders:
        if ticker not in result or result[ticker] == LEADER_SALE:
            result[ticker] = reason
    return result


@dataclass(frozen=True)
class ExitPlan:
    reason: str | None = None
    keep_rebalance: bool = False
    starts_cooldown: bool = False


def plan_priority_exit(*, profit_margin, stop, member, portfolio_stop, macro_breakdown,
                       asymmetric, rebalance, qty):
    """Plan a new order for a settled position without a pending full exit.

    An ATR stop has first priority in the trade log. A simultaneous portfolio
    stop in a macro breakdown still starts cooldown. A later trailing exit may
    supersede a proposed partial order, never a full order.
    """
    has_close = profit_margin is not None and math.isfinite(profit_margin)
    if has_close and profit_margin <= stop:
        return ExitPlan(f'SELL (Cắt lỗ động ATR {stop*100:.1f}%)',
                        starts_cooldown=portfolio_stop and macro_breakdown)
    if portfolio_stop:
        return ExitPlan('SELL (Portfolio Stop -18%)', starts_cooldown=macro_breakdown)
    if not member:
        return ExitPlan('SELL (Rời rổ VN30)')
    if not has_close:
        return ExitPlan(keep_rebalance=rebalance)
    below_ten = profit_margin < 0.10 and not math.isclose(profit_margin, 0.10, rel_tol=1e-12)
    if macro_breakdown:
        cushion = 0.05 if asymmetric else 0.03
        if profit_margin < cushion and not math.isclose(profit_margin, cushion, rel_tol=1e-12):
            return ExitPlan(MACRO_SALE, starts_cooldown=True)
        # The macro branch postpones a still-eligible swap. At +10% it expires.
        return ExitPlan(keep_rebalance=rebalance and below_ten)
    if rebalance and below_ten and qty >= 200:
        return ExitPlan(LEADER_SALE)
    return ExitPlan()


def opening_sell_price(open_price, reference_close):
    """Defer an opening order near a daily limit down; no future bar consulted.

    6.8% is a conservative proxy, not an exchange tick-price calculation.
    Missing/adjusted references need an actual reference-price data source.
    """
    if not valid_prices(open_price):
        return None
    open_price = float(open_price)
    if valid_prices(reference_close) and open_price <= float(reference_close) * 0.932:
        return None
    return open_price


def stop_fill_price(open_price, high, low, close, reference_close, stop_price,
                    settlement_day=False):
    """Use a pre-session stop. T+2 has only a conservative close-time exit.

    A stop touched only in the morning of settlement day cannot be inferred
    from daily OHLC. Locked limit-down bars remain held; never force a fill.
    """
    bar = _numeric_bar(open_price, high, low, close)
    if bar is None or not valid_prices(stop_price):
        return None
    open_price, high, low, close = bar
    stop_price = float(stop_price)
    if valid_prices(reference_close) and high <= float(reference_close) * 0.932:
        return None
    if settlement_day:
        return close if close <= stop_price else None
    if low > stop_price:
        return None
    if open_price <= stop_price:
        if opening_sell_price(open_price, reference_close) is None:
            # Opening sale was unavailable; conservative liquidation at close
            # only if the session traded away from its limit-down region.
            return close
        return open_price
    return stop_price
