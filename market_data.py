"""Daily bars and market breadth shared by training and replay."""
from functools import lru_cache
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from execution_policy import valid_bar, valid_prices


MARKET_TZ = 'Asia/Ho_Chi_Minh'
BAR_COLUMNS = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
INDEX_SYMBOLS = {'VNINDEX', 'VN30', 'VN100', 'VNXALL', 'HNX', 'HNX30', 'UPCOM'}
HTTP_HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
LOG = logging.getLogger(__name__)
MIN_BREADTH_MEMBERS = 15  # Require at least half the point-in-time VN30 basket.


def breadth_above_ma50(date, tickers, stocks_close, stocks_ma50):
    """NaN means insufficient coverage; zero means no valid member is above MA50."""
    if date not in stocks_close.index or date not in stocks_ma50.index:
        return np.nan
    above_cnt = valid_cnt = 0
    for ticker in set(tickers):
        if ticker not in stocks_close.columns or ticker not in stocks_ma50.columns:
            continue
        close = stocks_close.at[date, ticker]
        ma50 = stocks_ma50.at[date, ticker]
        if valid_prices(close, ma50):
            valid_cnt += 1
            if float(close) > float(ma50):
                above_cnt += 1
    return above_cnt / valid_cnt if valid_cnt >= MIN_BREADTH_MEMBERS else np.nan


def session_dates(values):
    """Local wall dates stay local. Convert offsets and Unix instants before truncating."""
    if values.isna().any():
        raise ValueError('Missing trading date')
    if pd.api.types.is_datetime64_any_dtype(values):
        if values.dt.tz is not None:
            values = values.dt.tz_convert(MARKET_TZ).dt.tz_localize(None)
        return values.dt.normalize().astype('datetime64[ns]')

    raw = values.astype('string').str.strip()
    seconds = raw.str.fullmatch(r'\d{10}(?:\.0+)?')
    millis = raw.str.fullmatch(r'\d{13}(?:\.0+)?')
    iso = raw.str.match(r'^\d{4}-\d{2}-\d{2}(?:[Tt ].*)?$')
    if not (seconds | millis | iso).all():
        raise ValueError('Expected ISO trading dates or Unix seconds/milliseconds')
    offset = iso & raw.str.contains(r'[Tt ].*(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$')
    result = pd.Series(pd.NaT, index=values.index, dtype='datetime64[ns]')
    for mask, unit in ((seconds, 's'), (millis, 'ms'), (offset, None)):
        if mask.any():
            instants = (pd.to_datetime(pd.to_numeric(raw[mask]), unit=unit, utc=True)
                        if unit else pd.to_datetime(raw[mask], format='ISO8601', utc=True))
            result.loc[mask] = instants.dt.tz_convert(MARKET_TZ).dt.tz_localize(None).astype('datetime64[ns]')
    local = iso & ~offset
    if local.any():
        result.loc[local] = pd.to_datetime(raw[local], format='ISO8601').astype('datetime64[ns]')
    return result.dt.normalize()


def require_real_ohlcv(frame, symbol):
    if (frame is None or frame.empty or 'Data_Quality' not in frame
            or not frame['Data_Quality'].fillna('').eq('REAL_OHLC').all()):
        raise ValueError(f'{symbol}: real OHLCV required for signals and training')


def _real_bars(frame, source, *, start_date=None):
    if 'Data_Quality' in frame:
        require_real_ohlcv(frame, source)
    bars = frame[BAR_COLUMNS].copy()
    bars['Date'] = session_dates(bars['Date'])
    if start_date is not None:
        # Some providers ignore the requested lower bound. Parse every date
        # first so an unparseable row cannot escape the in-window checks.
        bars = bars.loc[bars['Date'] >= pd.Timestamp(start_date)].copy()
    for column in BAR_COLUMNS[1:]:
        if any(isinstance(value, (bool, np.bool_)) for value in bars[column]):
            raise ValueError(f'{source}: boolean {column}')
        bars[column] = pd.to_numeric(bars[column], errors='coerce')
        if source == 'KBS' and column != 'Volume':
            # KBS equity prices are in VND; the ledger uses thousand VND.
            bars[column] = bars[column] / 1000
    for stamp, opening, high, low, close, volume in bars.itertuples(index=False, name=None):
        if (not valid_bar(opening, high, low, close) or pd.isna(volume)
                or not np.isfinite(volume) or volume < 0):
            raise ValueError(f'{source}: invalid OHLCV data on {stamp.date()}: '
                             f'O={opening} H={high} L={low} C={close} V={volume}')
    duplicate = bars['Date'].duplicated()
    if duplicate.any():
        raise ValueError(f"{source}: duplicate trading date {bars.loc[duplicate, 'Date'].iloc[0].date()}")
    bars = bars.sort_values('Date')
    if len(bars) <= 50:
        raise ValueError(f'{source}: insufficient OHLCV history')
    bars['Data_Quality'] = 'REAL_OHLC'
    bars['Data_Source'] = source
    return bars.reset_index(drop=True)


def read_local_ohlcv(symbol):
    path = Path('data') / f'{symbol}.csv'
    if not path.exists():
        return None
    try:
        return _real_bars(pd.read_csv(path), 'LOCAL_DATA_DIR')
    except (KeyError, ValueError, TypeError, OSError, OverflowError) as exc:
        raise ValueError(f'Invalid local OHLCV {path}: {exc}') from exc


def ohlcv_sources(symbol, *, start_date=None):
    kind = 'index' if symbol.upper() in INDEX_SYMBOLS else 'stock'
    start = pd.Timestamp(start_date or '2012-01-01', tz=MARKET_TZ)
    now = pd.Timestamp.now(tz=MARKET_TZ)
    window = f'from={int(start.timestamp())}&to={int(now.timestamp())}'
    dnse = ('DNSE_ENTRADE', f'https://services.entrade.com.vn/chart-api/v2/ohlcs/{kind}'
                            f'?{window}&symbol={symbol}&resolution=1D')
    vnd = ('VNDIRECT', f'https://dchart-api.vndirect.com.vn/dchart/history'
                       f'?resolution=D&symbol={symbol}&{window}')
    # Prefer VNDirect's more complete recent calendar for signals. Training
    # still asks for the full history from 2012, which DNSE covers further back.
    yield from ((vnd, dnse) if start_date is not None else (dnse, vnd))
    if kind == 'stock':
        yield 'KBS', (f'https://kbbuddywts.kbsec.com.vn/iis-server/investment/stocks/{symbol}/data_day'
                      f'?sdate={start:%d-%m-%Y}&edate={now:%d-%m-%Y}')
    yield 'TCBS', (f'https://apipubaws.tcbs.com.vn/stock-insight/v1/stock/bars-long-term'
                   f'?ticker={symbol}&type={kind}&resolution=D&{window}')


def decode_ohlcv(data, source, *, symbol=None, start_date=None):
    if not isinstance(data, dict):
        raise ValueError(f'{source}: expected an OHLCV response object')
    if source == 'KBS':
        if not symbol or symbol.upper() in INDEX_SYMBOLS or data.get('symbol') != symbol:
            raise ValueError('KBS: expected the requested equity symbol')
        records = data.get('data_day')
        if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
            raise ValueError('KBS: expected a list of daily bars')
        frame = pd.DataFrame(records).rename(columns=dict(zip('tohlcv', BAR_COLUMNS)))
        if not set(BAR_COLUMNS).issubset(frame.columns):
            raise ValueError('KBS: incomplete daily bar')
    elif source == 'TCBS':
        records = data.get('data')
        if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
            raise ValueError('TCBS: expected a list of bars')
        frame = pd.DataFrame(records).rename(columns={'tradingDate': 'Date'})
        frame = frame.rename(columns=str.title)
    else:
        if source == 'VNDIRECT' and data.get('s') != 'ok':
            raise ValueError('VNDirect returned no bars')
        if not all(isinstance(data.get(key), list) for key in ('t', 'o', 'h', 'l', 'c', 'v')):
            raise ValueError(f'{source}: expected OHLCV arrays')
        frame = pd.DataFrame({'Date': data['t'], 'Open': data['o'], 'High': data['h'],
                              'Low': data['l'], 'Close': data['c'], 'Volume': data['v']})
    return _real_bars(frame, source, start_date=start_date)


@lru_cache(maxsize=1)
def _tradingview():
    from tvDatafeed import TvDatafeed, Interval
    return TvDatafeed(), Interval.in_daily


def fallback_ohlcv(symbol, n_bars, *, start_date=None):
    """TradingView is the last real source. Never invent OHLC from a macro Close."""
    try:
        tv, daily = _tradingview()
        frame = tv.get_hist(symbol=symbol, exchange='HOSE', interval=daily, n_bars=n_bars)
        if frame is None or frame.empty:
            raise ValueError('no bars returned')
        frame = frame.reset_index().rename(columns=str.title).rename(columns={'Datetime': 'Date'})
        return _real_bars(frame, 'TRADINGVIEW', start_date=start_date)
    except Exception as exc:
        LOG.warning('TradingView unavailable for %s: %s', symbol, exc)
        return None
