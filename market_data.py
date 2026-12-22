"""Daily bars and market breadth shared by training and replay."""
from functools import lru_cache
import logging
from pathlib import Path
import time

import numpy as np
import pandas as pd

from execution_policy import valid_bar, valid_prices


MARKET_TZ = 'Asia/Ho_Chi_Minh'
BAR_COLUMNS = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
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


def _real_bars(frame, source):
    if 'Data_Quality' in frame:
        require_real_ohlcv(frame, source)
    bars = frame[BAR_COLUMNS].copy()
    bars['Date'] = session_dates(bars['Date'])
    for column in BAR_COLUMNS[1:]:
        if any(isinstance(value, (bool, np.bool_)) for value in bars[column]):
            raise ValueError(f'{source}: boolean {column}')
        bars[column] = pd.to_numeric(bars[column], errors='coerce')
    if (bars.isna().any().any() or not np.isfinite(bars['Volume']).all()
            or (bars['Volume'] < 0).any()
            or not all(valid_bar(*row) for row in zip(bars.Open, bars.High, bars.Low, bars.Close))):
        raise ValueError(f'{source}: invalid OHLCV data')
    if bars['Date'].duplicated().any():
        raise ValueError(f'{source}: duplicate trading date')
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


def ohlcv_sources(symbol):
    indices = {'VNINDEX', 'VN30', 'VN100', 'VNXALL', 'HNX', 'HNX30', 'UPCOM'}
    kind = 'index' if symbol.upper() in indices else 'stock'
    start = int(pd.Timestamp('2012-01-01', tz=MARKET_TZ).timestamp())
    window = f'from={start}&to={int(time.time())}'
    yield 'DNSE_ENTRADE', (f'https://services.entrade.com.vn/chart-api/v2/ohlcs/{kind}'
                           f'?{window}&symbol={symbol}&resolution=1D')
    yield 'VNDIRECT', (f'https://dchart-api.vndirect.com.vn/dchart/history'
                       f'?resolution=D&symbol={symbol}&{window}')
    yield 'TCBS', (f'https://apipubaws.tcbs.com.vn/stock-insight/v1/stock/bars-long-term'
                   f'?ticker={symbol}&type={kind}&resolution=D&{window}')


def decode_ohlcv(data, source):
    if not isinstance(data, dict):
        raise ValueError(f'{source}: expected an OHLCV response object')
    if source == 'TCBS':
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
    return _real_bars(frame, source)


@lru_cache(maxsize=1)
def _tradingview():
    from tvDatafeed import TvDatafeed, Interval
    return TvDatafeed(), Interval.in_daily


def fallback_ohlcv(symbol, n_bars):
    """TradingView is the last real source. Never invent OHLC from a macro Close."""
    try:
        tv, daily = _tradingview()
        frame = tv.get_hist(symbol=symbol, exchange='HOSE', interval=daily, n_bars=n_bars)
        if frame is None or frame.empty:
            raise ValueError('no bars returned')
        frame = frame.reset_index().rename(columns=str.title).rename(columns={'Datetime': 'Date'})
        return _real_bars(frame, 'TRADINGVIEW')
    except Exception as exc:
        LOG.warning('TradingView unavailable for %s: %s', symbol, exc)
        return None
