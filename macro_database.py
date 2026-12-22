"""Collect raw macro data and publish only a validated, complete snapshot."""
from datetime import date
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import requests

from macro_quality import MACRO_COLUMNS, check_macro_calendar, read_macro_rows


START_FETCH_DATE = '2011-06-01'  # Preserve the pre-2012 Z-score warmup.
YF_SYMBOLS = {
    'DX-Y.NYB': 'DXY',
    '^TNX': 'US10Y',
    '^IRX': 'US2Y',
    'GC=F': 'GOLD',
    'CL=F': 'OIL',
    'JPY=X': 'JPY_USD',
    'VND=X': 'USD_VND',
    'CNY=X': 'USD_CNY',
    'VNQ': 'US_REAL_ESTATE'
}
LOCAL_COLUMNS = ('VNINDEX', 'VN_VOLUME', 'VN30', 'VN30_F1M', 'DERIVATIVE_SPREAD',
                 'NET_FOREIGN_FLOW', 'NET_PROP_FLOW', 'USD_VND', 'VN10Y')
MASTER = 'markets_database10years.csv'
LOG = logging.getLogger(__name__)


def clean_index(df):
    frame = df.copy()
    frame.index = pd.to_datetime(pd.to_datetime(frame.index).strftime('%Y-%m-%d'))
    if frame.index.has_duplicates or frame.index.hasnans:
        raise ValueError('Duplicate or invalid macro dates')
    return frame


def local_data(rates):
    try:
        from tvDatafeed import TvDatafeed, Interval
        tv = TvDatafeed()
    except Exception as exc:
        LOG.warning('TradingView unavailable: %s', exc)
        tv = None

    def vietnam(symbol, exchange):
        if tv is not None:
            try:
                raw = tv.get_hist(symbol=symbol, exchange=exchange, interval=Interval.in_daily, n_bars=5000)
                if raw is not None and len(raw) > 100:
                    return clean_index(raw)
            except Exception as exc:
                LOG.warning('TradingView %s: %s', symbol, exc)
        if exchange == 'TVC':
            return pd.DataFrame()
        try:
            res = requests.get('https://dchart-api.vndirect.com.vn/dchart/history', params={
                'resolution': 'D', 'symbol': symbol, 'from': int(pd.Timestamp(START_FETCH_DATE).timestamp()),
                'to': int(pd.Timestamp.now(tz='UTC').timestamp()),
            }, headers={'User-Agent': 'Mozilla/5.0'}, timeout=15)
            res.raise_for_status()
            data = res.json()
            dates = pd.to_datetime(data['t'], unit='s', utc=True).tz_convert('Asia/Ho_Chi_Minh')
            return clean_index(pd.DataFrame({'close': data['c'], 'volume': data.get('v', np.nan)}, index=dates))
        except Exception as exc:
            LOG.warning('VNDirect %s: %s', symbol, exc)
            return pd.DataFrame()

    frames = [rates]
    for symbol, exchange, name in [('VNINDEX', 'HOSE', 'VNINDEX'), ('VN30', 'HOSE', 'VN30'),
                                   ('VN30F1M', 'HNX', 'VN30_F1M'), ('VN10Y', 'TVC', 'VN10Y')]:
        raw = vietnam(symbol, exchange)
        if not raw.empty:
            frames.append(raw['close'].rename(name))
            if symbol == 'VNINDEX':
                frames.append(raw['volume'].rename('VN_VOLUME'))
    for name, endpoint in [('NET_FOREIGN_FLOW', 'foreign_trading'), ('NET_PROP_FLOW', 'proprietary_trading')]:
        try:
            res = requests.get(f'https://finfo-api.vndirect.com.vn/v4/{endpoint}', params={
                'q': f'code:VNINDEX~date:gte:{START_FETCH_DATE}', 'sort': 'date', 'size': 5000,
            }, headers={'User-Agent': 'Mozilla/5.0'}, timeout=15)
            res.raise_for_status()
            flows = pd.DataFrame(res.json()['data']).set_index('date')
            net = pd.to_numeric(flows['buyVal']) - pd.to_numeric(flows['sellVal'])
            frames.append(clean_index(net.rename(name)))
        except Exception as exc:
            LOG.warning('VNDirect %s: %s', name, exc)
    return pd.concat(frames, axis=1)


def fed_data():
    try:
        import pandas_datareader.data as web
        fed = web.DataReader(['WALCL', 'WTREGEN', 'RRPONTSYD'], 'fred', START_FETCH_DATE, date.today())
        return clean_index((fed.WALCL - fed.WTREGEN - fed.RRPONTSYD).rename('FED_LIQUIDITY'))
    except Exception as exc:
        LOG.warning('FRED: %s', exc)
        return pd.DataFrame()


def yahoo_data(download):
    """A successful batch can still contain an empty column for a failed ticker."""
    def closes(symbols):
        try:
            raw = download(symbols, start=START_FETCH_DATE, progress=False, auto_adjust=False,
                           threads=False, timeout=15)
            close = raw['Close']
            if isinstance(close, pd.Series) and len(symbols) == 1:
                close = close.to_frame(symbols[0])
            frame = clean_index(close.reindex(columns=symbols)).apply(pd.to_numeric, errors='coerce')
            frame = frame.replace([np.inf, -np.inf], np.nan)
            if 'VND=X' in frame:
                rate = frame['VND=X']
                rate = rate.where(~rate.between(10, 40), rate * 1000)
                frame['VND=X'] = rate.where(rate.between(15000, 35000))
            return frame
        except Exception as exc:
            LOG.warning('Yahoo %s: %s', symbols, exc)
            return pd.DataFrame()

    frame = closes(list(YF_SYMBOLS))
    for ticker, column in YF_SYMBOLS.items():
        if ticker in frame and frame[ticker].notna().any():
            continue
        LOG.warning('Yahoo %s (%s) missing; retrying individually', ticker, column)
        retry = closes([ticker])
        if ticker not in retry or not retry[ticker].notna().any():
            if column in MACRO_COLUMNS:
                raise ValueError(f'Yahoo {ticker}: no usable {column} after retry')
            continue
        frame = frame.drop(columns=ticker, errors='ignore').join(retry, how='outer')
    return frame.rename(columns=YF_SYMBOLS)


def checked_snapshot(frame):
    source = frame.to_csv(index_label='Date', date_format='%Y-%m-%d', lineterminator='\n').encode('utf-8')
    rows = read_macro_rows(source)
    days = sorted(rows)
    if days[0] > START_FETCH_DATE or sum(d < '2012-01-01' for d in days) < 120:
        raise ValueError('Incomplete macro warmup before 2012')
    check_macro_calendar(rows, days, warmup=120)
    return source


def publish_snapshot(fresh, directory=Path('data')):
    """Validate before consulting the archive, so a failed provider cannot look healthy."""
    fresh = clean_index(fresh)
    fresh = fresh.loc[fresh.index >= START_FETCH_DATE].apply(pd.to_numeric, errors='raise').round(4)
    if 'VNINDEX' not in fresh or not fresh['VNINDEX'].notna().any():
        raise ValueError('No current VNINDEX calendar for macro update')
    checked_snapshot(fresh)
    master = directory / MASTER
    if master.exists():
        prior = pd.read_csv(master, index_col='Date', parse_dates=['Date'])
        prior = clean_index(prior)
        for column in (*MACRO_COLUMNS, 'VNINDEX'):
            latest = fresh[column].dropna().index.max()
            if column in prior and latest < prior[column].dropna().index.max():
                raise ValueError(f'Stale {column} history ends at {latest.date()}')
        # Only recover actual observations for the same date and field. Never ffill the raw CSV.
        fresh = fresh.combine_first(prior)
    if {'VN30_F1M', 'VN30'} <= set(fresh):
        fresh['DERIVATIVE_SPREAD'] = (fresh['VN30_F1M'] - fresh['VN30']).round(4)
    local = [c for c in LOCAL_COLUMNS if c in fresh]
    # Keep the existing Yahoo ticker order for downstream CSV consumers.
    other = [YF_SYMBOLS[t] for t in sorted(YF_SYMBOLS) if YF_SYMBOLS[t] in fresh and YF_SYMBOLS[t] not in local]
    other.extend(sorted(set(fresh) - set(local) - set(other)))
    full = fresh[local + other].sort_index(ascending=False)
    full.index.name = 'Date'
    validated = checked_snapshot(full)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp)
        (stage / MASTER).write_bytes(validated)
        for name, frame in [('markets_database_now.csv', full.head(30)),
                            ('vn_markets_database10years.csv', full[local]),
                            ('global_markets_database10years.csv', full[other])]:
            frame.to_csv(stage / name, date_format='%Y-%m-%d', lineterminator='\n')
        # Publish the file consumed by both bots last, replacing each file atomically.
        for path in sorted(stage.iterdir(), key=lambda p: p.name == MASTER):
            os.replace(path, directory / path.name)
    print(f'{master}: {len(full)} rows ({full.index.min().date()} -> {full.index.max().date()})')
    print('Valid observations:', full[list(MACRO_COLUMNS)].count().to_dict())


def main():
    import yfinance as yf

    world = yahoo_data(yf.download)
    local = local_data(world.pop('USD_VND'))
    publish_snapshot(pd.concat([local, world, fed_data()], axis=1))


if __name__ == '__main__':
    main()
