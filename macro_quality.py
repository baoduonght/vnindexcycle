"""Shared checks on raw macro observations, before any publication lag or filling."""
import csv
from datetime import date
import io
import math
from pathlib import Path


MACRO_COLUMNS = ('DXY', 'US10Y', 'USD_VND')
MAX_MACRO_MISSING = 0.10
MAX_MACRO_GAP = 5


def _macro_number(raw, column, stamp):
    if raw.strip().lower() in ('', 'nan', 'na', 'n/a', 'null'):
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f'{stamp}: nonnumeric {column}') from exc
    if column == 'USD_VND':
        if 10 <= value <= 40:
            value *= 1000
        if not 15000 <= value <= 35000:
            raise ValueError(f'{stamp}: invalid USD_VND')
    if not math.isfinite(value) or (column == 'DXY' and value <= 0):
        raise ValueError(f'{stamp}: invalid {column}')
    return value


def read_macro_rows(source):
    reader = csv.DictReader(io.StringIO(source.decode('utf-8-sig'), newline=''), strict=True)
    header = reader.fieldnames or []
    missing = {'Date', *MACRO_COLUMNS} - set(header)
    if missing or len(set(header)) != len(header):
        raise ValueError('Missing or duplicate macro headers: ' + ', '.join(sorted(missing)))
    rows = {}
    for row in reader:
        stamp = row['Date']
        try:
            if date.fromisoformat(stamp).isoformat() != stamp:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid macro Date at CSV row {reader.line_num}') from exc
        if stamp in rows:
            raise ValueError(f'Duplicate macro Date: {stamp}')
        if None in row or any(row[col] is None for col in MACRO_COLUMNS):
            raise ValueError(f'{stamp}: malformed macro row')
        rows[stamp] = row
    if not rows:
        raise ValueError('Empty macro CSV')
    return rows


def check_macro_calendar(rows, required, *, warmup):
    """Validate the whole calendar; require usable Z-scores starting after warmup."""
    if len(required) <= warmup:
        raise ValueError('Insufficient sessions for macro validation')
    last = required[-1]
    gaps = sorted(set(required) - rows.keys())
    if gaps:
        raise ValueError(f'Missing {len(gaps)} VNINDEX sessions in macro CSV, last: {gaps[-1]}')
    calendar = sorted(d for d in rows if required[0] <= d <= last)
    coverage = {'last_session': last, 'calendar_rows': len(calendar), 'missing_counts': {}}
    for column in MACRO_COLUMNS:
        previous = None
        lagged = {}
        missing_count = streak = 0
        for stamp in calendar:
            # Match ffill().shift(1) on the full calendar before the VNINDEX join.
            lagged[stamp] = previous
            value = _macro_number(rows[stamp][column], column, stamp)
            if value is None:
                missing_count += 1
                streak += 1
                if streak > MAX_MACRO_GAP:
                    raise ValueError(f'{stamp}: {column} missing for over {MAX_MACRO_GAP} rows')
            else:
                previous = value
                streak = 0
        if missing_count > MAX_MACRO_MISSING * len(calendar):
            raise ValueError(f'{column}: more than {MAX_MACRO_MISSING:.0%} missing values')
        coverage['missing_counts'][column] = missing_count
        for i in range(warmup, len(required)):
            window = [lagged[d] for d in required[max(0, i-119):i+1] if lagged[d] is not None]
            if len(window) < 5 or min(window) == max(window):
                raise ValueError(f'{required[i]}: no usable Z_{column} after publication lag')
    return coverage


def load_model_macro(dates, path='data/markets_database10years.csv'):
    """Check exactly the bytes used by pandas against the loaded VNINDEX sessions."""
    import pandas as pd

    source = Path(path).read_bytes()
    sessions = sorted(pd.DatetimeIndex(dates).strftime('%Y-%m-%d'))
    # The earliest usable market row is the 40th (MA200 min_periods=40).
    # Earlier US holidays must not reject an otherwise usable first signal.
    check_macro_calendar(read_macro_rows(source), sessions, warmup=39)
    frame = pd.read_csv(io.BytesIO(source))
    return frame.sort_values('Date').reset_index(drop=True)
