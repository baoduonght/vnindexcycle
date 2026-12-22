"""Provenance and effective-mode checks; no market/network dependencies."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

from execution_policy import get_policy
from ohlcv_quality import write_text_atomic


# String values also form the reproducible environment for an offline replay.
STRATEGY_DEFAULTS = {
    'BACKTEST_START_DATE': '2022-01-01',
    'ENABLE_DYNAMIC_PERCENTILE_AI': 'True', 'ENABLE_ASYMMETRIC_ATR_EXIT': 'True',
    'ENABLE_MA20_SLOPE_FILTER': 'True', 'ENABLE_ANTI_CHASE_FILTER': 'True',
    'MAX_PER_SECTOR': '2', 'MAX_PER_ECOSYSTEM': '2',
    'HARD_STOPLOSS_FLOOR': '-0.10', 'ATR_STOPLOSS_MULTIPLIER': '2.5',
    'AI_PERCENTILE_FLOOR': '0.55', 'AI_PERCENTILE_CAP': '0.60',
}


def strategy_settings(environment):
    """Resolve the allowlisted configuration once per run, before loading any data."""
    settings = {}
    for key, default in STRATEGY_DEFAULTS.items():
        value = environment.get(key, default)
        if key.startswith('ENABLE_'):
            value = value.lower() in ('true', '1', 'yes')
        elif key.startswith('MAX_PER_'):
            value = int(value)
        elif key != 'BACKTEST_START_DATE':
            value = float(value)
        settings[key] = value
    if not 0 <= settings['AI_PERCENTILE_FLOOR'] <= settings['AI_PERCENTILE_CAP'] <= 1:
        raise ValueError('Require 0 <= AI_PERCENTILE_FLOOR <= AI_PERCENTILE_CAP <= 1')
    return settings


def resolve_entry_mode(environment):
    mode = environment.get('ENTRY_MODE', 'balanced').strip().lower()
    get_policy(mode)
    expected = environment.get('RUN_EXPECTED_ENTRY_MODE', '').strip().lower()
    if expected and mode != expected:
        raise ValueError(f'ENTRY_MODE={mode}, expected {expected}; check the quant bot step env')
    return mode


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def frame_sha256(frame):
    text = frame.to_csv(index=True, date_format='%Y-%m-%d', float_format='%.17g')
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def package_versions():
    result = {'python': platform.python_version()}
    for package in ('pandas', 'numpy', 'requests', 'xgboost', 'scikit-learn'):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def manifest_for_mode(snapshot, mode, effective_config):
    """Bind a policy to the already hashed inputs shared by the compared modes."""
    return {**snapshot, 'entry_mode': mode, 'entry_policy': asdict(get_policy(mode)),
            'effective_config': effective_config}


def build_manifest(root, mode, model_files, frames, effective_config, loaded, missing):
    root = Path(root)
    paths = ['quant_bot.py', 'execution_policy.py', 'market_data.py', 'run_audit.py',
             'ohlcv_quality.py', 'macro_quality.py', 'vn30_universe.py',
             'data/markets_database10years.csv'] + list(model_files)
    return manifest_for_mode({
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'sha256': {name: sha256_file(root/name) for name in sorted(set(paths)) if (root/name).is_file()},
        'input_frames_sha256': {name: frame_sha256(frame) for name, frame in frames.items()},
        'versions': package_versions(),
        'loaded_tickers': sorted(loaded),
        'missing_tickers': sorted(missing),
        'modeled_order_fills': True,
        'ai_target': '30-session return above VNINDEX; AI score is not completed-trade win probability',
        'historical_claim': 'Annual walk-forward; data availability and strategy selection still require validation',
    }, mode, effective_config)


def write_manifest(path, manifest):
    text = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
    write_text_atomic(path, text)
