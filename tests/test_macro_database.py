"""Do not let partial Yahoo downloads corrupt the training archive."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

HAS_STACK = all(find_spec(pkg) for pkg in ('pandas', 'numpy', 'requests'))
if HAS_STACK:
    import numpy as np
    import pandas as pd
    import macro_database as db


@unittest.skipUnless(HAS_STACK, 'Install requirements-winrate.txt to test macro ingestion')
class MacroDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        days = pd.bdate_range('2011-06-01', periods=180)
        i = np.arange(len(days), dtype=float)
        self.raw = pd.DataFrame(dict(VNINDEX=900 + i, DXY=95 + i / 100, US10Y=3 + i / 1000,
                                     USD_VND=23000 + i, FED_LIQUIDITY=i), index=days)
        self.yahoo = pd.DataFrame({t: self.raw.get(c, i) for t, c in db.YF_SYMBOLS.items()})

    def files(self):
        return {f.name: f.read_bytes() for f in self.root.iterdir()}

    def test_partial_batch_retries_only_failed_ticker_and_keeps_extra_dates(self):
        for ticker in ('^TNX', 'VND=X', 'DX-Y.NYB'):
            partial = self.yahoo.iloc[1:].copy()
            partial[ticker] = np.nan
            retry = self.yahoo[ticker].rename('Close').to_frame()
            download = Mock(side_effect=[pd.concat({'Close': partial}, axis=1), retry])
            with self.subTest(ticker=ticker), self.assertLogs('macro_database', level='WARNING'):
                result = db.yahoo_data(download)
                self.assertEqual([c.args[0] for c in download.call_args_list], [list(db.YF_SYMBOLS), [ticker]])
                self.assertEqual(result[db.YF_SYMBOLS[ticker]].tolist(), self.yahoo[ticker].tolist())
                self.assertTrue(pd.isna(result.GOLD.iloc[0]))

    def test_missing_ticker_and_unusable_retry_abort(self):
        for ticker, value in [('^TNX', np.inf), ('VND=X', 5.), ('DX-Y.NYB', np.nan)]:
            partial = self.yahoo.drop(columns=ticker)
            retry = pd.DataFrame({ticker: [value]}, index=self.yahoo.index[:1])
            download = Mock(side_effect=[pd.concat({'Close': f}, axis=1) for f in (partial, retry)])
            with (self.subTest(ticker=ticker), self.assertLogs('macro_database', level='WARNING'),
                  self.assertRaisesRegex(ValueError, db.YF_SYMBOLS[ticker])):
                db.yahoo_data(download)

    def test_invalid_or_stale_download_never_replaces_any_csv(self):
        db.publish_snapshot(self.raw, self.root)
        before = self.files()
        self.assertEqual(len(before), 4)
        for bad, reason in [(self.raw.assign(US10Y=np.nan), 'US10Y'),
                            (self.raw.assign(DXY=100), 'Z_DXY'),
                            (self.raw.assign(USD_VND=np.nan), 'USD_VND'),
                            (self.raw.drop(columns='USD_VND'), 'USD_VND'),
                            (self.raw.iloc[60:], '2012'),
                            (self.raw.iloc[:-1], 'Stale'),
                            (self.raw.assign(US10Y=self.raw.US10Y.iloc[:-1]), 'Stale US10Y'),
                            (pd.concat([self.raw, self.raw.tail(1)]), 'Duplicate')]:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    db.publish_snapshot(bad, self.root)
                self.assertEqual(self.files(), before)

    def test_preserve_observations_only_at_original_dates_and_publish_consistent_slices(self):
        db.publish_snapshot(self.raw, self.root)
        latest = self.raw.drop(columns='FED_LIQUIDITY').copy()
        lost = latest.index[75]
        latest.loc[lost, 'US10Y'] = np.nan
        today = latest.index[-1] + pd.Timedelta(days=1)
        latest.loc[today] = [1100., 96., np.nan, 25000.]
        db.publish_snapshot(latest, self.root)
        full = pd.read_csv(self.root / db.MASTER, index_col='Date', parse_dates=['Date'])
        self.assertEqual(full.loc[lost, 'US10Y'], self.raw.loc[lost, 'US10Y'])
        self.assertEqual(full.loc[lost, 'FED_LIQUIDITY'], 75.)
        self.assertTrue(pd.isna(full.loc[today, 'US10Y']))
        self.assertTrue(pd.isna(full.loc[today, 'FED_LIQUIDITY']))
        for name, data in self.files().items():
            self.assertNotIn(b'\r', data)
            part = pd.read_csv(io.BytesIO(data), index_col='Date', parse_dates=['Date'])
            expected = full.head(30) if name == 'markets_database_now.csv' else full
            pd.testing.assert_frame_equal(part, expected[part.columns])

    def test_disk_error_during_staging_leaves_prior_snapshot_intact(self):
        db.publish_snapshot(self.raw, self.root)
        before = self.files()
        with patch.object(Path, 'write_bytes', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                db.publish_snapshot(self.raw.assign(US10Y=self.raw.US10Y + .1), self.root)
        self.assertEqual(self.files(), before)
