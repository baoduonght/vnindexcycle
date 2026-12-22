"""Exercise the real training and scoring data paths with local fixtures only."""
from contextlib import chdir, redirect_stdout
from importlib.util import find_spec
import io
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from execution_policy import valid_bar, valid_prices
from run_audit import STRATEGY_DEFAULTS


HAS_STACK = all(find_spec(name) for name in ('pandas', 'numpy', 'requests', 'sklearn', 'xgboost'))
if HAS_STACK:
    import numpy as np
    import pandas as pd
    import market_data as data
    with patch.dict(os.environ, STRATEGY_DEFAULTS, QUANT_OFFLINE='1', VN30_PREFETCH='0', PYTHON_DOTENV_DISABLED='1',
                    ENTRY_MODE='balanced', RUN_EXPECTED_ENTRY_MODE='balanced'):
        import quant_bot
        import train_bot


@unittest.skipUnless(HAS_STACK, 'Install requirements-winrate.txt to test market data')
class MarketDataTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        Path('data').mkdir()
        self.dates = pd.date_range('2024-01-02', periods=60)
        self.bars = pd.DataFrame(dict(Date=self.dates, Open=9, High=11, Low=8, Close=10, Volume=100))
        self.epochs = [int(d.tz_localize(data.MARKET_TZ).timestamp()) for d in self.dates]
        self.raw = dict(s='ok', t=self.epochs, o=[9]*60, h=[11]*60, l=[8]*60, c=[10]*60, v=[100]*60)

    def test_interchangeable_dates_from_offline_csv_and_three_http_providers(self):
        self.bars.to_csv('data/ABC.csv', index=False)
        local = data.read_local_ohlcv('ABC')
        self.assertEqual(str(local.Date.dtype), 'datetime64[ns]')
        for provider in ('DNSE_ENTRADE', 'VNDIRECT', 'TCBS'):
            for scale in (1, 1000):
                dates = [v * scale for v in self.epochs]
                if provider == 'TCBS':
                    bars = self.bars.drop(columns='Date').rename(columns=str.lower)
                    bars['tradingDate'] = dates
                    payload = {'data': bars.to_dict('records')}
                else:
                    payload = dict(self.raw, t=dates)
                with self.subTest(provider=provider, scale=scale):
                    result = data.decode_ohlcv(payload, provider)
                    pd.testing.assert_series_equal(result.Date, local.Date)
        earlier = data.decode_ohlcv(dict(self.raw, t=[v-1 for v in self.epochs]), 'VNDIRECT')
        self.assertEqual(earlier.Date.iloc[0], pd.Timestamp('2024-01-01'))

    def test_mixed_timezones_and_naive_local_evenings_are_not_shifted_twice(self):
        days = data.session_dates(pd.Series(['2024-01-01T17:00:00Z', '2024-01-03T00:00:00+07:00',
                                             '2024-01-04 23:59:59', '2024-01-05',
                                             '2024-01-05T12:00:00-05:00']))
        self.assertEqual(days.tolist(), list(self.dates[:5]))
        for invalid in (True, 20240102, 123, '2024-02-30', 1704128400000000000):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                data.session_dates(pd.Series([invalid]))

    def test_provider_warnings_precede_a_successful_response(self):
        for bot in (quant_bot, train_bot):
            replies = [Mock(status_code=503), Mock(status_code=200, **{'json.return_value': {}}),
                       Mock(status_code=200, **{'json.return_value': self.raw})]
            sources = [(name, 'unused') for name in ('DNSE_ENTRADE', 'TCBS', 'VNDIRECT')]
            with (self.subTest(bot=bot), patch.object(bot, 'QUANT_OFFLINE', False),
                  patch.object(bot, 'ohlcv_sources', return_value=sources),
                  patch.object(bot.requests, 'get', side_effect=replies), self.assertLogs(level='WARNING') as logs):
                self.assertEqual(bot.fetch_ticker_data('ABC').Data_Source.iloc[0], 'VNDIRECT')
            self.assertIn('ABC: DNSE_ENTRADE HTTP 503', logs.output[0])
            self.assertIn('ABC from TCBS', logs.output[1])

    def test_no_synthetic_fallback_and_both_consumers_reject_marked_bars(self):
        self.bars.rename(columns={'Close': 'VNINDEX', 'Volume': 'VN_VOLUME'}).to_csv(
            'data/markets_database10years.csv', index=False)
        with patch.object(data, '_tradingview', side_effect=ImportError), self.assertLogs('market_data'):
            self.assertIsNone(data.fallback_ohlcv('VNINDEX', 100))
        synthetic = self.bars.assign(Data_Quality='SYNTHETIC_CLOSE_ONLY')
        for bot in (quant_bot, train_bot):
            with (self.subTest(bot=bot), patch.dict(os.environ, FORCE_RETRAIN_HISTORY='1'),
                  patch.object(bot, 'fetch_ticker_data', return_value=synthetic), redirect_stdout(io.StringIO()),
                  self.assertRaisesRegex(ValueError, 'VNINDEX: real OHLCV')):
                bot.main()

    def test_no_network_when_file_is_broken_or_offline(self):
        for bot in (quant_bot, train_bot):
            with (self.subTest(bot=bot), patch.object(bot.requests, 'get') as get,
                  patch.object(data, '_tradingview') as tv):
                with patch.object(bot, 'QUANT_OFFLINE', True):
                    self.assertIsNone(bot.fetch_ticker_data('MISSING'))
                with patch.object(bot, 'QUANT_OFFLINE', False):
                    for bad in (self.bars.assign(Volume=True), self.bars.assign(High=3),
                                self.bars.assign(Volume=np.inf), self.bars.assign(Date=self.dates[0]),
                                self.bars.assign(Data_Quality='SYNTHETIC_CLOSE_ONLY'), self.bars.iloc[:50]):
                        bad.to_csv('data/ABC.csv', index=False)
                        with self.assertRaisesRegex(ValueError, 'Invalid local OHLCV .*ABC.csv'):
                            bot.fetch_ticker_data('ABC')
                get.assert_not_called()
                tv.assert_not_called()

    def test_boolean_in_one_json_cell_is_rejected_before_numeric_conversion(self):
        self.assertFalse(valid_prices(np.bool_(True)))
        self.assertFalse(valid_bar(9, 11, np.bool_(True), 10))
        for key in ('v', 'l'):
            payload = dict(self.raw, **{key: [True] + self.raw[key][1:]})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'boolean'):
                data.decode_ohlcv(payload, 'VNDIRECT')

    def test_bad_payload_cannot_broadcast_one_scalar_across_all_bars(self):
        for provider, payload in [('VNDIRECT', dict(self.raw, v=100)), ('TCBS', {'data': [None]})]:
            with self.subTest(provider=provider), self.assertRaises(ValueError):
                data.decode_ohlcv(payload, provider)

    def test_two_modes_fetch_each_ticker_once_and_use_the_same_scored_breadth(self):
        from run_audit import strategy_settings
        symbols = [f'T{i:02}' for i in range(15)]
        dates = pd.bdate_range('2022-01-03', periods=150)
        i = np.arange(len(dates))
        price = 20 + .02*i
        bars = pd.DataFrame(dict(Date=dates, Open=price-.01, High=price+.05, Low=price-.1,
                                 Close=price, Volume=1000., Data_Quality='REAL_OHLC'))
        macro = pd.DataFrame(dict(Date=dates, DXY=95+i/100, US10Y=3+i/1000, USD_VND=23000+i))
        macro.to_csv('data/markets_database10years.csv', index=False)
        Path('models').mkdir()
        Path('models/xgboost_model_2022.json').touch()

        def fetch(ticker, n_bars):
            return bars.iloc[-60:].copy() if ticker == symbols[-1] else bars.copy()

        model = Mock(feature_names_in_=['VN_Breadth_MA50'])
        model.predict_proba.side_effect = lambda x: np.full((len(x), 2), .5)
        with (patch.object(quant_bot, 'ALL_HISTORICAL_VN30_TICKERS', symbols),
              patch.object(quant_bot, 'fetch_ticker_data', side_effect=fetch) as fetcher,
              patch.object(quant_bot, 'get_vn30_constituents', return_value=symbols),
              patch.object(quant_bot.xgb, 'XGBClassifier', return_value=model),
              patch.object(quant_bot, 'run_ai_quant_system', wraps=quant_bot.run_ai_quant_system) as runner,
              patch.object(quant_bot, 'send_telegram_msg'), redirect_stdout(io.StringIO()),
              patch.dict(os.environ, DUAL_MODE='true', AI_PERCENTILE_FLOOR='0.45')):
            quant_bot.main()
        self.assertEqual([c.args[0] for c in fetcher.call_args_list], ['VNINDEX'] + symbols)
        model.predict_proba.assert_called_once()
        feature = model.predict_proba.call_args.args[0]['VN_Breadth_MA50']
        self.assertTrue(pd.isna(feature.iloc[30]))  # 14 valid pairs, not a neutral 0.5.
        self.assertEqual(feature.iloc[-1], 1.)
        self.assertEqual(runner.call_count, 2)
        for call in runner.call_args_list:
            for key, expected in strategy_settings({}).items():
                self.assertEqual(call.kwargs[key.lower()], expected, key)

    def test_breadth_requires_fifteen_distinct_finite_pairs(self):
        close = pd.DataFrame([[11.]*30])
        ma = pd.DataFrame([[10.]*30])
        for count in (0, 1, 14):
            with self.subTest(count=count):
                self.assertTrue(math.isnan(data.breadth_above_ma50(0, list(range(count))*2, close, ma)))
        ma.iloc[0, 15:] = np.nan
        close.iloc[0, :9] = 10
        self.assertEqual(data.breadth_above_ma50(0, range(30), close, ma), 6/15)
        close.iloc[0, :15] = 9
        self.assertEqual(data.breadth_above_ma50(0, range(30), close, ma), 0.0)
        close.iloc[0, 0] = np.inf
        self.assertTrue(math.isnan(data.breadth_above_ma50(0, range(30), close, ma)))
