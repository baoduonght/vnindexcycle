"""Sell priority rules plus real multiday ledgers when the trading stack is installed."""
from contextlib import chdir, redirect_stdout
from importlib.util import find_spec
import io
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from execution_policy import LEADER_SALE, MACRO_SALE, merge_pending_sells, plan_priority_exit
from run_audit import STRATEGY_DEFAULTS


HAS_STACK = all(find_spec(name) for name in ('pandas', 'numpy', 'requests', 'xgboost'))
if HAS_STACK:
    import numpy as np
    import pandas as pd
    with patch.dict(os.environ, STRATEGY_DEFAULTS, QUANT_OFFLINE='1', VN30_PREFETCH='0',
                    PYTHON_DOTENV_DISABLED='1', ENTRY_MODE='balanced', RUN_EXPECTED_ENTRY_MODE='balanced'):
        import quant_bot as bot


class SellPriorityTests(unittest.TestCase):
    def plan(self, **changes):
        state = dict(profit_margin=0, stop=-0.10, member=True, portfolio_stop=False,
                     macro_breakdown=False, asymmetric=True, rebalance=True, qty=400)
        return plan_priority_exit(**dict(state, **changes))

    def test_full_order_beats_half_order_in_either_direction(self):
        for full in (MACRO_SALE, 'SELL (Rời rổ VN30)', 'SELL (Portfolio Stop -18%)',
                     'SELL (Cắt lỗ động ATR -10.0%)'):
            for pair in [(full, LEADER_SALE), (LEADER_SALE, full)]:
                orders = [('AAA', pair[0]), ('BBB', LEADER_SALE), ('AAA', pair[1])]
                self.assertEqual(merge_pending_sells(orders), {'AAA': full, 'BBB': LEADER_SALE})

    def test_risk_exits_beat_leader_including_missing_close(self):
        for trigger, reason in [
            (dict(profit_margin=-.10), 'SELL (Cắt lỗ động ATR -10.0%)'),
            (dict(portfolio_stop=True), 'SELL (Portfolio Stop -18%)'),
            (dict(macro_breakdown=True), MACRO_SALE),
            (dict(member=False), 'SELL (Rời rổ VN30)'),
            (dict(profit_margin=None, member=False), 'SELL (Rời rổ VN30)'),
            (dict(profit_margin=None, portfolio_stop=True), 'SELL (Portfolio Stop -18%)'),
        ]:
            with self.subTest(trigger=trigger):
                plan = self.plan(**trigger)
                self.assertEqual(plan.reason, reason)
                self.assertFalse(plan.keep_rebalance)

    def test_macro_and_portfolio_cooldown_are_independent_of_logged_priority(self):
        self.assertFalse(self.plan(portfolio_stop=True).starts_cooldown)
        self.assertTrue(self.plan(macro_breakdown=True).starts_cooldown)
        self.assertTrue(self.plan(macro_breakdown=True, portfolio_stop=True).starts_cooldown)
        both = self.plan(macro_breakdown=True, portfolio_stop=True, profit_margin=-.11)
        self.assertIn('ATR', both.reason)
        self.assertTrue(both.starts_cooldown)
        for cushion, asymmetric in [(.05, True), (.03, False)]:
            plan = self.plan(macro_breakdown=True, profit_margin=cushion, asymmetric=asymmetric)
            self.assertFalse(plan.starts_cooldown)
            self.assertTrue(plan.keep_rebalance)
            self.assertIsNone(plan.reason)

    def test_missing_price_preserves_request_and_ten_percent_cancels_it(self):
        for margin in (None, math.nan, math.inf):
            plan = self.plan(profit_margin=margin)
            self.assertIsNone(plan.reason)
            self.assertTrue(plan.keep_rebalance)
        for margin in (.10, math.nextafter(.10, 0), .11):
            for macro in (False, True):
                plan = self.plan(profit_margin=margin, macro_breakdown=macro)
                self.assertFalse(plan.keep_rebalance)
                self.assertIsNone(plan.reason)
        self.assertEqual(self.plan(profit_margin=.099, qty=200).reason, LEADER_SALE)
        self.assertIsNone(self.plan(qty=100).reason)
        self.assertFalse(self.plan(qty=100).keep_rebalance)


# First signal on session 1, VCB fill on 2, BID upgrade on 3, fill on 4.
# The other constituents provide breadth but have no entry signal.
BASKET = ['VCB', 'BID', 'CTG', 'FPT'] + [f'X{i:02}' for i in range(26)]


def replay_inputs(count, *, atr=.45, coverage=30):
    days = pd.bdate_range('2025-01-06', periods=count)
    market = pd.DataFrame(dict(Date=days, VNINDEX=125., MA20=113 + .1*np.arange(count), MA50=110.,
                               MA100=105., MA200=100., ADX=25., ATR_PCT=.01))
    tickers = BASKET[:coverage]

    def frame(price, suffix=''):
        return pd.DataFrame(price, columns=[ticker + suffix for ticker in tickers], index=days)

    return dict(df_clean=market, stocks_close=frame(20.), stocks_open=frame(20.),
                stocks_high=frame(20.05, '_H'), stocks_low=frame(19.9, '_L'),
                stocks_volume=frame(1500., '_V'), stocks_high_20=frame(19.8),
                stocks_vol_ma20=frame(1000., '_V'), stocks_ma20=frame(18.),
                stocks_ma50=frame(18.), stocks_atr=frame(atr), stocks_rsi=None, stocks_ret20=None,
                ai_dict={'VCB': {'2025-01-07': .65}, 'BID': {'2025-01-09': .73}},
                loaded_tickers=tickers)


def bar(data, i, ticker, opening, high, low, close):
    day = data['df_clean'].Date.iloc[i]
    data['stocks_open'].at[day, ticker] = opening
    data['stocks_high'].at[day, ticker + '_H'] = high
    data['stocks_low'].at[day, ticker + '_L'] = low
    data['stocks_close'].at[day, ticker] = close


@unittest.skipUnless(HAS_STACK, 'Install requirements-winrate.txt for multiday replay')
class SellLedgerTests(unittest.TestCase):
    def replay(self, data, mode='balanced', basket=None):
        self.decisions = []
        with patch.object(bot, 'get_vn30_constituents', side_effect=basket or (lambda _: BASKET)):
            return bot.run_ai_quant_system(**data, entry_mode=mode, decision_log=self.decisions)

    def test_missing_or_locked_open_upgrades_half_to_full_atr_with_one_fill_and_one_pnl(self):
        for mode in ('baseline', 'balanced', 'profit_guard'):
            for opening in (math.nan, 18.64):  # 0.932 * prior Close
                with self.subTest(mode=mode, opening=opening):
                    before = self.replay(replay_inputs(5), mode)
                    self.assertEqual(before[6], [('VCB', LEADER_SALE)])
                    qty = before[4]['VCB']['qty']
                    self.assertEqual(before[4]['VCB']['hold_days'], 3)
                    for n in (6, 7):
                        data = replay_inputs(n)
                        bar(data, 5, 'VCB', opening, 18.64, 18.60, 18.60)
                        if n == 7:
                            bar(data, 6, 'VCB', 18.7, 19., 18.6, 18.8)
                        log, _, _, _, held, _, pending, completed = self.replay(data, mode)
                        if n == 6:
                            self.assertEqual(len(pending), 1)
                            self.assertIn('ATR', pending[0][1])
                            self.assertEqual(held['VCB']['qty'], qty)
                            self.assertFalse(completed)
                        else:
                            self.assertFalse(pending)
                            self.assertNotIn('VCB', held)
                            self.assertEqual(len(log), 3)
                            self.assertEqual(len(completed), 1)
                            sell = log.iloc[-1]
                            self.assertTrue(sell.Action.startswith('SELL_FULL'))
                            self.assertEqual((sell.Shares, sell.Rem_Shares, sell.Price), (qty, 0, 18.7))
                            self.assertEqual(sell.PnL_VND, completed[0]['Total_PnL_VND'])

    def test_macro_protects_cushion_and_does_not_erase_unevaluated_request(self):
        for close in (math.nan, math.inf, 21., 21.5, 22.):
            for n in (5, 6):
                data = replay_inputs(n)
                data['df_clean'].loc[4, 'VNINDEX'] = 95.
                bar(data, 4, 'VCB', 20., close, 19.9, close)
                if n == 6:
                    bar(data, 5, 'VCB', 21., 21.3, 20.8, 21.)
                _, nav, _, _, held, _, orders, _ = self.replay(data)
                with self.subTest(close=close, n=n):
                    self.assertTrue(np.isfinite(nav.NAV.to_numpy(dtype=float)).all())
                    self.assertTrue(math.isfinite(held['VCB']['highest']))
                    self.assertFalse(any(d['Stage'] == 'macro_exit' for d in self.decisions))
                    self.assertEqual(held['VCB']['rebalance_for_leader'], n == 5 and close != 22.)
                    self.assertEqual(orders, [('VCB', LEADER_SALE)] if n == 6 and close != 22. else [])

    def test_no_cooldown_before_settlement_or_on_repeated_deferrals(self):
        data = replay_inputs(4)
        data['df_clean'].loc[2, 'VNINDEX'] = 95.
        held = self.replay(data)[4]
        self.assertEqual(held['VCB']['hold_days'], 2)
        self.assertFalse(any('cooldown' in d['Reason'] for d in self.decisions))
        data = replay_inputs(7)
        data['df_clean'].loc[5:, 'VNINDEX'] = 95.
        for i in (5, 6):
            bar(data, i, 'VCB', math.nan, 20.05, 19.9, 20.)
        bar(data, 6, 'BID', 21., 21.2, 21., 21.1)
        self.assertEqual(self.replay(data)[6], [('VCB', MACRO_SALE)])
        self.assertEqual([d['Ticker'] for d in self.decisions if d['Stage'] == 'macro_exit'], ['VCB'])

    def test_portfolio_stop_during_macro_blocks_exactly_ten_following_sessions(self):
        data = replay_inputs(17)
        data['df_clean'].loc[5, 'VNINDEX'] = 95.
        bar(data, 5, 'VCB', math.nan, 19.2, 18.9, 19.)
        bar(data, 5, 'BID', .5, .5, .5, .5)  # Large loss on the unsettled position.
        log, _, _, _, _, _, _, completed = self.replay(data)
        self.assertIn('Portfolio Stop', log.iloc[-1].Action)
        self.assertEqual(len(completed), 1)
        blocked = [d['Date'] for d in self.decisions if d['Stage'] == 'market' and 'cooldown' in d['Reason']]
        # Trigger session plus the ten sessions after it, not the eleventh.
        self.assertEqual(blocked, data['df_clean'].Date.dt.strftime('%Y-%m-%d').tolist()[5:16])

    def test_profit_guard_intraday_exit_clears_half_sale_after_failed_open(self):
        data = replay_inputs(7)
        bar(data, 4, 'VCB', 20., 22.1, 19.9, 21.2)
        bar(data, 5, 'VCB', 19.7, 20.8, 19.6, 20.2)
        log, _, _, _, held, _, orders, completed = self.replay(data, 'profit_guard')
        self.assertEqual(len(log), 3)
        self.assertEqual(len(completed), 1)
        self.assertIn('Bảo vệ lãi', log.iloc[-1].Action)
        self.assertEqual(log.iloc[-1].Price, 20.2)
        self.assertNotIn('VCB', held)
        self.assertFalse(orders)
        self.assertIn('defer_near_limit_down', [d['Reason'] for d in self.decisions])

    def test_sector_projection_keeps_partial_and_rechecks_a_deferred_full_at_open(self):
        for leaves in (False, True):
            for n in (6, 7, 8):
                data = replay_inputs(n)
                data['ai_dict']['CTG'] = {'2025-01-13': .90}
                bar(data, 5, 'VCB', math.nan, math.nan, math.nan, math.nan)
                if n >= 7:
                    bar(data, 6, 'VCB', 16., 16.2, 15.8, 16.)
                if n == 8:
                    bar(data, 7, 'VCB', 16., 16.2, 15.8, 16.)

                def basket(day):
                    return BASKET[1:] if leaves and day >= '2025-01-13' else BASKET

                with self.subTest(leaves=leaves, n=n):
                    log, _, _, _, held, buys, orders, completed = self.replay(data, basket=basket)
                    self.assertEqual(set(held), {'VCB', 'BID'} if n < 8 else {'BID'})
                    if n < 8:
                        self.assertEqual(len(orders), 1)
                        self.assertEqual(orders[0][0], 'VCB')
                        expected = 'Rời rổ VN30' if leaves else ('ATR' if n == 7 else LEADER_SALE)
                        self.assertIn(expected, orders[0][1])
                    else:
                        self.assertFalse(orders)
                        self.assertEqual(len(completed), 1)
                        self.assertEqual(log.iloc[-1].Price, 16.)
                        self.assertEqual(log.iloc[-1].Rem_Shares, 0)
                        self.assertIn('Rời rổ VN30' if leaves else 'ATR', log.iloc[-1].Action)
                    self.assertEqual([b['ticker'] for b in buys], ['CTG'] if leaves and n == 6 else [])
                    if n >= 7:
                        self.assertIn('fallback_reference', [d['Reason'] for d in self.decisions])
                        self.assertIn('defer_near_limit_down', [d['Reason'] for d in self.decisions])

    def test_no_signal_when_breadth_or_baseline_bar_is_missing(self):
        synthetic = replay_inputs(2)
        synthetic['df_clean']['Data_Quality'] = 'SYNTHETIC_CLOSE_ONLY'
        with self.assertRaisesRegex(ValueError, 'real OHLCV'):
            self.replay(synthetic)
        for coverage in (1, 14, 15):
            buys = self.replay(replay_inputs(2, coverage=coverage))[5]
            self.assertEqual(bool(buys), coverage == 15)
            self.assertEqual(any('insufficient_breadth' in d['Reason'] for d in self.decisions), coverage < 15)
        data = replay_inputs(2)
        bar(data, 1, 'VCB', math.nan, 20.05, 19.9, 20.)
        self.assertFalse(self.replay(data, 'baseline')[5])
        quality, = [d for d in self.decisions if d['Stage'] == 'quality_signal']
        self.assertEqual(quality['Reason'], 'invalid_signal_ohlc')
        self.assertIsNone(quality['Open'])
        json.dumps(self.decisions, allow_nan=False)

    def test_telegram_describes_a_risk_ceiling_and_conditional_swap(self):
        risk_order, = self.replay(replay_inputs(2, atr=2.))[5]
        self.assertLess(risk_order['target_weight'], .14)
        self.assertIn(f"Trần {risk_order['target_weight']:.2%} NAV", bot.pending_buy_message(risk_order))
        self.assertNotIn('bán 50%', bot.pending_buy_message(risk_order))
        leader, = self.replay(replay_inputs(4), 'baseline')[5]
        text = bot.pending_buy_message(leader)
        self.assertIn('Trần 20.00% NAV trước giới hạn tiền mặt và tỷ trọng', text)
        self.assertIn('Leader khớp mới xét bán 50% VCB', text)
        self.assertIn('lãi dưới 10%', text)

    def test_half_exposure_can_reject_the_announced_leader_at_open(self):
        # MA20 < Index < MA200 allows entry, but the cap is only half of NAV.
        for n in (4, 5):
            data = replay_inputs(n)
            data['df_clean']['MA200'] = 130.
            data['ai_dict']['FPT'] = {'2025-01-07': .68}
            for ticker in ('VCB', 'FPT'):
                for day in range(3, n):
                    bar(data, day, ticker, 25., 25.05, 24.9, 25.)
            _, nav, _, _, held, buys, orders, _ = self.replay(data, 'baseline')
            self.assertEqual(set(held), {'VCB', 'FPT'})
            self.assertFalse(held['VCB']['rebalance_for_leader'])
            self.assertFalse(orders)
            if n == 4:
                self.assertEqual(buys[0]['target_weight'], .2)
                self.assertLess(nav.Cash.iloc[-1]/nav.NAV.iloc[-1] - .5, .10)
            else:
                self.assertTrue(any(d['Reason'] == 'insufficient_budget' and d['Ticker'] == 'BID'
                                    for d in self.decisions))

@unittest.skipUnless(HAS_STACK, 'Install requirements-winrate.txt for dual-mode replay')
class DualModeTests(unittest.TestCase):
    def run_modes(self, primary, dual, coverage=30):
        inputs = replay_inputs(7, atr=2., coverage=coverage)
        bar(inputs, 4, 'VCB', 20., 22.1, 19.9, 21.2)
        bar(inputs, 5, 'VCB', 19.7, 20.8, 19.6, 20.2)
        scores = pd.DataFrame([{'Ticker': 'VCB', 'Date': '2025-01-07', 'AI_Score': .65}])
        snapshot = (inputs, [], [], scores)
        with (patch.dict(os.environ, DUAL_MODE=str(dual), TELEGRAM_BOT_TOKEN='', TELEGRAM_CHAT_ID='',
                         BOT_TOKEN='', CHAT_ID=''), patch.object(bot, 'ENTRY_MODE', primary),
              patch.object(bot, 'prepare_inputs', return_value=snapshot) as prepare,
              patch.object(bot, 'get_vn30_constituents', return_value=BASKET),
              patch.object(bot, 'run_ai_quant_system', wraps=bot.run_ai_quant_system) as run,
              patch.object(bot.requests, 'post') as post, redirect_stdout(io.StringIO()) as log):
            results = bot.main(initial_capital=175_000_000.)
        prepare.assert_called_once_with()
        post.assert_not_called()
        self.assertEqual(run.call_count, 2 if dual else 1)
        for call in run.call_args_list:
            for key in ('df_clean', 'stocks_open', 'stocks_close', 'ai_dict'):
                self.assertIs(call.kwargs[key], inputs[key])
        if dual:
            self.assertIsNot(run.call_args_list[0].kwargs['decision_log'], run.call_args_list[1].kwargs['decision_log'])
        return results, log.getvalue()

    def test_comparison_uses_one_snapshot_and_fresh_metrics_for_each_mode(self):
        for first, second in [('balanced', 'profit_guard'), ('quality', 'balanced')]:
            with self.subTest(first=first), TemporaryDirectory() as tmp, chdir(tmp):
                root = Path('outputs')
                for mode in (first, second):
                    (root/mode).mkdir(parents=True)
                    (root/mode/'daily_nav.csv').write_text('NAV\n-999\n')
                results, log = self.run_modes(first, True)
                self.assertIn(f'SUMMARY COMPARISON: {first.upper()} vs {second.upper()}', log)
                primary = json.loads((root/'run_manifest.json').read_bytes())
                self.assertEqual(primary['entry_mode'], first)
                self.assertEqual(primary['comparison_modes'], [first, second])
                self.assertEqual(primary['effective_config']['ai_percentile_floor'], .55)
                self.assertEqual(primary['effective_config']['ai_percentile_cap'], .60)
                self.assertNotEqual((root/first/'trading_log.csv').read_bytes(),
                                    (root/second/'trading_log.csv').read_bytes())
                for name in ('run_manifest.json', 'trading_log.csv', 'completed_trades.csv',
                             'daily_nav.csv', 'signal_diagnostics.csv'):
                    self.assertEqual((root/first/name).read_bytes(), (root/name).read_bytes())
                for mode in (first, second):
                    manifest = json.loads((root/mode/'run_manifest.json').read_bytes())
                    self.assertEqual(manifest['input_frames_sha256'], primary['input_frames_sha256'])
                    self.assertEqual(manifest['entry_policy']['name'], mode)
                    self.assertEqual(log.count(f'[{mode.upper()}] SIÊU RADAR VN30'), 1)
                    nav = pd.read_csv(root/mode/'daily_nav.csv').NAV.iloc[-1]
                    self.assertGreater(nav, 0)
                    self.assertEqual(nav, round(results[mode]['nav']))
                    self.assertAlmostEqual(results[mode]['return_pct'], (nav / 175_000_000 - 1)*100, places=5)

    def test_single_run_does_not_publish_old_comparison_folders(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            results, log = self.run_modes('profit_guard', False, coverage=14)
            self.assertEqual(list(results), ['profit_guard'])
            self.assertIn('Thiếu độ rộng: dưới 15 mã', log)
            self.assertNotIn('SUMMARY COMPARISON', log)
            manifest = json.loads(Path('outputs/run_manifest.json').read_bytes())
            self.assertEqual(manifest['effective_config']['min_breadth_members'], 15)
            self.assertEqual(manifest['comparison_modes'], [])
            self.assertEqual(manifest['entry_mode'], 'profit_guard')
