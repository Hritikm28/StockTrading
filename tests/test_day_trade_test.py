"""day_trade_test.py: Claude's picks are graded on NSE's open and close after
same-day costs, against the average of every stock it could have picked;
late or missing picks don't count as wins; the scorecard says "too early"
until there is enough data; the pack excludes NSE's watch list."""

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import costs
import day_trade_test as dt

DAY = date(2026, 11, 25)
UNI = ['AAA', 'BBB', 'CCC', 'DDD']


def rows(prices):
    """{sym: (open, close)} -> bhav rows."""
    return pd.DataFrame([{'symbol': s, 'series': 'EQ', 'open': o, 'close': c,
                          'prevclose': o, 'value': 1e8} for s, (o, c) in prices.items()])


TODAY = rows({'AAA': (100, 103), 'BBB': (100, 99), 'CCC': (100, 100.5), 'DDD': (100, 100)})


def doc(*syms):
    return {'date': DAY.isoformat(), 'picks': [{'symbol': s} for s in syms]}


def test_same_day_costs_are_about_a_fifth_of_a_percent():
    assert costs.intraday_cost(100_000) == pytest.approx(182.45, abs=0.5)
    # brokerage is capped at Rs 20 an order, so big orders cost a bit less
    assert costs.intraday_cost(1_000_000) / 1_000_000 < costs.intraday_cost(10_000) / 10_000 + 1e-9
    assert dt.COST_PCT == pytest.approx(0.182, abs=0.001)


def test_picks_are_graded_against_every_stock_after_costs():
    g = dt.grade_day(DAY, doc('AAA', 'CCC', 'BBB'), '2026-11-25T08:05:00+05:30', TODAY, UNI)
    c = dt.COST_PCT
    assert g['status'] == 'scored'
    assert [p['net_pct'] for p in g['picks']] == pytest.approx([3 - c, 0.5 - c, -1 - c], abs=1e-3)
    assert g['avg_pct'] == pytest.approx((2.5 - 3 * c) / 3, abs=1e-3)
    assert g['all_avg_pct'] == pytest.approx((2.5 - 4 * c) / 4, abs=1e-3)
    assert g['hits'] == 1 and g['all_hit_rate'] == 0.25
    assert g['excess_pct'] == pytest.approx(g['avg_pct'] - g['all_avg_pct'], abs=1e-3)


def test_unknown_duplicate_or_missing_picks_count_as_zero():
    g = dt.grade_day(DAY, doc('aaa.ns', 'AAA', 'ZZZ'), None, TODAY, UNI)
    syms = [p['symbol'] for p in g['picks']]
    assert syms == ['AAA', 'ZZZ', None]
    assert g['avg_pct'] == pytest.approx((3 - dt.COST_PCT) / 3, abs=1e-3)


def test_late_and_missing_picks_are_not_scored():
    late = dt.grade_day(DAY, doc('AAA', 'BBB', 'CCC'), '2026-11-25T09:16:00+05:30', TODAY, UNI)
    assert late['status'] == 'late' and 'avg_pct' not in late
    assert dt.grade_day(DAY, None, None, TODAY, UNI)['status'] == 'missed'
    # a UTC commit time before 09:15 IST is on time
    ok = dt.grade_day(DAY, doc('AAA', 'BBB', 'CCC'), '2026-11-25T03:40:00+00:00', TODAY, UNI)
    assert ok['status'] == 'scored'


def test_scorecard_waits_for_enough_days_then_judges():
    base = {'status': 'scored', 'hits': 1, 'all_hit_rate': 0.2, 'all_avg_pct': 0.0}
    few = [dict(base, date=f'2026-12-{i:02d}', avg_pct=0.5, excess_pct=0.5) for i in range(1, 6)]
    s = dt.scorecard(few)
    assert s['verdict'] == 'TOO_EARLY' and s['days_scored'] == 5
    assert s['value'] == round(100_000 * 1.005 ** 5)
    rng = np.random.default_rng(1)
    good = [dict(base, date=f'2027-01-{i:02d}', avg_pct=x, excess_pct=x)
            for i, x in enumerate(0.8 + rng.normal(0, 1, 30), 1)]
    assert dt.scorecard(good)['verdict'] == 'BEATING'
    noise = [dict(base, date=f'2027-01-{i:02d}', avg_pct=x, excess_pct=x)
             for i, x in enumerate(rng.normal(0, 1, 30), 1)]
    assert dt.scorecard(noise)['verdict'] in ('NO_DIFFERENCE', 'BEATING', 'LOSING')
    missed = few + [{'date': '2026-12-08', 'status': 'missed'}]
    assert dt.scorecard(missed)['days_missed'] == 1


def test_grade_all_grades_new_days_once_and_counts_a_missed_day():
    calls = []

    def fetch(d):
        calls.append(d)
        return {date(2026, 11, 25): TODAY,
                date(2026, 11, 26): TODAY,
                date(2026, 11, 27): pd.DataFrame()}.get(d)   # None: download failed

    picks = {'2026-11-25': (doc('AAA', 'BBB', 'CCC'), '2026-11-25T08:00:00+05:30')}
    days = dt.grade_all(date(2026, 11, 25), picks, fetch, UNI, [])
    assert [d['status'] for d in days] == ['scored']
    # next day: no picks file, a trading day -> missed; nothing regraded
    calls.clear()
    days = dt.grade_all(date(2026, 11, 26), picks, fetch, UNI, days)
    assert [d['status'] for d in days] == ['scored', 'missed'] and calls == [date(2026, 11, 26)]
    # tonight's empty file may be late: nothing settled yet
    assert len(dt.grade_all(date(2026, 11, 27), picks, fetch, UNI, days)) == 2
    # a failed download is retried the next night
    assert len(dt.grade_all(date(2026, 11, 30), picks, fetch, UNI, days)) == 2


def test_picks_on_a_holiday_are_settled_as_a_holiday_and_not_scored():
    picks = {'2026-11-24': (doc('AAA', 'BBB', 'CCC'), '2026-11-24T08:24:00+05:30')}
    holiday = lambda d: pd.DataFrame() if d == date(2026, 11, 24) else TODAY
    days = dt.grade_all(date(2026, 11, 24), picks, holiday, UNI, [])
    assert days == []                                   # same night: wait
    days = dt.grade_all(date(2026, 11, 25), picks, holiday, UNI, days)
    assert [(d['date'], d['status']) for d in days] == [('2026-11-24', 'holiday'),
                                                        ('2026-11-25', 'missed')]
    s = dt.scorecard(days)
    assert s['days_scored'] == 0 and s['days_missed'] == 1


def test_nothing_is_counted_before_the_first_picks():
    days = dt.grade_all(DAY, {}, lambda d: TODAY, UNI, [])
    assert days == []


def test_pack_leaves_out_the_watch_list_and_carries_news_and_results():
    idx = pd.bdate_range('2025-11-01', '2026-11-24')
    up = pd.DataFrame({'Close': np.linspace(100, 200, len(idx)),
                       'Volume': np.r_[np.full(len(idx) - 1, 1000.0), 3000.0]}, index=idx)
    frames = {'AAA': up, 'HFCL': up, 'BBB': up.iloc[:5]}
    filings = pd.DataFrame([
        {'pub': '2026-11-24T18:30:00', 'symbol': 'AAA', 'kind': 'announcement',
         'text': 'Order win worth Rs 500 crore', 'event_date': '', 'link': ''},
        {'pub': '2026-11-01T10:00:00', 'symbol': 'AAA', 'kind': 'announcement',
         'text': 'old news', 'event_date': '', 'link': ''},
        {'pub': '2026-11-20T10:00:00', 'symbol': 'AAA', 'kind': 'meeting',
         'text': 'Financial Results', 'event_date': '2026-11-27', 'link': ''}])
    p = dt.build_pack(date(2026, 11, 24), ['AAA.NS', 'HFCL.NS', 'BBB.NS'], frames,
                      industry_of={'AAA': 'Capital Goods'}.get, filings=filings,
                      dashboard={'lights': [{'name': 'Trend', 'status': 'green', 'text': 'up'}]},
                      blocked={'HFCL.NS'})
    assert p['universe'] == ['AAA']               # HFCL on the watch list, BBB too short
    a = p['stocks'][0]
    assert a['industry'] == 'Capital Goods' and a['vol_x'] == 3.0 and a['off_high'] == 0.0
    assert a['results_on'] == '2026-11-27'
    assert len(a['news']) == 1 and 'Order win' in a['news'][0]
    assert p['market']['lights'] == [{'name': 'Trend', 'text': 'up'}]
    json.dumps(p)                                 # the pack must be plain JSON


def test_picks_are_read_from_the_branch_with_their_commit_time(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = lambda *a: subprocess.run(['git', *a], check=True, capture_output=True)
    run('init', '-q', '-b', 'daily-picks')
    run('config', 'user.email', 't@example.com')
    run('config', 'user.name', 't')
    f = tmp_path / dt.PICKS_DIR / '2026-11-25.json'
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(doc('AAA', 'BBB', 'CCC')))
    run('add', '.')
    subprocess.run(['git', 'commit', '-q', '-m', 'picks'], check=True, capture_output=True,
                   env={'GIT_COMMITTER_DATE': '2026-11-25T08:01:00+05:30',
                        'GIT_AUTHOR_DATE': '2026-11-25T08:01:00+05:30',
                        'HOME': str(tmp_path), 'PATH': '/usr/bin:/bin'})
    got = dt.picks_from_git('daily-picks')
    assert list(got) == ['2026-11-25']
    d, made_at = got['2026-11-25']
    assert [p['symbol'] for p in d['picks']] == ['AAA', 'BBB', 'CCC']
    assert made_at == '2026-11-25T08:01:00+05:30'
    assert dt.picks_from_git('no-such-branch') == {}


def test_email_lines():
    day = dt.grade_day(DAY, doc('AAA', 'BBB', 'CCC'), None, TODAY, UNI)
    res = {'days': [day], 'summary': dt.scorecard([day])}
    line = dt.daily_html(res, DAY.isoformat())
    assert 'AAA' in line and 'random pick' in line
    assert dt.daily_html(res, '2026-11-26') == ''
    assert 'too early' in dt.weekly_html(res).lower() or 'luck' in dt.weekly_html(res)
    assert dt.weekly_html({}) == ''


def test_pack_ignores_a_holiday_copy_of_the_day_before():
    idx = pd.bdate_range('2025-11-01', '2026-11-24')
    frames = {}
    for i in range(12):
        c = np.linspace(100, 200, len(idx)) + i
        c[-1] = c[-2]                                   # 24 Nov: a copy of 23 Nov
        frames[f'S{i}'] = pd.DataFrame({'Close': c, 'Volume': 1000.0}, index=idx)
    p = dt.build_pack(date(2026, 11, 24), list(frames), frames)
    assert all(s['r1'] > 0 for s in p['stocks'])          # 23 Nov's real move


# --- the sell-at-+1% rule (any day, no stop-loss) ---------------------------
def bars(prices):
    """{sym: (open, high, close, prevclose)} -> bhav rows with highs."""
    return pd.DataFrame([{'symbol': s, 'series': 'EQ', 'open': o, 'high': h,
                          'close': c, 'prevclose': pc, 'value': 1e8}
                         for s, (o, h, c, pc) in prices.items()])


def scored_day(day, *picks):
    return {'date': day, 'status': 'scored',
            'picks': [{'symbol': s, 'open': o, 'net_pct': n} for s, o, n in picks]}


def test_target_rule_sells_at_plus_one_percent_on_any_day():
    days = [scored_day('2026-11-25', ('AAA', 100, 2.0), ('BBB', 100, -1.0),
                       ('CCC', 100, -2.0))]
    feed = {
        date(2026, 11, 25): bars({'AAA': (100, 102.5, 102, 99),     # hits same day
                                  'BBB': (100, 100.5, 99, 99),      # misses
                                  'CCC': (100, 100.2, 98, 99)}),
        date(2026, 11, 26): bars({'BBB': (99.5, 101.2, 100, 99),    # hits next day
                                  'CCC': (97, 98, 97, 98)}),
        date(2026, 11, 27): pd.DataFrame(columns=['symbol']),        # holiday
        date(2026, 11, 30): bars({'CCC': (103, 104, 103, 97)}),     # gaps above
    }
    t = dt.track_targets({}, days, date(2026, 11, 30), lambda d: feed.get(d))
    by = {p['symbol']: p for p in t['positions']}
    assert by['AAA']['same_day'] and by['AAA']['exit'] == pytest.approx(101)
    assert by['AAA']['net_pct'] == pytest.approx(1 - dt.COST_PCT, abs=1e-3)
    deliv = dt.target_cost_pct(False)
    assert deliv > dt.COST_PCT                       # overnight costs more
    assert by['BBB']['exit_date'] == '2026-11-26' and by['BBB']['days_held'] == 1
    assert by['BBB']['net_pct'] == pytest.approx(1 - deliv, abs=1e-3)
    assert by['CCC']['exit'] == 103                  # filled at the open
    assert t['summary']['sold_at_target'] == 3 and t['summary']['still_open'] == 0


def test_target_rule_keeps_losers_open_and_resumes_next_run():
    days = [scored_day('2026-11-25', ('AAA', 100, -3.0))]
    feed = {date(2026, 11, 25): bars({'AAA': (100, 100.5, 97, 99)})}
    t = dt.track_targets({}, days, date(2026, 11, 26), lambda d: feed.get(d))
    p = t['positions'][0]
    # the 26th failed to download: stop there, value at the 25th's close
    assert p['status'] == 'open' and p['checked_to'] == '2026-11-25'
    assert p['net_pct'] == pytest.approx(-3 - dt.target_cost_pct(False), abs=1e-3)
    s = t['summary']
    assert s['still_open'] == 1 and s['capital_stuck_rupees'] == 100_000
    assert s['same_day_rule_pnl_rupees'] == -3000
    feed[date(2026, 11, 26)] = bars({'AAA': (97, 101.5, 101, 97)})
    t2 = dt.track_targets(t, days, date(2026, 11, 26), lambda d: feed.get(d))
    assert t2['positions'][0]['status'] == 'closed'
    assert len(t2['positions']) == 1                 # not added twice


def test_target_rule_adjusts_for_a_bonus_issue():
    days = [scored_day('2026-11-25', ('AAA', 100, -1.0))]
    feed = {date(2026, 11, 25): bars({'AAA': (100, 100.5, 99, 99)}),
            # 1:1 bonus: prices halve and NSE's prevclose is adjusted to 49.5
            date(2026, 11, 26): bars({'AAA': (49.6, 50.2, 50, 49.5)})}
    t = dt.track_targets({}, days, date(2026, 11, 26), lambda d: feed.get(d))
    p = t['positions'][0]
    assert p['entry'] == pytest.approx(50) and p['target'] == pytest.approx(50.5)
    assert p['status'] == 'open'                     # 50.2 < 50.5: not a fake loss
    assert p['net_pct'] == pytest.approx(0 - dt.target_cost_pct(False), abs=1e-3)


def test_stop_loss_rule_sells_losers_at_minus_three_percent():
    days = [scored_day('2026-11-25', ('AAA', 100, -1.0), ('BBB', 100, -1.0),
                       ('CCC', 100, 0.5), ('DDD', 100, -5.0))]
    feed = {
        date(2026, 11, 25): bars({'AAA': (100, 100.5, 99, 99),
                                  'BBB': (100, 100.4, 99, 99),
                                  'CCC': (100, 101.5, 100.5, 99),   # touches both
                                  'DDD': (100, 100.2, 95, 99)}),
        date(2026, 11, 26): bars({'AAA': (98, 98.5, 97.5, 99),
                                  'BBB': (95, 96, 95.5, 99)}),      # gaps below
        date(2026, 11, 27): bars({'AAA': (97.5, 101.2, 101, 97.5)}),
    }
    lows = {('CCC', date(2026, 11, 25)): 96.5, ('DDD', date(2026, 11, 25)): 94.8,
            ('AAA', date(2026, 11, 26)): 97.2, ('BBB', date(2026, 11, 26)): 94.5,
            ('AAA', date(2026, 11, 27)): 97.4}

    def fetch(d):
        r = feed.get(d)
        if r is not None:
            r = r.copy()
            r['low'] = [lows.get((s, d), min(o, c)) for s, o, c in
                        zip(r['symbol'], r['open'], r['close'])]
        return r
    c = dt.track_targets({}, days, date(2026, 11, 27), fetch, stop_pct=3.0)
    by = {p['symbol']: p for p in c['positions']}
    assert by['AAA']['exit_reason'] == 'target' and by['AAA']['exit_date'] == '2026-11-27'
    assert by['BBB']['exit_reason'] == 'stop' and by['BBB']['exit'] == 95   # at the open
    # touched both on one day: counted as stopped out (the cautious reading)
    assert by['CCC']['exit_reason'] == 'stop' and by['CCC']['same_day']
    assert by['CCC']['net_pct'] == pytest.approx(-3 - dt.COST_PCT, abs=1e-3)
    assert by['DDD']['exit'] == pytest.approx(97)
    s = c['summary']
    assert s['sold_at_target'] == 1 and s['stopped_out'] == 3 and s['still_open'] == 0
    # without the stop (B), DDD is still open at -5% and CCC is sold at +1%
    b = dt.track_targets({}, days, date(2026, 11, 27), fetch)
    byb = {p['symbol']: p for p in b['positions']}
    assert byb['DDD']['status'] == 'open' and byb['CCC']['exit_reason'] == 'target'


def test_weekly_email_compares_the_three_rules():
    res = {'summary': dt.scorecard([{'date': '2026-11-25', 'status': 'scored',
                                     'hits': 1, 'all_hit_rate': 0.2,
                                     'avg_pct': 1, 'all_avg_pct': 0,
                                     'excess_pct': 1}]),
           'target': {'summary': {'picks': 3, 'sold_at_target': 2, 'still_open': 1,
                                  'open_avg_pct': -2.0, 'capital_stuck_rupees': 100_000,
                                  'pnl_rupees': 500, 'same_day_rule_pnl_rupees': 300}},
           'target_stop': {'summary': {'picks': 3, 'sold_at_target': 2,
                                       'stopped_out': 1, 'still_open': 0,
                                       'pnl_rupees': -400}}}
    html = dt.weekly_html(res)
    assert '<b>A</b>' in html and '<b>B</b>' in html and '<b>C</b>' in html
    assert '₹100,000 tied up' in html and '1 stopped out' in html and '₹-400' in html


# --- strategy D: the picking rule on its own ----------------------------------
def pack_of(as_of, stocks):
    return {'as_of': as_of, 'universe': [s['symbol'] for s in stocks], 'stocks': stocks}


def st(sym, r1, r20, oh, ind):
    return {'symbol': sym, 'r1': r1, 'r20': r20, 'off_high': oh, 'industry': ind,
            'r5': 0, 'vol_x': 1}


def test_rule_d_picks_dips_in_uptrends_one_per_industry():
    pk = pack_of('2026-11-24', [
        st('AAA', -1.0, 12, -1.0, 'Pharma'),
        st('BBB', -0.8, 8, -0.5, 'Pharma'),      # same industry, closer to high
        st('CCC', 3.0, 20, 0.0, 'Banks'),        # jumped: not a dip
        st('DDD', -1.5, 2, -1.0, 'IT'),          # weak trend
        st('EEE', -1.2, 6, -4.0, 'Autos'),
        st('FFF', -2.5, 9, -8.0, 'Metals'),      # only in the wider net
    ])
    assert dt.rule_d_picks(pk) == ['BBB', 'EEE', 'FFF']


def test_rule_d_uses_the_pack_from_the_night_before_and_is_graded_like_claude():
    packs = {'2026-11-24': pack_of('2026-11-24', [st('AAA', -1, 10, -1, 'X'),
                                                 st('BBB', -1, 10, -2, 'Y'),
                                                 st('CCC', -1, 10, -3, 'Z'),
                                                 st('DDD', 1, 10, 0, 'W')]),
             '2026-11-25': pack_of('2026-11-25', [st('DDD', -1, 10, 0, 'W')])}
    days = [{'date': '2026-11-25', 'status': 'scored', 'avg_pct': 0.0}]
    r = dt.grade_rule_d({}, days, packs, lambda d: TODAY, UNI)
    g = r['days'][0]
    assert g['pack_as_of'] == '2026-11-24'           # never the same day's pack
    assert [p['symbol'] for p in g['picks']] == ['AAA', 'BBB', 'CCC']
    assert g['avg_pct'] == pytest.approx((2.5 - 3 * dt.COST_PCT) / 3, abs=1e-3)
    assert r['summary']['d_beat_claude_days'] == 1
    # graded once: a second run keeps the stored day
    r2 = dt.grade_rule_d(r, days, packs, lambda d: None, UNI)
    assert r2['days'][0]['avg_pct'] == g['avg_pct']


def test_rules_version_is_recorded():
    d = doc('AAA', 'BBB', 'CCC')
    d['rules_version'] = 2
    assert dt.grade_day(DAY, d, None, TODAY, UNI)['rules_version'] == 2
