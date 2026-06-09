# tests/test_features.py
import pytest
import pandas as pd
from utils.features import compute_form, compute_h2h, build_feature_row


def make_results(rows):
    return pd.DataFrame(
        rows,
        columns=['date', 'home_team', 'away_team', 'home_score', 'away_score', 'tournament', 'neutral']
    )


def test_form_returns_half_when_no_history():
    form = compute_form(make_results([]), 'Brazil', '2020-01-01')
    assert form == 0.5


def test_form_is_1_for_all_wins():
    df = make_results([
        ('2019-01-01', 'Brazil', 'Germany', 2, 0, 'Friendly', True),
        ('2019-03-01', 'Brazil', 'France', 1, 0, 'Friendly', True),
        ('2019-06-01', 'Brazil', 'Spain', 3, 1, 'Friendly', True),
    ])
    assert compute_form(df, 'Brazil', '2020-01-01') == pytest.approx(1.0)


def test_form_counts_away_wins():
    df = make_results([('2019-01-01', 'Germany', 'Brazil', 0, 2, 'Friendly', True)])
    assert compute_form(df, 'Brazil', '2020-01-01') == pytest.approx(1.0)


def test_h2h_returns_half_when_no_history():
    rate = compute_h2h(make_results([]), 'Brazil', 'Germany', '2020-01-01')
    assert rate == 0.5


def test_h2h_correct_winrate():
    df = make_results([
        ('2010-01-01', 'Brazil', 'Germany', 2, 0, 'Friendly', True),  # Brazil win
        ('2012-01-01', 'Germany', 'Brazil', 1, 0, 'Friendly', True),  # Germany win
        ('2014-01-01', 'Brazil', 'Germany', 1, 0, 'Friendly', True),  # Brazil win
    ])
    rate = compute_h2h(df, 'Brazil', 'Germany', '2020-01-01')
    assert rate == pytest.approx(2 / 3)


def test_build_feature_row_has_all_keys():
    elo_ratings = {'Brazil': 1800.0, 'Germany': 1700.0}
    row = build_feature_row('Brazil', 'Germany', elo_ratings, make_results([]), '2026-01-01')
    for key in ['elo_diff', 'team1_elo', 'team2_elo', 'team1_form',
                'team2_form', 'h2h_winrate', 'is_neutral', 'confederation_matchup']:
        assert key in row, f"Missing feature: {key}"


def test_build_feature_row_elo_diff():
    elo_ratings = {'Brazil': 1800.0, 'Germany': 1700.0}
    row = build_feature_row('Brazil', 'Germany', elo_ratings, make_results([]), '2026-01-01')
    assert row['elo_diff'] == pytest.approx(100.0)
    assert row['is_neutral'] == 1


def test_form_with_draw():
    df = make_results([('2019-01-01', 'Brazil', 'Germany', 1, 1, 'Friendly', True)])
    form = compute_form(df, 'Brazil', '2020-01-01')
    assert form == pytest.approx(1 / 3)


def test_form_respects_window():
    # 5 wins followed by 5 losses — with window=5, should see only the losses
    rows = []
    for i in range(5):
        rows.append((f'2018-0{i+1}-01', 'Brazil', 'Germany', 2, 0, 'Friendly', True))
    for i in range(5):
        rows.append((f'2019-0{i+1}-01', 'Germany', 'Brazil', 2, 0, 'Friendly', True))
    df = make_results(rows)
    form = compute_form(df, 'Brazil', '2020-01-01', window=5)
    assert form == pytest.approx(0.0)


def test_build_feature_row_not_neutral():
    elo_ratings = {'Brazil': 1800.0, 'Germany': 1700.0}
    row = build_feature_row('Brazil', 'Germany', elo_ratings, make_results([]), '2026-01-01',
                            is_neutral=False)
    assert row['is_neutral'] == 0


def test_confederation_encoding_raises_for_unknown_team():
    from utils.features import _encode_confederation_matchup
    with pytest.raises(KeyError):
        _encode_confederation_matchup('UnknownFC', 'Brazil')
