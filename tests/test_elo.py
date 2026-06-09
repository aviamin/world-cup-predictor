# tests/test_elo.py
import pandas as pd
from utils.elo import compute_elo_ratings, ELO_INITIAL


def make_results(rows):
    return pd.DataFrame(
        rows,
        columns=['date', 'home_team', 'away_team', 'home_score', 'away_score', 'tournament', 'neutral']
    )


def test_winner_gains_rating():
    df = make_results([('2010-01-01', 'Brazil', 'Germany', 2, 0, 'Friendly', True)])
    ratings, _, _ = compute_elo_ratings(df)
    assert ratings['Brazil'] > ELO_INITIAL
    assert ratings['Germany'] < ELO_INITIAL


def test_draw_between_equal_teams_barely_moves_ratings():
    # two teams starting at 1500 draw on neutral ground — ratings should barely shift
    df = make_results([('2010-01-01', 'Brazil', 'Germany', 1, 1, 'Friendly', True)])
    ratings, _, _ = compute_elo_ratings(df)
    assert ratings['Brazil'] == ELO_INITIAL
    assert ratings['Germany'] == ELO_INITIAL


def test_world_cup_moves_ratings_more_than_friendly():
    df_wc = make_results([('2010-01-01', 'Brazil', 'Germany', 2, 0, 'FIFA World Cup', True)])
    df_fr = make_results([('2010-01-01', 'Brazil', 'Germany', 2, 0, 'Friendly', True)])
    ratings_wc, _, _ = compute_elo_ratings(df_wc)
    ratings_fr, _, _ = compute_elo_ratings(df_fr)
    assert (ratings_wc['Brazil'] - ELO_INITIAL) > (ratings_fr['Brazil'] - ELO_INITIAL)


def test_neutral_venue_suppresses_home_advantage():
    # home win at a real home ground gives less ELO gain than neutral win
    # because model expected more from the home team to begin with
    df_home = make_results([('2010-01-01', 'Brazil', 'Germany', 1, 0, 'Friendly', False)])
    df_neut = make_results([('2010-01-01', 'Brazil', 'Germany', 1, 0, 'Friendly', True)])
    ratings_home, _, _ = compute_elo_ratings(df_home)
    ratings_neut, _, _ = compute_elo_ratings(df_neut)
    # neutral win is more impressive (not expected), so ELO gain is larger
    assert ratings_neut['Brazil'] > ratings_home['Brazil']


def test_larger_margin_moves_ratings_more():
    df_big = make_results([('2010-01-01', 'Brazil', 'Germany', 5, 0, 'Friendly', True)])
    df_small = make_results([('2010-01-01', 'Brazil', 'Germany', 1, 0, 'Friendly', True)])
    ratings_big, _, _ = compute_elo_ratings(df_big)
    ratings_small, _, _ = compute_elo_ratings(df_small)
    assert ratings_big['Brazil'] > ratings_small['Brazil']


def test_history_contains_all_teams():
    df = make_results([
        ('2010-01-01', 'Brazil', 'Germany', 2, 1, 'Friendly', True),
        ('2010-06-01', 'Brazil', 'Argentina', 1, 0, 'Friendly', True),
    ])
    _, history, _ = compute_elo_ratings(df)
    assert set(['Brazil', 'Germany', 'Argentina']).issubset(history['team'].unique())


def test_df_with_elo_has_correct_columns():
    df = make_results([('2010-01-01', 'Brazil', 'Germany', 2, 1, 'Friendly', True)])
    _, _, df_elo = compute_elo_ratings(df)
    assert 'home_elo_pre' in df_elo.columns
    assert 'away_elo_pre' in df_elo.columns
    assert 'elo_diff' in df_elo.columns
    # first match ever — both teams start at ELO_INITIAL
    assert df_elo['home_elo_pre'].iloc[0] == ELO_INITIAL
    assert df_elo['away_elo_pre'].iloc[0] == ELO_INITIAL
