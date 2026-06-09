# tests/test_simulator.py
import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock
from utils.simulator import TournamentSimulator, simulate_group, resolve_knockout_draw


def _empty_history():
    return pd.DataFrame(columns=['date', 'home_team', 'away_team',
                                  'home_score', 'away_score', 'tournament', 'neutral'])


def _mock_model(proba):
    m = MagicMock()
    m.predict_proba.return_value = np.array([proba])
    return m


def _two_group_sim(proba=(0.33, 0.34, 0.33)):
    groups = {
        'A': ['Brazil', 'Germany', 'France', 'Spain'],
        'B': ['Argentina', 'England', 'Netherlands', 'Portugal'],
    }
    elo = {t: 1500.0 for t in [t for g in groups.values() for t in g]}
    return TournamentSimulator(_mock_model(list(proba)), elo, groups, _empty_history())


def test_resolve_knockout_draw_favors_stronger_team():
    np.random.seed(42)
    wins = sum(
        resolve_knockout_draw('Brazil', 'Germany', {'Brazil': 1900, 'Germany': 1500}) == 'Brazil'
        for _ in range(1000)
    )
    assert wins > 700


def test_simulate_group_returns_four_ranked_teams():
    elo = {t: 1500.0 for t in ['A', 'B', 'C', 'D']}
    standings = simulate_group(['A', 'B', 'C', 'D'], _mock_model([0.1, 0.2, 0.7]),
                                elo, _empty_history())
    assert len(standings) == 4
    assert set(standings['team'].tolist()) == {'A', 'B', 'C', 'D'}
    assert 'points' in standings.columns
    # first place should have at least as many points as last place
    assert standings.iloc[0]['points'] >= standings.iloc[-1]['points']
    # total points across the group must be consistent with 6 matches played
    total_pts = standings['points'].sum()
    # each match produces either 3 pts (win/loss) or 2 pts (draw), so range is [12, 18]
    assert 12 <= total_pts <= 18


def test_run_returns_all_teams():
    sim = _two_group_sim()
    results = sim.run(n_simulations=50)
    for team in [t for g in sim.groups.values() for t in g]:
        assert team in results
        assert 'winner' in results[team]
        assert 'r16' in results[team]


def test_win_percentages_sum_to_100():
    sim = _two_group_sim()
    results = sim.run(n_simulations=200)
    total = sum(r['winner'] for r in results.values())
    # exactly one team wins each simulation, so the sum must be exactly 100
    assert abs(total - 100.0) < 1e-6
