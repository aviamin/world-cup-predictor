import logging
import numpy as np
import pandas as pd
from scipy.stats import poisson
from utils.features import build_feature_row, FEATURE_COLS

# use this as the "match date" when querying form and h2h for 2026 matches —
# it's after all historical data, so lookups return the full history
WC_2026_DATE = '2026-06-11'

# standard ELO divisor — controls how quickly probabilities saturate near 0/1
ELO_SCALE = 400

logger = logging.getLogger(__name__)


def resolve_knockout_draw(team1: str, team2: str, elo_ratings: dict) -> str:
    """
    Decide a knockout draw via ELO-weighted extra time / penalties.
    Stronger teams have a slight edge even in shootouts.
    """
    elo1 = elo_ratings.get(team1, 1500.0)
    elo2 = elo_ratings.get(team2, 1500.0)
    p_team1 = 1 / (1 + 10 ** ((elo2 - elo1) / ELO_SCALE))
    return team1 if np.random.random() < p_team1 else team2


def _simulate_goals(elo1: float, elo2: float):
    """
    Sample a scoreline using a Poisson model parameterized by ELO difference.
    Used only for group stage tiebreaking — not for determining W/D/L.
    Base rate ~1.3 goals/team/match; ELO spread scales expected goals by ±30%.
    """
    base = 1.3
    factor = (elo1 - elo2) / ELO_SCALE
    g1 = int(poisson.rvs(max(0.2, base * (1 + 0.3 * factor))))
    g2 = int(poisson.rvs(max(0.2, base * (1 - 0.3 * factor))))
    return g1, g2


def _predict(team1: str, team2: str, model, elo_ratings: dict,
             df_history: pd.DataFrame) -> np.ndarray:
    """Returns [p_away_win, p_draw, p_home_win] for team1 vs team2."""
    try:
        feat = build_feature_row(
            team1=team1, team2=team2,
            elo_ratings=elo_ratings,
            df_history=df_history,
            match_date=WC_2026_DATE,
            is_neutral=True,
        )
    except KeyError:
        # fallback for teams not in CONFEDERATION_MAP (e.g. test stubs).
        # also fires silently if a team name is misspelled — check wc2026_groups.json
        # against results.csv if simulation results look unexpectedly uniform.
        logger.warning("Team not found in CONFEDERATION_MAP for '%s' vs '%s'; using stub features",
                       team1, team2)
        elo1 = elo_ratings.get(team1, 1500.0)
        elo2 = elo_ratings.get(team2, 1500.0)
        feat = {
            'elo_diff': elo1 - elo2,
            'team1_elo': elo1,
            'team2_elo': elo2,
            'team1_form': 0.5,
            'team2_form': 0.5,
            'h2h_winrate': 0.5,
            'is_neutral': 1,
            'confederation_matchup': 0,
        }
    X = pd.DataFrame([feat])[FEATURE_COLS]
    return model.predict_proba(X)[0]


def simulate_group(teams: list, model, elo_ratings: dict,
                   df_history: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate a full group stage round-robin (every pair plays once).
    Returns standings sorted by points then goal difference.
    """
    standings = {t: {'points': 0, 'goals_for': 0, 'goals_against': 0} for t in teams}

    for i, t1 in enumerate(teams):
        for t2 in teams[i + 1:]:
            proba = _predict(t1, t2, model, elo_ratings, df_history)
            outcome = np.random.choice(['away_win', 'draw', 'home_win'], p=proba)

            # simulate a scoreline for goal difference tiebreaking
            g1, g2 = _simulate_goals(elo_ratings.get(t1, 1500.0), elo_ratings.get(t2, 1500.0))

            # make sure simulated score is consistent with sampled outcome
            if outcome == 'home_win' and g1 <= g2:
                g1 = g2 + 1
            elif outcome == 'away_win' and g2 <= g1:
                g2 = g1 + 1
            elif outcome == 'draw':
                g2 = g1

            standings[t1]['goals_for'] += g1
            standings[t1]['goals_against'] += g2
            standings[t2]['goals_for'] += g2
            standings[t2]['goals_against'] += g1

            if outcome == 'home_win':
                standings[t1]['points'] += 3
            elif outcome == 'away_win':
                standings[t2]['points'] += 3
            else:
                standings[t1]['points'] += 1
                standings[t2]['points'] += 1

    rows = [{'team': t, **s, 'goal_diff': s['goals_for'] - s['goals_against']}
            for t, s in standings.items()]
    return pd.DataFrame(rows).sort_values(
        ['points', 'goal_diff', 'goals_for'], ascending=False
    ).reset_index(drop=True)


class TournamentSimulator:
    def __init__(self, model, elo_ratings: dict, groups: dict, df_history: pd.DataFrame):
        self.model = model
        self.elo_ratings = elo_ratings
        self.groups = groups
        self.df_history = df_history

    def _simulate_once(self) -> dict:
        """Run one full tournament. Returns dict of team -> best round reached."""
        round_reached = {}

        group_winners, group_runners_up, third_place = [], [], []

        for _, teams in self.groups.items():
            standings = simulate_group(teams, self.model, self.elo_ratings, self.df_history)
            group_winners.append(standings.iloc[0]['team'])
            group_runners_up.append(standings.iloc[1]['team'])
            third_place.append({
                'team': standings.iloc[2]['team'],
                'points': standings.iloc[2]['points'],
                'goal_diff': standings.iloc[2]['goal_diff'],
                'goals_for': standings.iloc[2]['goals_for'],
            })
            for team in teams:
                round_reached[team] = 'group_exit'

        # top 2 from every group + enough best thirds to reach 32 total
        n_thirds = 32 - 2 * len(self.groups)
        best_thirds = (
            pd.DataFrame(third_place)
            .sort_values(['points', 'goal_diff', 'goals_for'], ascending=False)
            .head(n_thirds)['team']
            .tolist()
        )

        advancing = group_winners + group_runners_up + best_thirds
        for team in advancing:
            round_reached[team] = 'r32'

        # knockout rounds — iterate until one team remains.
        # uses a named sequence so each round gets a label regardless of bracket size.
        # with 12 groups producing 32 teams the bracket is always a power of 2, so
        # the bye path below is a safety net and will not fire in the 2026 scenario.
        # in knockouts, a draw outcome goes to ELO-weighted resolve_knockout_draw —
        # effective win prob = p_home_win + p_draw * p_elo_win (not renormalized)
        round_labels = ['r16', 'qf', 'sf', 'final', 'winner']
        round_sequence = iter(round_labels)
        while len(advancing) > 1:
            next_round = next(round_sequence, None)
            assert next_round is not None, (
                f"Bracket has more rounds than expected — {len(advancing)} teams still in play "
                f"after exhausting round labels {round_labels}"
            )
            next_advancing = []
            for i in range(0, len(advancing) - 1, 2):
                t1, t2 = advancing[i], advancing[i + 1]
                proba = _predict(t1, t2, self.model, self.elo_ratings, self.df_history)
                outcome = np.random.choice(['away_win', 'draw', 'home_win'], p=proba)
                if outcome == 'home_win':
                    winner = t1
                elif outcome == 'away_win':
                    winner = t2
                else:
                    winner = resolve_knockout_draw(t1, t2, self.elo_ratings)
                next_advancing.append(winner)
                round_reached[winner] = next_round
            # bye for unpaired team — they advance without playing
            if len(advancing) % 2 == 1:
                bye_team = advancing[-1]
                next_advancing.append(bye_team)
                round_reached[bye_team] = next_round
            advancing = next_advancing

        # the last remaining team is the tournament winner
        if advancing:
            round_reached[advancing[0]] = 'winner'

        return round_reached

    def run(self, n_simulations: int = 10000) -> dict:
        """
        Run n_simulations of the full tournament.

        Returns dict: team -> {round -> % chance of reaching that round or further}.

        Round keys: 'group_exit', 'r32', 'r16', 'qf', 'sf', 'final', 'winner'.
        Note: 'group_exit' is always 100% for every team — it marks the floor
        of the hierarchy (every team plays the group stage). Use 'r32' and above
        for meaningful advancement probabilities.
        """
        all_teams = [t for g in self.groups.values() for t in g]
        counts = {
            team: {'winner': 0, 'final': 0, 'sf': 0, 'qf': 0, 'r16': 0, 'r32': 0, 'group_exit': 0}
            for team in all_teams
        }
        hierarchy = ['group_exit', 'r32', 'r16', 'qf', 'sf', 'final', 'winner']

        for _ in range(n_simulations):
            result = self._simulate_once()
            for team, best_round in result.items():
                if team not in counts:
                    continue
                # credit all rounds at or below (closer to group stage than) the best round reached
                for r in hierarchy[:hierarchy.index(best_round) + 1]:
                    counts[team][r] += 1

        return {
            team: {r: (v / n_simulations) * 100 for r, v in rounds.items()}
            for team, rounds in counts.items()
        }
