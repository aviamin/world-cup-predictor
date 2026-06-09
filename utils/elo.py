import numpy as np
import pandas as pd

ELO_INITIAL = 1500
HOME_ADVANTAGE = 100

# K-factor controls how much each result shifts ratings.
# World Cup results matter more than friendlies.
K_FACTORS = {
    'FIFA World Cup': 40,
    'Friendly': 20,
}
K_DEFAULT = 30  # qualifiers, confederation tournaments, etc.


def _k_factor(tournament: str) -> float:
    # check exact match first to prevent 'FIFA World Cup qualification' from
    # matching the 'FIFA World Cup' key and getting the wrong K-factor
    if tournament in K_FACTORS:
        return K_FACTORS[tournament]
    for key, k in K_FACTORS.items():
        if key in tournament:
            return k
    return K_DEFAULT


def _expected_score(rating_a: float, rating_b: float) -> float:
    # standard ELO expected score: probability that A beats B
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def _margin_multiplier(goal_diff: int) -> float:
    # a 4-0 win should move ratings more than a 1-0 win, with diminishing returns
    return np.log(abs(goal_diff) + 1) + 1


def compute_elo_ratings(df: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """
    Walk through all matches chronologically and compute ELO ratings.

    Args:
        df: DataFrame with columns date, home_team, away_team, home_score,
            away_score, tournament, neutral

    Returns:
        ratings:     dict[team -> current ELO float]
        history_df:  DataFrame with columns date, team, elo (post-match ratings)
        df_with_elo: input df with home_elo_pre, away_elo_pre, elo_diff columns
                     added (ELO values as they stood before each match was played)
    """
    ratings: dict[str, float] = {}
    history_rows = []
    match_rows = []

    if df.empty:
        empty_hist = pd.DataFrame(columns=['date', 'team', 'elo'])
        return {}, empty_hist, df.copy()

    for _, row in df.sort_values('date').iterrows():
        home, away = row['home_team'], row['away_team']

        if pd.isna(row['home_score']) or pd.isna(row['away_score']):
            continue

        ratings.setdefault(home, float(ELO_INITIAL))
        ratings.setdefault(away, float(ELO_INITIAL))

        home_elo = ratings[home]
        away_elo = ratings[away]

        # only apply home advantage when the match is not at a neutral venue
        effective_home = home_elo + (0.0 if row['neutral'] else HOME_ADVANTAGE)

        home_expected = _expected_score(effective_home, away_elo)
        away_expected = 1.0 - home_expected

        goal_diff = int(row['home_score']) - int(row['away_score'])
        if goal_diff > 0:
            home_actual, away_actual = 1.0, 0.0
        elif goal_diff < 0:
            home_actual, away_actual = 0.0, 1.0
        else:
            home_actual, away_actual = 0.5, 0.5

        k = _k_factor(row['tournament'])
        mult = _margin_multiplier(goal_diff)

        # record pre-match ELO before applying the result
        match_rows.append({
            **row.to_dict(),
            'home_elo_pre': home_elo,
            'away_elo_pre': away_elo,
            'elo_diff': home_elo - away_elo,
        })

        ratings[home] = home_elo + k * mult * (home_actual - home_expected)
        ratings[away] = away_elo + k * mult * (away_actual - away_expected)

        history_rows.append({'date': row['date'], 'team': home, 'elo': ratings[home]})
        history_rows.append({'date': row['date'], 'team': away, 'elo': ratings[away]})

    return ratings, pd.DataFrame(history_rows), pd.DataFrame(match_rows)
