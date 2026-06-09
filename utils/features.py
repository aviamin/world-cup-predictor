import numpy as np
import pandas as pd

# maps team name to their FIFA confederation
CONFEDERATION_MAP = {
    # UEFA
    'Germany': 'UEFA', 'France': 'UEFA', 'Spain': 'UEFA', 'England': 'UEFA',
    'Portugal': 'UEFA', 'Netherlands': 'UEFA', 'Belgium': 'UEFA', 'Italy': 'UEFA',
    'Croatia': 'UEFA', 'Switzerland': 'UEFA', 'Denmark': 'UEFA', 'Austria': 'UEFA',
    'Poland': 'UEFA', 'Ukraine': 'UEFA', 'Sweden': 'UEFA', 'Norway': 'UEFA',
    'Scotland': 'UEFA', 'Turkey': 'UEFA', 'Czech Republic': 'UEFA', 'Slovakia': 'UEFA',
    'Hungary': 'UEFA', 'Slovenia': 'UEFA', 'Serbia': 'UEFA', 'Albania': 'UEFA',
    'Romania': 'UEFA', 'Georgia': 'UEFA', 'Bosnia and Herzegovina': 'UEFA',
    'Curaçao': 'CONCACAF',
    # CONMEBOL
    'Brazil': 'CONMEBOL', 'Argentina': 'CONMEBOL', 'Colombia': 'CONMEBOL',
    'Uruguay': 'CONMEBOL', 'Chile': 'CONMEBOL', 'Ecuador': 'CONMEBOL',
    'Peru': 'CONMEBOL', 'Bolivia': 'CONMEBOL', 'Paraguay': 'CONMEBOL',
    'Venezuela': 'CONMEBOL',
    # CONCACAF
    'United States': 'CONCACAF', 'Mexico': 'CONCACAF', 'Canada': 'CONCACAF',
    'Costa Rica': 'CONCACAF', 'Jamaica': 'CONCACAF', 'Honduras': 'CONCACAF',
    'Panama': 'CONCACAF', 'El Salvador': 'CONCACAF', 'Haiti': 'CONCACAF',
    'Trinidad and Tobago': 'CONCACAF',
    # CAF
    'Morocco': 'CAF', 'Senegal': 'CAF', 'Nigeria': 'CAF', 'Ghana': 'CAF',
    'Cameroon': 'CAF', 'Ivory Coast': 'CAF', 'Tunisia': 'CAF', 'Algeria': 'CAF',
    'Egypt': 'CAF', 'South Africa': 'CAF', 'Mali': 'CAF', 'DR Congo': 'CAF',
    'Cape Verde': 'CAF',
    # AFC
    'Japan': 'AFC', 'South Korea': 'AFC', 'Australia': 'AFC', 'Iran': 'AFC',
    'Saudi Arabia': 'AFC', 'Qatar': 'AFC', 'Iraq': 'AFC', 'Jordan': 'AFC',
    'Uzbekistan': 'AFC', 'China PR': 'AFC', 'Indonesia': 'AFC',
    # OFC
    'New Zealand': 'OFC',
}

# encode each unique confederation pair as an integer (order-independent)
_CONF_PAIRS = sorted({
    tuple(sorted([c1, c2]))
    for c1 in set(CONFEDERATION_MAP.values())
    for c2 in set(CONFEDERATION_MAP.values())
})
CONFEDERATION_PAIR_ENCODING = {pair: i for i, pair in enumerate(_CONF_PAIRS)}

FEATURE_COLS = [
    'elo_diff', 'team1_elo', 'team2_elo',
    'team1_form', 'team2_form',
    'h2h_winrate', 'is_neutral', 'confederation_matchup',
]


def compute_form(df: pd.DataFrame, team: str, match_date: str, window: int = 10) -> float:
    """
    Points-per-game for a team in their last `window` matches before match_date,
    normalized to [0, 1]. Returns 0.5 when no history exists (neutral prior).
    """
    mask = (
        ((df['home_team'] == team) | (df['away_team'] == team)) &
        (df['date'] < match_date)
    )
    recent = df[mask].sort_values('date').tail(window)

    if len(recent) == 0:
        return 0.5

    points = []
    for _, m in recent.iterrows():
        home_win = m['home_score'] > m['away_score']
        away_win = m['away_score'] > m['home_score']
        is_home = m['home_team'] == team
        if is_home:
            points.append(1.0 if home_win else (1 / 3 if not away_win else 0.0))
        else:
            points.append(1.0 if away_win else (1 / 3 if not home_win else 0.0))

    return float(np.mean(points))


def compute_h2h(df: pd.DataFrame, team1: str, team2: str, match_date: str) -> float:
    """
    team1's win rate in all historical matches against team2 before match_date.
    Returns 0.5 when no head-to-head history exists.
    """
    mask = (
        (
            ((df['home_team'] == team1) & (df['away_team'] == team2)) |
            ((df['home_team'] == team2) & (df['away_team'] == team1))
        ) &
        (df['date'] < match_date)
    )
    h2h = df[mask]

    if len(h2h) == 0:
        return 0.5

    wins = 0
    for _, m in h2h.iterrows():
        if m['home_team'] == team1 and m['home_score'] > m['away_score']:
            wins += 1
        elif m['away_team'] == team1 and m['away_score'] > m['home_score']:
            wins += 1

    return wins / len(h2h)


def _encode_confederation_matchup(team1: str, team2: str) -> int:
    c1 = CONFEDERATION_MAP.get(team1)
    c2 = CONFEDERATION_MAP.get(team2)
    if c1 is None or c2 is None:
        missing = [t for t, c in [(team1, c1), (team2, c2)] if c is None]
        raise KeyError(f"Team(s) not in CONFEDERATION_MAP: {missing}")
    pair = tuple(sorted([c1, c2]))
    return CONFEDERATION_PAIR_ENCODING[pair]


def build_feature_row(
    team1: str,
    team2: str,
    elo_ratings: dict,
    df_history: pd.DataFrame,
    match_date: str,
    is_neutral: bool = True,
) -> dict:
    """
    Build a feature dict for a single matchup. Used in both training and simulation.
    elo_ratings should contain pre-match ELO values for team1 and team2.
    """
    team1_elo = elo_ratings.get(team1, 1500.0)
    team2_elo = elo_ratings.get(team2, 1500.0)

    return {
        'elo_diff': team1_elo - team2_elo,
        'team1_elo': team1_elo,
        'team2_elo': team2_elo,
        'team1_form': compute_form(df_history, team1, match_date),
        'team2_form': compute_form(df_history, team2, match_date),
        'h2h_winrate': compute_h2h(df_history, team1, team2, match_date),
        'is_neutral': int(is_neutral),
        'confederation_matchup': _encode_confederation_matchup(team1, team2),
    }
