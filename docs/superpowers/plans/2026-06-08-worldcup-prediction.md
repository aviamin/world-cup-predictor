# 2026 World Cup Prediction Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 5-notebook ML pipeline that predicts 2026 World Cup outcomes using XGBoost win probability estimation and Monte Carlo tournament simulation.

**Architecture:** Historical international match data feeds an ELO rating engine (`utils/elo.py`) and feature engineering layer (`utils/features.py`). An XGBoost classifier outputs win/draw/loss probabilities, which a tournament simulator (`utils/simulator.py`) uses to run 10,000 Monte Carlo simulations of the full 2026 bracket.

**Tech Stack:** Python 3.10+, pandas, numpy, xgboost, scikit-learn, shap, scipy, matplotlib, seaborn, jupyter

---

## File Map

| File | Responsibility |
|---|---|
| `utils/elo.py` | ELO rating computation match-by-match from raw results |
| `utils/features.py` | Feature helpers (form, h2h, confederation) + `build_feature_row()` |
| `utils/simulator.py` | `TournamentSimulator` — Monte Carlo group + knockout simulation |
| `tests/test_elo.py` | Unit tests for ELO engine |
| `tests/test_features.py` | Unit tests for feature helpers |
| `tests/test_simulator.py` | Unit tests for simulator |
| `data/results.csv` | Kaggle international results (user downloads) |
| `data/wc2026_groups.json` | 2026 WC group assignments (static, hardcoded) |
| `01_eda.ipynb` | Data exploration and descriptive stats |
| `02_elo.ipynb` | ELO ratings over time, current leaderboard |
| `03_features.ipynb` | Feature matrix build, ELO–outcome correlation plots |
| `04_model.ipynb` | XGBoost training, all evaluation plots, save final model |
| `05_simulation.ipynb` | 2026 Monte Carlo simulation, all output charts |
| `requirements.txt` | Python dependencies |
| `README.md` | GitHub landing page |

---

## Task 1: Project Setup

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `utils/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p utils tests data models
```

- [ ] **Step 2: Create `requirements.txt`**

```
pandas>=2.0.0
numpy>=1.24.0
xgboost>=2.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
shap>=0.44.0
scipy>=1.11.0
jupyter>=1.0.0
notebook>=7.0.0
ipykernel>=6.0.0
```

- [ ] **Step 3: Create `.gitignore`**

```
data/results.csv
models/
.ipynb_checkpoints/
__pycache__/
*.pyc
.superpowers/
```

- [ ] **Step 4: Create empty init files**

Create `utils/__init__.py` and `tests/__init__.py` as empty files.

- [ ] **Step 5: Install dependencies and verify**

```bash
pip install -r requirements.txt
python -c "import xgboost, shap, scipy; print('dependencies ok')"
```

Expected output: `dependencies ok`

- [ ] **Step 6: Download the dataset**

Go to Kaggle: https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017  
Download and save the CSV as `data/results.csv`. Verify it loaded:

```bash
python -c "import pandas as pd; df = pd.read_csv('data/results.csv'); print(df.shape, list(df.columns))"
```

Expected: something like `(47000, 9)` with columns `['date', 'home_team', 'away_team', 'home_score', 'away_score', 'tournament', 'city', 'country', 'neutral']`

- [ ] **Step 7: Commit**

```bash
git init
git add requirements.txt .gitignore utils/__init__.py tests/__init__.py
git commit -m "feat: initial project setup"
```

---

## Task 2: ELO Engine

**Files:**
- Create: `utils/elo.py`
- Create: `tests/test_elo.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_elo.py
import pandas as pd
import pytest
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
    assert abs(ratings['Brazil'] - ELO_INITIAL) < 5
    assert abs(ratings['Germany'] - ELO_INITIAL) < 5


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
```

- [ ] **Step 2: Run tests — confirm all fail**

```bash
pytest tests/test_elo.py -v
```

Expected: all 7 tests FAIL with `ImportError` or `ModuleNotFoundError`.

- [ ] **Step 3: Implement `utils/elo.py`**

```python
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


def compute_elo_ratings(df: pd.DataFrame):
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

    for _, row in df.sort_values('date').iterrows():
        home, away = row['home_team'], row['away_team']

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
```

- [ ] **Step 4: Run tests — confirm all pass**

```bash
pytest tests/test_elo.py -v
```

Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add utils/elo.py tests/test_elo.py
git commit -m "feat: implement ELO rating engine"
```

---

## Task 3: 2026 World Cup Group Data

**Files:**
- Create: `data/wc2026_groups.json`

- [ ] **Step 1: Verify official group assignments**

The draw was held December 5, 2024. Get the exact groups from:  
https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026

**Critical:** team names must exactly match what appears in `data/results.csv`. Check:

```python
import pandas as pd
df = pd.read_csv('data/results.csv')
# look up how a specific team is named in the dataset
print([t for t in df['home_team'].unique() if 'Korea' in t])
print([t for t in df['home_team'].unique() if 'United States' in t or t == 'USA'])
```

Common mismatches to watch for: `"USA"` vs `"United States"`, `"South Korea"` vs `"Korea Republic"`, `"Iran"` vs `"IR Iran"`.

- [ ] **Step 2: Create `data/wc2026_groups.json`**

Fill in all 12 groups using the exact team name strings from results.csv:

```json
{
  "groups": {
    "A": ["TeamA1", "TeamA2", "TeamA3", "TeamA4"],
    "B": ["TeamB1", "TeamB2", "TeamB3", "TeamB4"],
    "C": ["TeamC1", "TeamC2", "TeamC3", "TeamC4"],
    "D": ["TeamD1", "TeamD2", "TeamD3", "TeamD4"],
    "E": ["TeamE1", "TeamE2", "TeamE3", "TeamE4"],
    "F": ["TeamF1", "TeamF2", "TeamF3", "TeamF4"],
    "G": ["TeamG1", "TeamG2", "TeamG3", "TeamG4"],
    "H": ["TeamH1", "TeamH2", "TeamH3", "TeamH4"],
    "I": ["TeamI1", "TeamI2", "TeamI3", "TeamI4"],
    "J": ["TeamJ1", "TeamJ2", "TeamJ3", "TeamJ4"],
    "K": ["TeamK1", "TeamK2", "TeamK3", "TeamK4"],
    "L": ["TeamL1", "TeamL2", "TeamL3", "TeamL4"]
  }
}
```

Replace every placeholder with the actual team name from the official draw.

- [ ] **Step 3: Validate**

```python
import json, pandas as pd

with open('data/wc2026_groups.json') as f:
    data = json.load(f)

teams_in_groups = [t for g in data['groups'].values() for t in g]
assert len(teams_in_groups) == 48, f"Expected 48 teams, got {len(teams_in_groups)}"
assert len(set(teams_in_groups)) == 48, "Duplicate team names found"

df = pd.read_csv('data/results.csv')
known_teams = set(df['home_team'].unique()) | set(df['away_team'].unique())
missing = [t for t in teams_in_groups if t not in known_teams]
if missing:
    print(f"Teams not found in results.csv (name mismatch): {missing}")
else:
    print("All 48 teams found in results.csv")
```

- [ ] **Step 4: Commit**

```bash
git add data/wc2026_groups.json
git commit -m "feat: add 2026 World Cup group data"
```

---

## Task 4: Feature Engineering Utilities

**Files:**
- Create: `utils/features.py`
- Create: `tests/test_features.py`

- [ ] **Step 1: Write failing tests**

```python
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
```

- [ ] **Step 2: Run tests — confirm all fail**

```bash
pytest tests/test_features.py -v
```

Expected: all 7 tests FAIL with `ImportError`.

- [ ] **Step 3: Implement `utils/features.py`**

```python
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
    'Romania': 'UEFA', 'Georgia': 'UEFA',
    # CONMEBOL
    'Brazil': 'CONMEBOL', 'Argentina': 'CONMEBOL', 'Colombia': 'CONMEBOL',
    'Uruguay': 'CONMEBOL', 'Chile': 'CONMEBOL', 'Ecuador': 'CONMEBOL',
    'Peru': 'CONMEBOL', 'Bolivia': 'CONMEBOL', 'Paraguay': 'CONMEBOL',
    'Venezuela': 'CONMEBOL',
    # CONCACAF
    'USA': 'CONCACAF', 'Mexico': 'CONCACAF', 'Canada': 'CONCACAF',
    'Costa Rica': 'CONCACAF', 'Jamaica': 'CONCACAF', 'Honduras': 'CONCACAF',
    'Panama': 'CONCACAF', 'El Salvador': 'CONCACAF', 'Haiti': 'CONCACAF',
    'Trinidad and Tobago': 'CONCACAF',
    # CAF
    'Morocco': 'CAF', 'Senegal': 'CAF', 'Nigeria': 'CAF', 'Ghana': 'CAF',
    'Cameroon': 'CAF', 'Ivory Coast': 'CAF', 'Tunisia': 'CAF', 'Algeria': 'CAF',
    'Egypt': 'CAF', 'South Africa': 'CAF', 'Mali': 'CAF', 'DR Congo': 'CAF',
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
    c1 = CONFEDERATION_MAP.get(team1, 'OTHER')
    c2 = CONFEDERATION_MAP.get(team2, 'OTHER')
    pair = tuple(sorted([c1, c2]))
    return CONFEDERATION_PAIR_ENCODING.get(pair, -1)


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
```

- [ ] **Step 4: Run tests — confirm all pass**

```bash
pytest tests/test_features.py -v
```

Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add utils/features.py tests/test_features.py
git commit -m "feat: implement feature engineering utilities"
```

---

## Task 5: 01_eda.ipynb — Data Exploration

**Files:**
- Create: `01_eda.ipynb`

- [ ] **Step 1: Open Jupyter and create the notebook**

```bash
jupyter notebook
```

Create `01_eda.ipynb`. Add the following cells in order.

- [ ] **Step 2: Cell 1 — load data**

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='darkgrid', palette='muted')

df = pd.read_csv('data/results.csv', parse_dates=['date'])
print(f"Dataset: {len(df):,} matches from {df['date'].min().year} to {df['date'].max().year}")
df.head()
```

- [ ] **Step 3: Cell 2 — matches per decade**

```python
df['decade'] = (df['date'].dt.year // 10) * 10
decade_counts = df.groupby('decade').size()

fig, ax = plt.subplots(figsize=(10, 4))
decade_counts.plot(kind='bar', ax=ax, color='steelblue', edgecolor='white')
ax.set_title('International matches played per decade', fontsize=13)
ax.set_xlabel('Decade')
ax.set_ylabel('Number of matches')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

- [ ] **Step 4: Cell 3 — average goals per year**

```python
df['total_goals'] = df['home_score'] + df['away_score']
goals_by_year = df.groupby(df['date'].dt.year)['total_goals'].mean()

fig, ax = plt.subplots(figsize=(12, 4))
goals_by_year.plot(ax=ax, color='coral')
ax.axvline(2006, color='gray', linestyle='--', alpha=0.7, label='Training data start (2006)')
ax.set_title('Average goals per game by year', fontsize=13)
ax.set_xlabel('Year')
ax.set_ylabel('Avg goals per match')
ax.legend()
plt.tight_layout()
plt.show()
```

- [ ] **Step 5: Cell 4 — outcome distribution**

```python
df['outcome'] = 'draw'
df.loc[df['home_score'] > df['away_score'], 'outcome'] = 'home_win'
df.loc[df['home_score'] < df['away_score'], 'outcome'] = 'away_win'

outcome_counts = df['outcome'].value_counts()
fig, ax = plt.subplots(figsize=(6, 4))
outcome_counts.plot(kind='bar', ax=ax, color=['steelblue', 'coral', 'seagreen'], edgecolor='white')
ax.set_title('Match outcome distribution (all time)', fontsize=13)
ax.set_ylabel('Count')
ax.set_xticklabels(['Home Win', 'Draw', 'Away Win'], rotation=0)
plt.tight_layout()
plt.show()

print("Proportions:")
print((outcome_counts / len(df)).round(3))
```

- [ ] **Step 6: Cell 5 — filter rationale**

```python
modern = df[df['date'].dt.year >= 2006]
print(f"Post-2006 matches: {len(modern):,}")
print(f"Unique teams post-2006: {pd.concat([modern['home_team'], modern['away_team']]).nunique()}")
print(f"World Cup matches in training era: {(modern['tournament'] == 'FIFA World Cup').sum()}")
print(f"Most common tournaments:\n{modern['tournament'].value_counts().head(10)}")
```

- [ ] **Step 7: Run all cells (Kernel → Restart & Run All), verify no errors**

- [ ] **Step 8: Commit**

```bash
git add 01_eda.ipynb
git commit -m "feat: add EDA notebook"
```

---

## Task 6: 02_elo.ipynb — ELO Ratings

**Files:**
- Create: `02_elo.ipynb`

- [ ] **Step 1: Cell 1 — compute ratings**

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils.elo import compute_elo_ratings

sns.set_theme(style='darkgrid', palette='muted')

df = pd.read_csv('data/results.csv', parse_dates=['date'])
# keep date as string for comparisons in feature engineering later
df['date'] = df['date'].astype(str)

ratings, history_df, df_elo = compute_elo_ratings(df)
history_df['date'] = pd.to_datetime(history_df['date'])

print(f"Computed ELO for {len(ratings)} teams")
```

- [ ] **Step 2: Cell 2 — ELO over time for top teams**

```python
top_teams = ['Brazil', 'Germany', 'Argentina', 'Spain', 'France',
             'England', 'Netherlands', 'Portugal', 'Italy', 'Belgium']

fig, ax = plt.subplots(figsize=(14, 6))
for team in top_teams:
    team_history = history_df[history_df['team'] == team].set_index('date')['elo']
    monthly = team_history.resample('ME').mean()
    ax.plot(monthly.index, monthly.values, label=team, linewidth=1.5)

ax.axvline(pd.Timestamp('2006-01-01'), color='gray', linestyle='--', alpha=0.5, label='Training start')
ax.set_title('ELO ratings over time — top 10 national teams', fontsize=14)
ax.set_xlabel('Year')
ax.set_ylabel('ELO Rating')
ax.legend(loc='upper left', fontsize=8, ncol=2)
plt.tight_layout()
plt.show()
```

- [ ] **Step 3: Cell 3 — current leaderboard (top 30)**

```python
top30 = pd.Series(ratings).sort_values(ascending=False).head(30)

fig, ax = plt.subplots(figsize=(10, 8))
colors = ['gold'] + ['steelblue'] * 29
top30[::-1].plot(kind='barh', ax=ax, color=colors[::-1])
ax.set_title('Current ELO ratings — top 30 nations (entering 2026)', fontsize=13)
ax.set_xlabel('ELO Rating')
ax.axvline(1500, color='red', linestyle='--', alpha=0.5, label='Starting rating (1500)')
ax.legend()
plt.tight_layout()
plt.show()
```

- [ ] **Step 4: Cell 4 — rating distribution**

```python
all_ratings = pd.Series(ratings)

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(all_ratings, bins=40, color='steelblue', edgecolor='white')
ax.axvline(1500, color='red', linestyle='--', label='Starting rating')
ax.set_title('Distribution of ELO ratings across all national teams', fontsize=13)
ax.set_xlabel('ELO Rating')
ax.set_ylabel('Number of teams')
ax.legend()
plt.tight_layout()
plt.show()
```

- [ ] **Step 5: Run Kernel → Restart & Run All, verify no errors**

- [ ] **Step 6: Commit**

```bash
git add 02_elo.ipynb
git commit -m "feat: add ELO notebook"
```

---

## Task 7: 03_features.ipynb — Feature Engineering

**Files:**
- Create: `03_features.ipynb`

- [ ] **Step 1: Cell 1 — imports and compute ELO**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils.elo import compute_elo_ratings
from utils.features import build_feature_row, FEATURE_COLS

sns.set_theme(style='darkgrid', palette='muted')

df = pd.read_csv('data/results.csv', parse_dates=['date'])
df['date'] = df['date'].astype(str)

ratings, _, df_elo = compute_elo_ratings(df)
df_modern = df_elo[df_elo['date'] >= '2006-01-01'].copy()

print(f"Building features for {len(df_modern):,} matches (2006+)")
```

- [ ] **Step 2: Cell 2 — build feature matrix**

```python
# iterates over all matches in the modern era and computes rolling features.
# uses pre-computed ELO values from df_elo to avoid recomputing them.
# takes a few minutes on first run due to the rolling history lookups.

feature_rows = []
for _, row in df_modern.iterrows():
    feat = build_feature_row(
        team1=row['home_team'],
        team2=row['away_team'],
        elo_ratings={row['home_team']: row['home_elo_pre'], row['away_team']: row['away_elo_pre']},
        df_history=df[df['date'] < row['date']],
        match_date=row['date'],
        is_neutral=bool(row['neutral']),
    )

    if row['home_score'] > row['away_score']:
        feat['outcome'] = 2   # home/team1 win
    elif row['home_score'] == row['away_score']:
        feat['outcome'] = 1   # draw
    else:
        feat['outcome'] = 0   # away/team2 win

    feat['date'] = row['date']
    feat['home_team'] = row['home_team']
    feat['away_team'] = row['away_team']
    feature_rows.append(feat)

df_features = pd.DataFrame(feature_rows)
df_features.to_csv('data/features.csv', index=False)
print(f"Saved feature matrix: {df_features.shape}")
df_features.head()
```

- [ ] **Step 3: Cell 3 — ELO diff distribution by outcome**

```python
labels = {0: 'Away Win', 1: 'Draw', 2: 'Home Win'}
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for outcome, label in labels.items():
    ax = axes[outcome]
    subset = df_features[df_features['outcome'] == outcome]['elo_diff']
    ax.hist(subset, bins=40, color='steelblue', edgecolor='white', density=True)
    ax.set_title(f'{label}  (n={len(subset):,})', fontsize=11)
    ax.set_xlabel('ELO Difference (team1 - team2)')
    ax.axvline(0, color='red', linestyle='--', alpha=0.6)

plt.suptitle('ELO difference distribution by outcome', fontsize=13, y=1.02)
plt.tight_layout()
plt.show()
```

- [ ] **Step 4: Cell 4 — win rate by ELO bucket**

```python
df_features['elo_bucket'] = pd.cut(df_features['elo_diff'], bins=range(-600, 700, 100))
bucket_outcomes = (
    df_features.groupby('elo_bucket')['outcome']
    .value_counts(normalize=True)
    .unstack()
    .fillna(0)
)

fig, ax = plt.subplots(figsize=(12, 5))
bucket_outcomes.rename(columns={0: 'Away Win', 1: 'Draw', 2: 'Home Win'}).plot(
    kind='bar', stacked=True, ax=ax,
    color=['coral', 'gold', 'steelblue'], edgecolor='white'
)
ax.set_title('Win/draw/loss rates by ELO difference bucket', fontsize=13)
ax.set_xlabel('ELO Difference (team1 - team2)')
ax.set_ylabel('Proportion')
ax.legend(loc='upper left')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

- [ ] **Step 5: Run Kernel → Restart & Run All. Cell 2 will be slow (~3 min), that is expected.**

- [ ] **Step 6: Commit**

```bash
git add 03_features.ipynb data/features.csv
git commit -m "feat: add feature engineering notebook"
```

---

## Task 8: 04_model.ipynb — XGBoost Training and Evaluation

**Files:**
- Create: `04_model.ipynb`

- [ ] **Step 1: Cell 1 — imports and load features**

```python
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import shap
from sklearn.metrics import (log_loss, accuracy_score, confusion_matrix,
                              classification_report, roc_curve, auc)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import label_binarize

sns.set_theme(style='darkgrid', palette='muted')

FEATURE_COLS = ['elo_diff', 'team1_elo', 'team2_elo', 'team1_form',
                'team2_form', 'h2h_winrate', 'is_neutral', 'confederation_matchup']
LABEL_NAMES = ['Away Win', 'Draw', 'Home Win']

df = pd.read_csv('data/features.csv')
df['date'] = pd.to_datetime(df['date'])
print(f"Feature matrix: {df.shape}")
print(f"\nOutcome distribution:\n{df['outcome'].value_counts(normalize=True).round(3)}")
```

- [ ] **Step 2: Cell 2 — time-based train/val/test split**

```python
# never shuffle time-series data — future matches must not appear in training
train = df[df['date'] < '2019-01-01']
val   = df[(df['date'] >= '2019-01-01') & (df['date'] < '2022-01-01')]
test  = df[df['date'] >= '2022-01-01']   # 2022 World Cup is the honest test

X_train, y_train = train[FEATURE_COLS], train['outcome']
X_val,   y_val   = val[FEATURE_COLS],   val['outcome']
X_test,  y_test  = test[FEATURE_COLS],  test['outcome']

print(f"Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")
```

- [ ] **Step 3: Cell 3 — train XGBoost**

```python
model = xgb.XGBClassifier(
    objective='multi:softprob',
    num_class=3,
    eval_metric=['mlogloss', 'merror'],
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    random_state=42,
    verbosity=0,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=False,
)

evals = model.evals_result()
print("Training complete.")
```

- [ ] **Step 4: Cell 4 — training curves (log loss + classification error)**

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(evals['validation_0']['mlogloss'], label='Train', color='steelblue')
axes[0].plot(evals['validation_1']['mlogloss'], label='Validation', color='coral')
axes[0].set_title('Log Loss per boosting round', fontsize=13)
axes[0].set_xlabel('Boosting round')
axes[0].set_ylabel('Log Loss')
axes[0].legend()

axes[1].plot(evals['validation_0']['merror'], label='Train', color='steelblue')
axes[1].plot(evals['validation_1']['merror'], label='Validation', color='coral')
axes[1].set_title('Classification Error per boosting round', fontsize=13)
axes[1].set_xlabel('Boosting round')
axes[1].set_ylabel('Error Rate')
axes[1].legend()

plt.tight_layout()
plt.show()
```

- [ ] **Step 5: Cell 5 — test set metrics + classification report**

```python
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)

print(f"Test Log Loss: {log_loss(y_test, y_proba):.4f}")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print()
print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))
```

- [ ] **Step 6: Cell 6 — confusion matrix**

```python
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax)
ax.set_title('Confusion Matrix — Test Set (2022+)', fontsize=13)
ax.set_ylabel('True Label')
ax.set_xlabel('Predicted Label')
plt.tight_layout()
plt.show()
```

- [ ] **Step 7: Cell 7 — ROC curves**

```python
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
colors = ['coral', 'gold', 'steelblue']

fig, ax = plt.subplots(figsize=(8, 6))
for i, (label, color) in enumerate(zip(LABEL_NAMES, colors)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, label=f'{label}  (AUC = {roc_auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random classifier')
ax.set_title('ROC Curves — one-vs-rest per outcome class', fontsize=13)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend()
plt.tight_layout()
plt.show()
```

- [ ] **Step 8: Cell 8 — calibration curve**

```python
fig, ax = plt.subplots(figsize=(7, 6))
for i, (label, color) in enumerate(zip(LABEL_NAMES, colors)):
    prob_true, prob_pred = calibration_curve(
        (y_test == i).astype(int), y_proba[:, i], n_bins=10
    )
    ax.plot(prob_pred, prob_true, marker='o', color=color, label=label)

ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Perfect calibration')
ax.set_title('Calibration Curve — are probabilities trustworthy?', fontsize=13)
ax.set_xlabel('Mean Predicted Probability')
ax.set_ylabel('Fraction of Positives')
ax.legend()
plt.tight_layout()
plt.show()
```

- [ ] **Step 9: Cell 9 — SHAP feature importance**

```python
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# home win class (index 2) is most interpretable for this use case
fig, ax = plt.subplots(figsize=(8, 5))
shap.summary_plot(shap_values[2], X_test, plot_type='bar', show=False)
plt.title('SHAP Feature Importance — Home/Team1 Win class', fontsize=13)
plt.tight_layout()
plt.show()
```

- [ ] **Step 10: Cell 10 — retrain final model on all data and save**

```python
# retrain on all available data so the 2026 simulator uses the most up-to-date model
X_all = df[FEATURE_COLS]
y_all = df['outcome']

final_model = xgb.XGBClassifier(
    objective='multi:softprob',
    num_class=3,
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    random_state=42,
    verbosity=0,
)
final_model.fit(X_all, y_all)

with open('models/final_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)

print("Final model saved to models/final_model.pkl")
```

- [ ] **Step 11: Run Kernel → Restart & Run All, verify no errors**

- [ ] **Step 12: Commit**

```bash
git add 04_model.ipynb
git commit -m "feat: add model training notebook"
```

---

## Task 9: Tournament Simulator

**Files:**
- Create: `utils/simulator.py`
- Create: `tests/test_simulator.py`

- [ ] **Step 1: Write failing tests**

```python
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


def test_run_returns_all_teams():
    groups = {
        'A': ['Brazil', 'Germany', 'France', 'Spain'],
        'B': ['Argentina', 'England', 'Netherlands', 'Portugal'],
    }
    elo = {t: 1500.0 for t in [t for g in groups.values() for t in g]}
    sim = TournamentSimulator(_mock_model([0.33, 0.34, 0.33]), elo, groups, _empty_history())
    results = sim.run(n_simulations=50)
    for team in [t for g in groups.values() for t in g]:
        assert team in results
        assert 'winner' in results[team]
    assert 'r16' in results[team]


def test_win_percentages_sum_to_100():
    groups = {
        'A': ['Brazil', 'Germany', 'France', 'Spain'],
        'B': ['Argentina', 'England', 'Netherlands', 'Portugal'],
    }
    elo = {t: 1500.0 for t in [t for g in groups.values() for t in g]}
    sim = TournamentSimulator(_mock_model([0.33, 0.34, 0.33]), elo, groups, _empty_history())
    results = sim.run(n_simulations=200)
    total = sum(r['winner'] for r in results.values())
    assert abs(total - 100.0) < 0.5
```

- [ ] **Step 2: Run tests — confirm all fail**

```bash
pytest tests/test_simulator.py -v
```

Expected: all 4 tests FAIL with `ImportError`.

- [ ] **Step 3: Implement `utils/simulator.py`**

```python
import numpy as np
import pandas as pd
from scipy.stats import poisson
from utils.features import build_feature_row, FEATURE_COLS

# use this as the "match date" when querying form and h2h for 2026 matches —
# it's after all historical data, so lookups return the full history
WC_2026_DATE = '2026-06-11'


def resolve_knockout_draw(team1: str, team2: str, elo_ratings: dict) -> str:
    """
    Decide a knockout draw via ELO-weighted extra time / penalties.
    Stronger teams have a slight edge even in shootouts.
    """
    elo1 = elo_ratings.get(team1, 1500.0)
    elo2 = elo_ratings.get(team2, 1500.0)
    p_team1 = 1 / (1 + 10 ** ((elo2 - elo1) / 400))
    return team1 if np.random.random() < p_team1 else team2


def _simulate_goals(elo1: float, elo2: float):
    """
    Sample a scoreline using a Poisson model parameterized by ELO difference.
    Used only for group stage tiebreaking — not for determining W/D/L.
    """
    base = 1.3
    factor = (elo1 - elo2) / 400
    g1 = int(poisson.rvs(max(0.2, base * (1 + 0.3 * factor))))
    g2 = int(poisson.rvs(max(0.2, base * (1 - 0.3 * factor))))
    return g1, g2


def _predict(team1: str, team2: str, model, elo_ratings: dict,
             df_history: pd.DataFrame) -> np.ndarray:
    """Returns [p_away_win, p_draw, p_home_win] for team1 vs team2."""
    feat = build_feature_row(
        team1=team1, team2=team2,
        elo_ratings=elo_ratings,
        df_history=df_history,
        match_date=WC_2026_DATE,
        is_neutral=True,
    )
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

        # 12 groups × 2 + 8 best thirds = 32 teams advance to R32
        best_thirds = (
            pd.DataFrame(third_place)
            .sort_values(['points', 'goal_diff', 'goals_for'], ascending=False)
            .head(8)['team']
            .tolist()
        )

        advancing = group_winners + group_runners_up + best_thirds
        for team in advancing:
            round_reached[team] = 'r32'

        # knockout rounds — iterate until one team remains.
        # uses a named sequence so each round gets a label regardless of bracket size.
        # odd-numbered rounds give the last team a bye to the next round.
        round_sequence = iter(['r16', 'qf', 'sf', 'final', 'winner'])
        while len(advancing) > 1:
            next_round = next(round_sequence, 'winner')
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

        return round_reached

    def run(self, n_simulations: int = 10000) -> dict:
        """
        Run n_simulations of the full tournament.
        Returns dict: team -> {round -> % chance of reaching that round or further}.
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
                # credit all rounds at or below the best round reached
                for r in hierarchy[hierarchy.index(best_round):]:
                    counts[team][r] += 1

        return {
            team: {r: (v / n_simulations) * 100 for r, v in rounds.items()}
            for team, rounds in counts.items()
        }
```

- [ ] **Step 4: Run tests — confirm all pass**

```bash
pytest tests/test_simulator.py -v
```

Expected: all 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add utils/simulator.py tests/test_simulator.py
git commit -m "feat: implement Monte Carlo tournament simulator"
```

---

## Task 10: 05_simulation.ipynb — 2026 Predictions

**Files:**
- Create: `05_simulation.ipynb`

- [ ] **Step 1: Cell 1 — load everything**

```python
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils.elo import compute_elo_ratings
from utils.simulator import TournamentSimulator

sns.set_theme(style='darkgrid', palette='muted')
np.random.seed(42)

with open('models/final_model.pkl', 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('data/results.csv', parse_dates=['date'])
df['date'] = df['date'].astype(str)
ratings, _, _ = compute_elo_ratings(df)

with open('data/wc2026_groups.json') as f:
    groups = json.load(f)['groups']

print(f"Loaded {len(groups)} groups, {sum(len(v) for v in groups.values())} teams")
```

- [ ] **Step 2: Cell 2 — run 10,000 simulations**

```python
# takes roughly 3-5 minutes depending on hardware
sim = TournamentSimulator(model=model, elo_ratings=ratings,
                          groups=groups, df_history=df)

print("Running 10,000 simulations...")
results = sim.run(n_simulations=10000)
print("Done.")

results_df = pd.DataFrame(results).T.sort_values('winner', ascending=False)
print("\nTop 10 predicted tournament winners:")
print(results_df.head(10).round(1))
```

- [ ] **Step 3: Cell 3 — tournament win probability bar chart**

```python
top20 = results_df.head(20)

fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.barh(top20.index[::-1], top20['winner'][::-1],
               color='steelblue', edgecolor='white')
bars[-1].set_color('gold')   # highlight the predicted winner

ax.set_title('2026 World Cup Win Probability — Top 20 Teams', fontsize=14)
ax.set_xlabel('Probability of Winning the Tournament (%)')
plt.tight_layout()
plt.show()
```

- [ ] **Step 4: Cell 4 — round-by-round heatmap**

```python
round_cols = ['winner', 'final', 'sf', 'qf', 'r16', 'r32']
top32 = results_df.head(32)[round_cols].rename(columns={
    'winner': 'Winner', 'final': 'Final', 'sf': 'Semi-Final',
    'qf': 'Quarter-Final', 'r16': 'Round of 16', 'r32': 'Round of 32',
})

fig, ax = plt.subplots(figsize=(10, 16))
sns.heatmap(top32, annot=True, fmt='.1f', cmap='YlOrRd',
            linewidths=0.5, ax=ax, cbar_kws={'label': '% chance of reaching round'})
ax.set_title('2026 World Cup — Round-by-Round Probabilities (%)', fontsize=13)
plt.tight_layout()
plt.show()
```

- [ ] **Step 5: Cell 5 — group advancement probabilities**

```python
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()

for i, (group_id, teams) in enumerate(sorted(groups.items())):
    ax = axes[i]
    group_results = results_df.loc[
        [t for t in teams if t in results_df.index]
    ].sort_values('r32', ascending=False)

    ax.barh(group_results.index[::-1], group_results['r32'][::-1],
            color='steelblue', edgecolor='white')
    ax.set_title(f'Group {group_id}', fontsize=11)
    ax.set_xlabel('% chance of advancing')
    ax.axvline(50, color='red', linestyle='--', alpha=0.4)

plt.suptitle('Group Stage Advancement Probability', fontsize=14, y=1.01)
plt.tight_layout()
plt.show()
```

- [ ] **Step 6: Run Kernel → Restart & Run All. Simulation cell will take a few minutes.**

- [ ] **Step 7: Commit**

```bash
git add 05_simulation.ipynb
git commit -m "feat: add 2026 World Cup simulation notebook"
```

---

## Task 11: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Create README.md**

```markdown
# wc-predictor2026

A machine learning pipeline for predicting the 2026 FIFA World Cup.

Built an ELO rating engine from scratch using 150+ years of international match results, trained an XGBoost classifier to output win/draw/loss probabilities for any matchup, then ran 10,000 Monte Carlo simulations through the full 48-team bracket.

## Key Findings

*(Fill in after running 05_simulation.ipynb — who does the model predict wins?)*

## Pipeline

| Notebook | Description |
|---|---|
| `01_eda.ipynb` | Data exploration — match counts, goals over time, outcome distribution |
| `02_elo.ipynb` | ELO rating engine, ratings over time, current leaderboard |
| `03_features.ipynb` | Feature engineering, ELO–outcome correlation plots |
| `04_model.ipynb` | XGBoost training, log loss curves, confusion matrix, ROC, SHAP |
| `05_simulation.ipynb` | 2026 World Cup Monte Carlo simulation, bracket predictions |

## Setup

```bash
pip install -r requirements.txt
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) and save as `data/results.csv`. Then run the notebooks in order.

## Model

XGBoost multi-class classifier (`objective=multi:softprob`) trained on international matches from 2006–2018, validated on 2019–2021, tested on the 2022 World Cup. Final model retrained on all data through 2024 for the 2026 prediction.

**Features:** ELO difference, team ELO ratings, recent form (last 10 matches), head-to-head win rate, neutral venue flag, confederation matchup.

**Test log loss:** *(fill in after running 04_model.ipynb)*

## Tech Stack

Python · XGBoost · scikit-learn · SHAP · pandas · scipy · matplotlib · seaborn
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "feat: add README"
```

---

## Run All Tests

- [ ] **Final check — run the full test suite**

```bash
pytest tests/ -v
```

Expected: all tests PASS with output showing `test_elo.py`, `test_features.py`, and `test_simulator.py`.
