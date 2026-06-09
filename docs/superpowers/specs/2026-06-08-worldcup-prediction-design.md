# 2026 World Cup Prediction Model — Design Spec

**Date:** 2026-06-08  
**Target:** 2026 FIFA World Cup (USA/Canada/Mexico)  
**Goal:** Portfolio project — pre-tournament prediction of match outcomes and full bracket simulation

---

## Overview

A machine learning pipeline that predicts the 2026 World Cup. The core engine is an XGBoost classifier trained on historical international match data that outputs win/draw/loss probabilities for any matchup. A Monte Carlo tournament simulator runs the full 48-team bracket 10,000 times using those probabilities to produce percentage chances for each team reaching each round.

---

## Data

**Source:** Kaggle — "International football results 1872–2024" by Mart Jürisoo  
Single CSV, ~47,000 matches, columns: `date, home_team, away_team, home_score, away_score, tournament, neutral`  
No API key required. Pull the most recent version to include 2022 WC and 2023–2024 results.

**2026 fixture data:** Hardcoded JSON in `data/wc2026_groups.json` — the draw has already been made so this is static.

---

## ELO Engine

Computed match-by-match from 1872 forward. All teams start at 1500.

**Parameters:**
- K-factor: 40 for World Cup games, 30 for other tournaments, 20 for friendlies
- Margin of victory multiplier: larger wins shift ratings more than narrow ones
- Home advantage: added when `neutral=False`, suppressed when `neutral=True`

The ELO engine runs over the full historical dataset so ratings are well-calibrated by the time we reach the modern era. The 2022 World Cup results (Argentina winning, Germany's group exit, Morocco's run) are reflected in current ratings.

---

## Features

Feature matrix built for matches from **2006 onwards** only. All World Cup games are neutral venue.

| Feature | Description |
|---|---|
| `elo_diff` | Team1 ELO minus Team2 ELO at match time |
| `team1_elo` | Absolute ELO of team1 |
| `team2_elo` | Absolute ELO of team2 |
| `team1_form` | Team1 points-per-game over last 10 matches |
| `team2_form` | Team2 points-per-game over last 10 matches |
| `h2h_winrate` | Team1's historical win rate vs team2 (symmetric, venue-agnostic) |
| `is_neutral` | 1 if neutral venue — all World Cup games set to 1 |
| `confederation_matchup` | Encoded pair of confederations (e.g. UEFA vs CONMEBOL) |

Home/away features are retained for non-neutral training matches where home advantage is real. For tournament simulation, `is_neutral=1` suppresses this.

---

## Model

**XGBoost multi-class classifier** with `objective="multi:softprob"`  
Outputs probabilities for all three classes: team1 win / draw / team2 win

**Target:** 3-class — 0 = team2 win, 1 = draw, 2 = team1 win

**Train/val/test split (time-based, no shuffling):**
- Train: 2006–2018
- Validation: 2019–2021
- Test: 2022 World Cup (honest benchmark — same task as 2026)
- Final model for simulation: retrained on all data through 2024

**Hyperparameters tuned via cross-validation:** `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`  
Class weights applied to handle draw imbalance (draws are the rarest outcome).

**Primary metric:** Log loss — penalizes overconfident wrong predictions, correct for a probability model.

---

## Evaluation Visualizations

**During training (tracked per boosting round):**
- **Log loss curve** — train vs val, primary metric, penalizes overconfident wrong predictions
- **Classification error curve** — train vs val, 1 - accuracy; intuitive complement to log loss
- Both plotted side by side so overfitting is visible from two angles

**Post-training evaluation:**
- **Calibration curve** — are probabilities trustworthy? 60% confidence should win ~60% of the time
- **Confusion matrix** — where does the model struggle (draws expected to be the hardest class)
- **Classification report** — precision, recall, F1 per class (home win / draw / away win)
- **ROC curves** — one per class using one-vs-rest, with AUC score for each outcome type
- **SHAP feature importance** — which features drive predictions most; ELO diff expected to dominate
- **ELO over time** — line chart of top 10 teams' ratings from 2000–present

---

## Tournament Simulator

**Format:** 48 teams, 12 groups of 4. Top 2 from each group + 8 best third-place teams (24 total) advance to a Round of 32 knockout bracket.

**Monte Carlo approach — 10,000 simulations:**
1. For each group stage match, query the model for win/draw/loss probabilities
2. Sample one outcome weighted by those probabilities
3. Tally group standings (points, then goal difference as tiebreaker — simulated by sampling goals from a Poisson distribution parameterized by ELO difference)
4. Determine the 24 advancing teams
5. Simulate knockout rounds — draws go to ELO-weighted extra time/penalties
6. Record the winner

**Knockout draws:** When the model gives a draw probability in a knockout match, resolve via a coin flip weighted by ELO difference — slightly favors the stronger team even in shootouts.

**Output visualizations:**
- Tournament win % bar chart (all 48 teams ranked)
- Round-by-round heatmap (% chance each team reaches R32 / QF / SF / Final / Winner)
- Most likely group standings for each of the 12 groups
- Single "most probable bracket" — the deterministic prediction

---

## File Structure

```
worldcup/
├── 01_eda.ipynb               # Data exploration, match counts, goals over time
├── 02_elo.ipynb               # ELO engine, ratings over time, 2024 leaderboard
├── 03_features.ipynb          # Feature matrix, ELO-outcome correlation plots
├── 04_model.ipynb             # XGBoost training, evaluation, SHAP
├── 05_simulation.ipynb        # 2026 Monte Carlo simulator, all output charts
├── utils/
│   ├── elo.py                 # ELO engine (imported by notebooks)
│   └── simulator.py           # Tournament simulator logic
├── data/
│   ├── results.csv            # Kaggle international results dataset
│   └── wc2026_groups.json     # 2026 World Cup groups and bracket (static)
└── README.md                  # Project overview, key findings, how to run
```

---

## Code Style

- No emojis in code or notebooks
- Human-readable comments explaining non-obvious logic and key concepts
- One notebook per pipeline stage — keeps each focused and readable on GitHub
- Shared logic in `utils/` to keep notebooks clean
