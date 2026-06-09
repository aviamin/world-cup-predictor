# 2026 FIFA World Cup Predictor

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A machine learning pipeline that predicts the 2026 FIFA World Cup using 150+ years of international match history.

Built an ELO rating engine from scratch, trained an XGBoost multi-class classifier to output win/draw/loss probabilities for any matchup, then ran 1,000 Monte Carlo simulations through the full 48-team bracket.

---

## Predictions

**France** leads with a 16.6% chance of winning, just ahead of Spain at 15.8%. The model gives Europe five of the top ten spots, with Argentina as the highest-ranked CONMEBOL side at 9.6%.

| Rank | Team | Win % | Final % | Semi % |
|------|------|-------|---------|--------|
| 1 | France | 16.6 | 23.9 | 37.6 |
| 2 | Spain | 15.8 | 24.8 | 42.3 |
| 3 | Argentina | 9.6 | 15.9 | 24.9 |
| 4 | Brazil | 6.5 | 12.9 | 26.4 |
| 5 | England | 6.4 | 13.1 | 21.7 |
| 6 | Morocco | 5.8 | 9.8 | 19.6 |
| 7 | Ecuador | 5.8 | 11.8 | 21.3 |
| 8 | Colombia | 3.9 | 8.1 | 14.5 |
| 9 | Germany | 3.7 | 10.3 | 18.3 |
| 10 | Portugal | 3.3 | 7.5 | 14.4 |

![Win Probability](docs/win_probability.png)

![Round-by-Round Heatmap](docs/round_heatmap.png)

![Group Stage Advancement](docs/group_stage.png)

---

## Model

**XGBoost** multi-class classifier (`objective=multi:softprob`) trained on international matches from 2006–2018, validated on 2019–2021, tested on matches from 2022 onward (held out entirely during development).

| Metric | Value |
|--------|-------|
| Test Log Loss | 0.994 |
| Test Accuracy | 51.0% |
| Train size | 3,467 matches |
| Val size | 676 matches |
| Test size | 1,199 matches |

51% accuracy on a 3-class problem where the naive baseline (always predict home win) is ~46% — the model adds meaningful signal beyond just "home teams win more."

**Features:** ELO difference, team ELO ratings, recent form (last 10 matches, points-per-game normalized to [0,1]), head-to-head win rate, neutral venue flag, confederation matchup encoding.

![SHAP Feature Importance](docs/shap_importance.png)

![Training Curves](docs/training_curves.png)

![Confusion Matrix](docs/confusion_matrix.png)

---

## Pipeline

| Notebook | What it does |
|----------|-------------|
| `01_eda.ipynb` | Data exploration — match counts over time, goals, outcome distribution |
| `02_elo.ipynb` | ELO rating engine, ratings over time, current world leaderboard |
| `03_features.ipynb` | Feature engineering, ELO–outcome correlation check |
| `04_model.ipynb` | XGBoost training, log loss curves, confusion matrix, ROC, SHAP |
| `05_simulation.ipynb` | 2026 World Cup Monte Carlo simulation, bracket predictions |

Run them in order. Each notebook saves its outputs (model, features, ratings) for the next step.

---

## Setup

```bash
pip install -r requirements.txt
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) and save as `data/results.csv`. Then run the notebooks in order (01 → 05).

---

## Tech Stack

Python · XGBoost · scikit-learn · SHAP · pandas · NumPy · SciPy · matplotlib · seaborn
