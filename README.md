# LoL Win Predictor: Spatial Analysis of Professional Match Outcomes

A machine learning research project that predicts professional League of Legends match outcomes with **93.96% accuracy** using only player position data, then rigorously investigates the causal mechanisms through Granger causality, time-series analysis, and objective-centric modeling.

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikit-learn)
![statsmodels](https://img.shields.io/badge/Stats-statsmodels-4051B5)

## The Research Question

> **Does aggressive positioning _cause_ teams to win, or is it merely a _symptom_ of already having a gold lead?**

## Key Findings

### 1. Win Prediction: 93.96% Accuracy from Position Alone

A Random Forest classifier trained on 12 spatial features (aggression depth, enemy jungle time, team spread, river control) predicts match winners with 93.96% cross-validated accuracy across 67 professional matches.

| Feature | Importance |
|---------|------------|
| Blue aggression (depth into enemy territory) | 25.1% |
| Red aggression | 22.2% |
| Blue avg Y position | 18.7% |
| Red avg Y position | 8.3% |
| Enemy jungle invasion time | 9.0% |

### 2. Granger Causality: Gold Leads CAUSE Aggression (Not Vice Versa)

| Direction | Significant in % of Games | Mean p-value |
|-----------|---------------------------|--------------|
| **Gold -> Aggression** | **75.7%** | 0.044 |
| Aggression -> Gold | 59.5% | 0.119 |

Gold leads cause aggressive positioning in 75.7% of games. Aggression feeds back into gold generation in 59.5% - the relationship is bidirectional but asymmetric. **Aggression is primarily a symptom, not a cause.**

### 3. Time-Slice Analysis

Position predictiveness increases throughout the game. Early-game positioning differences may reflect genuine strategic choices, while late-game positioning is almost entirely determined by gold state.

### 4. Objective Control

Separate logistic regression models assess whether positioning before Dragon/Baron/Rift Herald spawns predicts who secures the objective, controlling for gold differential.

## Project Structure

```
lol-win-predictor/
├── run_all.py                         # Master pipeline (validate -> extract -> analyze)
├── validate_data.py                   # Data quality checks
├── extract_features.py                # Position -> 12 spatial features per game
├── extract_timeseries.py              # Per-minute gold + aggression time series
├── extract_objectives.py              # Objective events with pre-spawn game state
├── train_model.py                     # Random Forest win prediction model
├── granger_analysis.py                # Granger causality tests (aggression <-> gold)
├── analyze_objectives.py              # Logistic regression: position vs gold for objectives
├── analysis_timeslice.py              # Accuracy at 5/10/15/20 minute marks
├── analysis_positioning_kills.py      # Kill locations and positioning patterns
├── analysis_unexplained_aggression.py # Residual analysis: position beyond gold
├── analysis_comeback.py               # Comeback mechanics analysis
├── analysis_preobjective.py           # Pre-objective positioning study
├── analysis_first_blood.py            # First blood impact analysis
├── analysis_player_movement.py        # Individual player movement patterns
├── deep_trajectory_analysis.py        # Game trajectory clustering
├── ANALYSIS_SUMMARY.md                # Full writeup with methodology
├── RESEARCH_ROADMAP.md                # Phase-by-phase research plan
├── GRANGER_FINDINGS.md                # Granger causality results
└── RESEARCH_SUMMARY_COMPLETE.md       # Comprehensive findings document
```

## Pipeline

```bash
# Run the complete pipeline
python run_all.py

# Or run individual steps:
python run_all.py --validate   # Only validate data
python run_all.py --extract    # Only extract features
python run_all.py --analyze    # Only run analysis
```

### Pipeline Steps

1. **Validate** - Check JSONL file integrity and data quality
2. **Extract Features** - Parse per-second position data into 12 game-level features
3. **Extract Time Series** - Build minute-by-minute gold + aggression time series
4. **Extract Objectives** - Identify Dragon/Baron events with game state at T-60s
5. **Train Model** - Random Forest with 5-fold cross-validation
6. **Granger Analysis** - Per-game causality tests with lag structure

### Outputs

| File | Description |
|------|-------------|
| `game_features.json` | 12 spatial features per game |
| `game_timeseries.csv` | Minute-by-minute gold/aggression data |
| `objectives.csv` | Objective events with pre-spawn context |
| `granger_results.csv` | Per-game p-values and lag structure |

## Data

Input: Riot Games per-second event streams (`events_*_riot.jsonl`) containing `stats_update` events with player positions, champion names, and game time for 67+ professional matches.

Map coordinate system:
- Blue base: (0, 0) - bottom-left
- Red base: (15000, 15000) - top-right

## Dependencies

```
numpy
scikit-learn
pandas
statsmodels
scipy
matplotlib
seaborn
```

## Methodology Notes

- **Correlation vs Causation**: The 94% accuracy reflects correlation, not causation. Position is a downstream proxy for gold, items, and objectives.
- **Granger Causality**: Tests whether past values of X help predict Y beyond Y's own history. Not true causation, but temporal precedence.
- **Sample Size**: 67 games is sufficient for proof-of-concept but borderline for robust causal claims. The research roadmap outlines paths to 200+ games.

## License

MIT
