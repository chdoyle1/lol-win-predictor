# Win Prediction from Player Movement Data: A Machine Learning Analysis

## Executive Summary

This project demonstrates that professional League of Legends match outcomes can be predicted with **93.96% accuracy** using only player position data. We analyzed 67 professional esports matches, extracting spatial features from per-second player coordinates, and trained a Random Forest classifier to identify patterns that correlate with victory.

However, as we discuss below, **correlation is not causation** — and understanding this distinction is critical to drawing meaningful insights from the data.

---

## Data Source

### Input Data
- **67 professional matches** from Riot Games esports events
- **Per-second position updates** for all 10 players (5 per team)
- **~2000+ position snapshots per player per game** (30-40 minute matches)
- **Binary outcome label**: Blue team win (1) or Red team win (0)

### Data Structure
Each game file (JSONL format) contains `stats_update` events with:
```json
{
  "participantID": 1,
  "position": {"x": 6708, "z": 7212},
  "championName": "Renekton",
  "gameTime": 108
}
```

The map coordinate system:
- **Blue base**: (0, 0) — bottom-left corner
- **Red base**: (15000, 15000) — top-right corner
- **Map center**: (~7500, ~7500)

---

## Feature Engineering

We extracted 10 spatial features per game, designed to capture team positioning behavior:

### Position Features
| Feature | Description | Intuition |
|---------|-------------|-----------|
| `blue_avg_x` | Mean X position of blue team | Horizontal map presence |
| `blue_avg_y` | Mean Y position of blue team | Vertical map presence |
| `red_avg_x` | Mean X position of red team | Horizontal map presence |
| `red_avg_y` | Mean Y position of red team | Vertical map presence |

### Aggression Features
| Feature | Description | Intuition |
|---------|-------------|-----------|
| `blue_aggression` | (avg_x + avg_y) / 30000 | How deep into enemy territory (0-1 scale) |
| `red_aggression` | 1 - (avg_x + avg_y) / 30000 | How deep into enemy territory (0-1 scale) |

### Territory Control Features
| Feature | Description | Intuition |
|---------|-------------|-----------|
| `blue_enemy_jungle` | % time with x > 9000 | Invading red jungle |
| `red_enemy_jungle` | % time with x < 6000 | Invading blue jungle |
| `blue_river` | % time in center (6000 < x < 9000) | Objective control zone |
| `red_river` | % time in center (6000 < x < 9000) | Objective control zone |

### Coordination Features
| Feature | Description | Intuition |
|---------|-------------|-----------|
| `blue_spread` | std(x) + std(y) | Team grouping (lower = more coordinated) |
| `red_spread` | std(x) + std(y) | Team grouping (lower = more coordinated) |

---

## Model Architecture

### Algorithm: Random Forest Classifier
- **100 decision trees** (n_estimators=100)
- **Max depth of 5** (prevents overfitting on small dataset)
- **5-fold cross-validation** (robust accuracy estimate)
- **StandardScaler preprocessing** (normalizes feature ranges)

### Why Random Forest?
1. **Handles small datasets well** — doesn't require thousands of samples
2. **Provides feature importance** — interpretable insights
3. **Resistant to overfitting** — ensemble of weak learners
4. **No hyperparameter sensitivity** — works well out-of-box

---

## Results

### Accuracy
```
Cross-validation accuracy: 93.96% (+/- 11.46%)
```

The model correctly predicts the winner in ~94% of games using only position data. The ±11.46% confidence interval reflects variance from our relatively small sample size.

### Class Balance
```
Blue wins: 33 (49.3%)
Red wins: 34 (50.7%)
```

Near-perfect balance means our accuracy isn't inflated by class imbalance — the model is learning real patterns, not just predicting the majority class.

### Feature Importance Rankings

```
Feature              Importance
──────────────────────────────────
blue_aggression      0.251  ############
red_aggression       0.222  ###########
blue_avg_y           0.187  #########
red_avg_y            0.083  ####
red_avg_x            0.077  ###
blue_enemy_jungle    0.051  ##
red_enemy_jungle     0.039  #
blue_avg_x           0.035  #
blue_spread          0.021  #
red_spread           0.016
red_river            0.011
blue_river           0.007
```

**Top predictors**: Aggression scores (how deep into enemy territory) account for ~47% of the model's predictive power.

---

## Critical Analysis: Correlation vs. Causation

### The Core Problem

Our model reveals a strong correlation:
> **Teams positioned deeper in enemy territory tend to win.**

But this does NOT mean:
> **"Going deeper into enemy territory causes teams to win."**

### Why This Distinction Matters

Consider the causal chain in a typical game:

```
Early advantages (kills, gold, objectives)
        ↓
    Gold lead
        ↓
    Item advantage
        ↓
    Win teamfights
        ↓
    Push into enemy territory  ← We measure this
        ↓
    Destroy nexus (win)
```

**Position is a SYMPTOM of winning, not a CAUSE.**

A team doesn't win because they walked to the enemy base — they're able to walk to the enemy base because they're already winning. The aggression metric captures the *consequence* of advantages, not the advantages themselves.

### The Reverse Causation Fallacy

If a coach interpreted our model naively:
> "Our model says aggression wins games — tell the players to push deeper!"

This would be disastrous advice. A team that's behind and pushes aggressively will simply die and lose faster. The correlation exists because **winning enables aggression**, not because aggression enables winning.

### What Our Model Actually Measures

Our position-based features are **proxy variables** that capture the downstream effects of many hidden variables:

| What We Measure | What It Actually Reflects |
|-----------------|---------------------------|
| High aggression | Team has map control, winning fights |
| Enemy jungle time | Jungler has vision control, is ahead |
| Low spread | Team is grouped for objectives (probably taking them) |
| High avg position | Team has pushed waves, taken towers |

The model works because these proxies are **highly correlated** with the true causal factors — but they are not the causal factors themselves.

---

## What Can We Actually Conclude?

### Valid Conclusions

1. **Position data alone is highly predictive** — game state can be inferred from where players are standing.

2. **Aggression is a reliable indicator** — if you want to know who's winning mid-game, check which team is positioned more aggressively.

3. **The features capture real game dynamics** — even simple spatial statistics reflect complex strategic states.

4. **This could power live win probability** — real-time position data could feed a win probability model for broadcasts.

### Invalid Conclusions

1. ~~"Teams should play more aggressively to win"~~ — aggression is enabled by leads, not the cause of them.

2. ~~"River control doesn't matter (low importance)"~~ — river control matters, but by the time you have it, you're probably already ahead, so position reflects it indirectly.

3. ~~"Team coordination (spread) is unimportant"~~ — it matters, but it's captured by other features (grouped teams push together, showing up as high aggression).

---

## Where To Go From Here

### 1. Isolate Causation with Time-Series Analysis

**The Problem**: Our current features aggregate the entire game, mixing early-game causes with late-game effects.

**The Solution**: Analyze position data in time slices:
- Extract features at 5, 10, 15, 20 minutes
- See which time periods are most predictive
- Early-game position differences might reveal causal factors

```python
# Example: Extract features at 10-minute mark only
features_10min = extract_features(game, max_time=600000)  # 600 seconds
```

**Hypothesis**: If early-game aggression (before big leads develop) predicts wins, that's closer to causal. If only late-game aggression predicts, it's purely correlation.

### 2. Add Leading Indicators

**The Problem**: Position is a lagging indicator — it shows who's winning, not why.

**The Solution**: Add features that capture causes:
- **Gold difference at 10 min** — early game success
- **First blood** — early advantage
- **Dragon/Baron control** — objective decisions
- **Kill participation** — teamfight execution

Then compare: Do these features predict wins independently of position? Does position add predictive power beyond them?

### 3. Difference-in-Differences Analysis

**The Problem**: Teams have different baseline playstyles — some teams always play aggressive, win or lose.

**The Solution**: Measure each team's aggression *relative to their own baseline*:
- Calculate average aggression for Team A across all games
- In a specific game, measure deviation from their average
- "Team A was 15% more aggressive than usual" might be more meaningful than raw aggression

### 4. Control for Game State

**The Problem**: A team with a 10k gold lead at 20 minutes will naturally be deeper in enemy territory.

**The Solution**: Build a model that predicts position from gold lead, then analyze the residuals:
```
Actual Position - Expected Position (given gold lead) = "Unexplained Aggression"
```

If unexplained aggression predicts wins, that's strategic positioning. If it doesn't, position is purely a function of gold.

### 5. Causal Inference Methods

**For advanced analysis**, consider:
- **Propensity score matching** — compare games where teams were equally ahead but had different position choices
- **Instrumental variables** — find factors that affect position but not winning directly
- **Granger causality** — does aggression at time T predict gold lead at time T+1, or vice versa?

### 6. Expand the Dataset

**Current limitation**: 67 games is enough for a proof-of-concept but not for robust causal claims.

**With 500+ games**, we could:
- Split by team skill level (do patterns differ for top vs. bottom teams?)
- Split by meta/patch (do patterns change over time?)
- Build team-specific models (does "T1 aggression" mean something different than "TSW aggression"?)

### 7. Add the Visual Component

**Circle back to the movement visualization**:
- Generate trail images for all 67 games
- Label them with win/loss
- Train a CNN to classify from images
- Use **Grad-CAM** or **saliency maps** to see which regions of the map the CNN focuses on

This could reveal spatial patterns that numeric features miss — maybe there's a specific chokepoint that winning teams control, invisible to our aggregate statistics.

---

## Technical Implementation Summary

### Files Created

```
ml-win-predictor/
├── extract_features.py   # Reads JSONL files, outputs features
├── train_model.py        # Trains Random Forest, prints results
├── game_features.json    # Extracted features for 67 games
└── ANALYSIS_SUMMARY.md   # This document
```

### Dependencies

```python
# Standard library
import json, os, glob

# Scientific computing
import numpy as np                    # pip install numpy
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler  # pip install scikit-learn
```

### Reproducibility

To reproduce results:
```bash
cd ml-win-predictor
python extract_features.py  # ~2 min to process 67 games
python train_model.py       # Instant
```

---

## Conclusion

We built a machine learning pipeline that predicts professional League of Legends match outcomes with 94% accuracy using only player position data. The model identifies team aggression (depth into enemy territory) as the strongest predictor.

However, **this finding reflects correlation, not causation**. Winning teams are positioned aggressively because they're winning — the position is an effect, not a cause. The aggression metric serves as a proxy for underlying advantages (gold, items, objectives) that enable aggressive positioning.

To move toward causal understanding, future work should:
1. Analyze position changes over time (not just game averages)
2. Control for confounding variables like gold lead
3. Use causal inference methods to isolate strategic choices from their consequences

Despite these limitations, the project demonstrates that spatial data alone carries significant predictive power — a finding with practical applications in live broadcast analytics, coaching review tools, and game state estimation.

---

*Analysis conducted on 67 professional matches from Riot Games esports data.*
*Model: Random Forest (100 trees, max depth 5, 5-fold CV)*
*Accuracy: 93.96% ± 11.46%*
