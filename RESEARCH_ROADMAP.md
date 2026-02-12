# Research Roadmap: From Correlation to Causation

## The Core Research Questions

1. **Granger Causality**: Does aggression at time T predict gold lead at T+1? Or does gold lead at T predict aggression at T+1? (Or both?)

2. **Objective Control**: Does positioning before Dragon/Baron/Atakhan spawn affect probability of securing it — *controlling for gold lead*?

3. **Strategic Value of Position**: Is there "unexplained" positional value beyond what gold difference accounts for?

---

## Phase 1: Data Infrastructure

### What We Need to Extract

Before we can answer causal questions, we need richer time-series data:

```
For each game, at each minute (0-40):
├── Team gold (blue, red)
├── Gold difference
├── Team positions (all 10 players)
├── Aggression scores (computed)
├── Territory control metrics
├── Objectives available (dragon up? baron up?)
├── Objectives taken (who got it?)
└── Recent events (kills in last 60s, towers taken)
```

### Data Structure

```python
# Target format: one row per game per minute
{
    "game_id": "2850440",
    "minute": 15,

    # Gold state
    "blue_gold": 24500,
    "red_gold": 22100,
    "gold_diff": 2400,  # blue perspective

    # Position state
    "blue_aggression": 0.52,
    "red_aggression": 0.41,
    "blue_avg_x": 7800,
    "blue_avg_y": 8200,
    # ... etc

    # Objective state
    "dragon_alive": True,
    "dragon_type": "infernal",
    "baron_alive": False,
    "time_until_dragon": 45,  # seconds

    # Outcomes (for next interval)
    "next_gold_diff": 2800,      # at minute 16
    "dragon_taken_by": "blue",   # in next 2 min
    "dragon_taken": True
}
```

### Implementation Priority

```
[Week 1] Extract time-series gold + position data
[Week 2] Add objective events (dragon/baron spawns and takes)
[Week 3] Build analysis-ready dataset
```

---

## Phase 2: Granger Causality Analysis

### The Question

Does past aggression help predict future gold leads, beyond what past gold leads already predict?

### Formal Definition

Variable X "Granger-causes" Y if:
- Past values of X help predict Y
- Even after accounting for past values of Y

### Implementation

```python
from statsmodels.tsa.stattools import grangercausalitytests

# For each game, create time series:
# aggression[t] and gold_diff[t] for t = 1, 2, ..., 40 minutes

# Test: Does aggression Granger-cause gold_diff?
grangercausalitytests(data[['gold_diff', 'aggression']], maxlag=3)

# Test: Does gold_diff Granger-cause aggression?
grangercausalitytests(data[['aggression', 'gold_diff']], maxlag=3)
```

### Possible Outcomes

| Result | Interpretation |
|--------|----------------|
| Aggression → Gold (significant) | Aggression has causal effect on gold |
| Gold → Aggression (significant) | Gold enables aggression (expected) |
| Both significant | Bidirectional feedback loop |
| Only Gold → Aggression | Aggression is purely a symptom |

### Refinements

1. **Control for game phase**: Early game (0-14 min) vs mid game (14-25) vs late game (25+)
2. **Lag selection**: Does aggression at T affect gold at T+1? T+2? T+5?
3. **Panel data**: Pool all 67 games for more statistical power

---

## Phase 3: Objective-Centric Analysis

This is where it gets interesting. Instead of predicting "who wins the game," predict "who wins the next dragon."

### The Setup

For each objective spawn:
- **Treatment**: Team positioning in the 60 seconds before spawn
- **Outcome**: Which team secured the objective
- **Confounders**: Gold difference, previous objectives, game time

### Key Metrics to Extract

```python
# For each dragon/baron spawn event:
{
    "objective": "dragon",
    "dragon_number": 2,
    "spawn_time": 1200,  # 20 minutes

    # State at spawn_time - 60 seconds (the "decision window")
    "gold_diff": 1500,
    "blue_players_in_river": 3,
    "red_players_in_river": 2,
    "blue_vision_in_pit": True,
    "blue_jungler_distance_to_pit": 1200,
    "red_jungler_distance_to_pit": 3400,

    # Outcome
    "secured_by": "blue",
    "fight_occurred": True,
    "kills_during_fight": 2
}
```

### Analysis Approach

**Logistic Regression with Controls**:

```python
P(blue_secures_dragon) = logistic(
    β0 +
    β1 * gold_diff +           # Control for gold
    β2 * blue_river_presence + # Treatment: positioning
    β3 * blue_jungle_distance  # Treatment: jungler position
)
```

If β2 and β3 are significant *after controlling for gold_diff*, then positioning has independent causal effect.

### Propensity Score Matching

For stronger causal claims:

1. **Define treatment**: "Blue team had 3+ players near dragon pit 60s before spawn"
2. **Calculate propensity**: P(treatment | gold_diff, game_time, dragon_number)
3. **Match games**: Find pairs with similar propensity but different treatment
4. **Compare outcomes**: Do treated games secure dragon more often?

```python
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

# Step 1: Propensity model
propensity_model = LogisticRegression()
propensity_model.fit(X_confounders, treatment)
propensity_scores = propensity_model.predict_proba(X_confounders)[:, 1]

# Step 2: Match treated to control
treated_indices = np.where(treatment == 1)[0]
control_indices = np.where(treatment == 0)[0]

nn = NearestNeighbors(n_neighbors=1)
nn.fit(propensity_scores[control_indices].reshape(-1, 1))
matches = nn.kneighbors(propensity_scores[treated_indices].reshape(-1, 1))

# Step 3: Compare outcomes in matched pairs
treated_outcomes = outcomes[treated_indices]
matched_control_outcomes = outcomes[control_indices[matches[1].flatten()]]

ate = treated_outcomes.mean() - matched_control_outcomes.mean()
print(f"Average Treatment Effect: {ate:.3f}")
```

---

## Phase 4: Specific Causal Questions

### Question 1: River Control Before Dragon

**Hypothesis**: Teams with more players in river 60s before dragon spawn secure dragon more often, even controlling for gold.

**Variables**:
- Treatment: blue_river_count > red_river_count
- Outcome: blue_secured_dragon
- Controls: gold_diff, dragon_number, game_time

### Question 2: Jungler Positioning

**Hypothesis**: Jungler proximity to objective predicts securing it, controlling for gold and team presence.

**Variables**:
- Treatment: blue_jungler_distance < red_jungler_distance
- Outcome: blue_secured_objective
- Controls: gold_diff, team_river_presence, smite_available

### Question 3: Vision Setup

**Hypothesis**: Teams that establish vision in pit area before spawn secure objectives more often.

**Variables**:
- Treatment: wards_placed_in_pit_area (from ward_placed events)
- Outcome: objective_secured
- Controls: gold_diff, player_positions

### Question 4: Early Aggression → Snowball

**Hypothesis**: Aggression in minutes 3-8 (before first dragon) predicts gold lead at 15 minutes.

**Variables**:
- Treatment: early_aggression_score (avg position minutes 3-8)
- Outcome: gold_diff_at_15
- Controls: matchup_difficulty (champion win rates), side (blue/red)

---

## Phase 5: Time-Series Deep Dive

### Sliding Window Analysis

Instead of fixed time points, use rolling windows:

```python
# For each 60-second window in the game:
# 1. Calculate aggression
# 2. Calculate gold change in NEXT 60 seconds
# 3. Build regression: next_gold_change ~ current_aggression + current_gold

results = []
for start_time in range(0, game_length - 120, 60):
    window_aggression = get_aggression(start_time, start_time + 60)
    current_gold = get_gold_diff(start_time + 60)
    next_gold = get_gold_diff(start_time + 120)
    gold_change = next_gold - current_gold

    results.append({
        'time': start_time,
        'aggression': window_aggression,
        'gold': current_gold,
        'gold_change': gold_change
    })
```

### Vector Autoregression (VAR)

Model the joint dynamics of aggression and gold:

```python
from statsmodels.tsa.api import VAR

# Create multivariate time series
data = df[['aggression', 'gold_diff']].values

# Fit VAR model
model = VAR(data)
results = model.fit(maxlags=3)

# Impulse response: if aggression increases, what happens to gold over next 5 minutes?
irf = results.irf(10)
irf.plot()
```

This shows: "If we shock aggression upward at time T, how does gold respond at T+1, T+2, ..., T+10?"

---

## Phase 6: Building the Analysis Pipeline

### Recommended Architecture

```
data/
├── raw/                     # Original JSONL files
├── processed/
│   ├── timeseries/         # Per-game, per-minute data
│   ├── objectives/         # Per-objective event data
│   └── features/           # Pre-computed features
│
analysis/
├── 01_extract_timeseries.py
├── 02_extract_objectives.py
├── 03_granger_causality.py
├── 04_objective_prediction.py
├── 05_propensity_matching.py
└── utils/
    ├── position_features.py
    └── objective_detection.py
│
results/
├── granger_results.json
├── objective_model.pkl
└── figures/
```

### Iteration Strategy

```
Start simple, add complexity:

v0.1: Time-slice analysis (already have this)
      → Does 10-min aggression predict win?

v0.2: Gold + aggression time series
      → Granger causality tests

v0.3: Add objective events
      → Dragon/Baron prediction models

v0.4: Propensity matching
      → Causal effect estimates

v0.5: Full VAR model
      → Impulse response analysis
```

---

## Statistical Considerations

### Sample Size

| Analysis | Games Needed | Current Status |
|----------|--------------|----------------|
| Basic correlations | 30+ | ✓ Have 67 |
| Granger causality | 50+ | ✓ Have 67 |
| Logistic regression | 100+ | ⚠️ Borderline |
| Propensity matching | 200+ | ✗ Need more |
| Subgroup analysis | 500+ | ✗ Need more |

**Recommendation**: Current dataset is sufficient for Phase 2-3. For Phase 4-5 with robust confidence intervals, aim for 200+ games.

### Multiple Comparisons

When testing many hypotheses (multiple objectives, multiple time windows), control for false discovery:

```python
from statsmodels.stats.multitest import multipletests

# Collect all p-values
pvalues = [test1_p, test2_p, test3_p, ...]

# Benjamini-Hochberg correction
rejected, corrected_p, _, _ = multipletests(pvalues, method='fdr_bh')
```

### Effect Size vs. Significance

With enough data, tiny effects become "significant." Always report:
- **Effect size**: "Positioning increases dragon probability by 8%"
- **Confidence interval**: "95% CI: [3%, 13%]"
- **Practical significance**: "Is 8% enough to change strategy?"

---

## Immediate Next Steps

### Step 1: Build Time-Series Extractor (This Week)

```python
# extract_timeseries.py
# Output: CSV with one row per game per minute
# Columns: game_id, minute, blue_gold, red_gold, gold_diff,
#          blue_aggression, red_aggression, blue_avg_x, ...
```

### Step 2: Run Granger Tests (Next)

```python
# granger_analysis.py
# For each game: test aggression → gold and gold → aggression
# Aggregate results across all games
# Report: % of games where aggression Granger-causes gold
```

### Step 3: Extract Objective Events (Then)

```python
# extract_objectives.py
# Find all dragon/baron kills in event stream
# For each: capture game state 60s before
# Output: CSV with one row per objective
```

### Step 4: Build Objective Predictor (Finally)

```python
# objective_model.py
# Logistic regression: P(blue_secures) ~ gold + position + ...
# Report: coefficients, significance, effect sizes
```

---

## Expected Findings (Hypotheses)

Based on domain knowledge, we expect:

1. **Bidirectional Granger causality** — gold enables aggression AND aggression generates gold (via farm, pressure, picks)

2. **Diminishing returns** — aggression when ahead is safe and compounds leads; aggression when behind is risky and often backfires

3. **Objective positioning matters** — but jungler position matters more than team position (smite is deterministic)

4. **Vision is underrated** — ward placement before objectives may have larger effect than player positioning

5. **Early game is more causal** — position differences before 10 min reflect strategic choices; after 20 min they reflect game state

---

## Tools & Libraries

```python
# Core
pandas          # Data manipulation
numpy           # Numerics

# Statistics
statsmodels     # Granger causality, VAR, regression
scipy           # Statistical tests

# ML
scikit-learn    # Logistic regression, propensity scores

# Visualization
matplotlib      # Basic plots
seaborn         # Statistical visualizations

# Causal inference (advanced)
dowhy           # Causal inference framework
econml          # Microsoft's causal ML library
```

---

## Summary

You're building toward answering: **"What positioning decisions actually cause better outcomes?"**

The path:
1. **Granger causality** → Does aggression predict future gold, or just reflect current gold?
2. **Objective analysis** → Does pre-objective positioning affect outcomes, controlling for gold?
3. **Propensity matching** → What's the causal effect of "good" positioning?
4. **VAR/impulse response** → How do positioning shocks propagate through the game?

This is legitimate sports analytics research. The methodology transfers to any sport with spatial tracking data (basketball, soccer, etc.).

Start with the time-series extractor — everything else builds on that foundation.
