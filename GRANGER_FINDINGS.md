# Granger Causality Analysis: Key Findings

## The Question

We asked: **What's the causal relationship between positioning (aggression) and gold leads?**

Two competing hypotheses:
1. **Aggression → Gold**: Aggressive positioning generates advantages (kills, farm, pressure)
2. **Gold → Aggression**: Gold leads enable aggressive positioning (you can push when ahead)

## Results

| Direction | Significant Games | Percentage | Mean p-value |
|-----------|------------------|------------|--------------|
| Aggression → Gold | 22/37 | 59.5% | 0.119 |
| **Gold → Aggression** | **28/37** | **75.7%** | **0.044** |

## Interpretation

**Gold leads CAUSE aggressive positioning more than aggressive positioning causes gold leads.**

This confirms our hypothesis from the correlation analysis:
- Teams don't win because they're aggressive
- Teams are aggressive because they're winning
- Aggression is primarily a **symptom**, not a **cause**

## Nuance: It's Not One-Directional

The relationship is **bidirectional but asymmetric**:

```
Gold Lead ──────────────────> Aggression  (75.7% of games)
    ▲                              │
    │                              │
    └───────── (59.5% of games) ───┘
```

Aggression does feed back into gold generation in ~60% of games — but gold's effect on aggression is stronger and more consistent.

## Breakdown by Winner

| | Blue Wins | Red Wins |
|--|-----------|----------|
| Aggression → Gold | 50.0% | **73.3%** |
| Gold → Aggression | **81.8%** | 66.7% |

Interesting pattern:
- In **Blue wins**, gold very strongly leads to aggression (82%)
- In **Red wins**, aggression more often leads to gold (73%)

**Possible interpretation**: When blue side wins, they leverage gold leads into map control (expected snowball). When red side wins, they may be generating leads *through* aggressive plays (comeback pattern? or counter-jungle strategies?).

This warrants further investigation.

## Timing

Both effects operate at **1-minute lag** — changes in gold/aggression propagate quickly.

## What This Means for Future Analysis

### Confirmed
- Our correlation-based model (94% accuracy) is detecting real patterns
- But those patterns are mostly **effects**, not **causes**

### Next Questions
1. **When does aggression cause gold?** (Early game? Specific situations?)
2. **Does positioning before objectives matter?** (Controlling for gold)
3. **Are there "unexplained" positioning advantages?** (Good positioning beyond what gold explains)

### Methodological Implication
For objective prediction models, we MUST control for gold difference. Otherwise we'll attribute to "positioning" what's really just "being ahead."

---

## Technical Notes

- Used Granger causality test with max lag of 3 minutes
- F-test p-values reported (SSR-based)
- Series standardized per-game for comparability
- 37 games had sufficient time-series length for analysis

## Files Generated

- `granger_results.csv` — per-game p-values and lag structure
- `game_timeseries.csv` — minute-by-minute data for all games
