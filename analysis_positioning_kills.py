"""
Analysis 2: Positioning -> Kills (Controlled for Gold)
When a team is more aggressive, do they get more kills in the next 1-2 minutes?
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler


def main():
    df = pd.read_csv('game_timeseries.csv')
    print(f"Loaded {len(df)} data points from {df['game_id'].nunique()} games\n")

    print("=" * 70)
    print("POSITIONING -> KILLS ANALYSIS")
    print("=" * 70)
    print("\nQuestion: Does aggressive positioning lead to more kills?")
    print("Method: Predict kill changes in next minute from current positioning")
    print("        Controlled for gold difference\n")

    # Create lagged features: current state predicting next minute's outcome
    rows = []

    for game_id in df['game_id'].unique():
        game_df = df[df['game_id'] == game_id].sort_values('minute')

        for i in range(len(game_df) - 1):
            current = game_df.iloc[i]
            next_row = game_df.iloc[i + 1]

            # Only look at minutes 5-30 (skip very early and very late)
            if current['minute'] < 5 or current['minute'] > 30:
                continue

            # Calculate kill change
            blue_kills_gained = next_row['blue_kills_total'] - current['blue_kills_total']
            red_kills_gained = next_row['red_kills_total'] - current['red_kills_total']
            kill_diff_change = blue_kills_gained - red_kills_gained

            rows.append({
                'game_id': game_id,
                'minute': current['minute'],
                'aggression_diff': current['aggression_diff'],
                'gold_diff': current['gold_diff'],
                'blue_aggression': current['blue_aggression'],
                'red_aggression': current['red_aggression'],
                'blue_kills_next': blue_kills_gained,
                'red_kills_next': red_kills_gained,
                'kill_diff_next': kill_diff_change,
                'any_kills_next': 1 if (blue_kills_gained + red_kills_gained) > 0 else 0,
                'blue_got_kill': 1 if blue_kills_gained > 0 else 0,
                'red_got_kill': 1 if red_kills_gained > 0 else 0
            })

    analysis_df = pd.DataFrame(rows)
    print(f"Created {len(analysis_df)} minute-to-minute observations\n")

    # Analysis 1: Does aggression predict getting kills?
    print("-" * 50)
    print("1. Does BLUE aggression predict BLUE getting kills?")
    print("-" * 50)

    X = analysis_df[['blue_aggression', 'gold_diff']].values
    y = analysis_df['blue_got_kill'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)

    print(f"   Aggression coefficient: {model.coef_[0][0]:+.3f}")
    print(f"   Gold diff coefficient:  {model.coef_[0][1]:+.3f}")

    if model.coef_[0][0] > 0:
        print("   -> More aggressive positioning INCREASES kill probability")
    else:
        print("   -> More aggressive positioning DECREASES kill probability")

    # Analysis 2: Aggression only (without gold control)
    print("\n" + "-" * 50)
    print("2. Aggression effect WITHOUT controlling for gold")
    print("-" * 50)

    X_agg_only = analysis_df[['blue_aggression']].values
    X_scaled_agg = scaler.fit_transform(X_agg_only)
    model_agg = LogisticRegression(max_iter=1000)
    model_agg.fit(X_scaled_agg, y)

    print(f"   Aggression coefficient (raw): {model_agg.coef_[0][0]:+.3f}")

    # Analysis 3: By game phase
    print("\n" + "-" * 50)
    print("3. Aggression -> Kills by game phase")
    print("-" * 50)

    for phase_name, min_start, min_end in [('Early (5-15)', 5, 15), ('Mid (15-25)', 15, 25), ('Late (25+)', 25, 40)]:
        phase_df = analysis_df[(analysis_df['minute'] >= min_start) & (analysis_df['minute'] < min_end)]
        if len(phase_df) < 100:
            continue

        X_phase = phase_df[['blue_aggression', 'gold_diff']].values
        y_phase = phase_df['blue_got_kill'].values

        X_phase_scaled = scaler.fit_transform(X_phase)
        model_phase = LogisticRegression(max_iter=1000)
        model_phase.fit(X_phase_scaled, y_phase)

        print(f"\n   {phase_name}:")
        print(f"     Aggression coef (controlled): {model_phase.coef_[0][0]:+.3f}")
        print(f"     Gold coef:                    {model_phase.coef_[0][1]:+.3f}")

    # Analysis 4: Kill difference prediction
    print("\n" + "-" * 50)
    print("4. Aggression diff -> Kill diff (who gets more kills)")
    print("-" * 50)

    X_diff = analysis_df[['aggression_diff', 'gold_diff']].values
    y_diff = analysis_df['kill_diff_next'].values

    X_diff_scaled = scaler.fit_transform(X_diff)
    model_diff = LinearRegression()
    model_diff.fit(X_diff_scaled, y_diff)

    print(f"   Aggression diff coefficient: {model_diff.coef_[0]:+.4f}")
    print(f"   Gold diff coefficient:       {model_diff.coef_[1]:+.4f}")

    # Interpret
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    agg_effect = model.coef_[0][0]
    gold_effect = model.coef_[0][1]

    print(f"\nControlled analysis shows:")
    print(f"  - Aggression coefficient: {agg_effect:+.3f}")
    print(f"  - Gold coefficient:       {gold_effect:+.3f}")

    if agg_effect > 0.05:
        print("\n-> Aggressive positioning DOES increase kill probability,")
        print("   even after controlling for gold advantage.")
        print("   This suggests positioning has independent causal value.")
    elif agg_effect < -0.05:
        print("\n-> Aggressive positioning DECREASES kill probability when controlled.")
        print("   Being aggressive without a gold lead may be risky.")
    else:
        print("\n-> Positioning has minimal effect on kills after controlling for gold.")
        print("   Kills are primarily determined by gold advantage.")

    # Save
    analysis_df.to_csv('analysis_positioning_kills_data.csv', index=False)
    print("\nData saved to analysis_positioning_kills_data.csv")


if __name__ == '__main__':
    main()
