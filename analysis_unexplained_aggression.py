"""
Analysis 3: Unexplained Aggression
Teams that are more aggressive than their gold lead would suggest - does that help?
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    df = pd.read_csv('game_timeseries.csv')
    print(f"Loaded {len(df)} data points from {df['game_id'].nunique()} games\n")

    print("=" * 70)
    print("UNEXPLAINED AGGRESSION ANALYSIS")
    print("=" * 70)
    print("\nQuestion: Teams that are more aggressive than expected given their gold -")
    print("          does that help or hurt them?\n")

    # Step 1: Model expected aggression from gold
    print("-" * 50)
    print("Step 1: Model expected aggression from gold")
    print("-" * 50)

    # Filter to meaningful game time
    analysis_df = df[(df['minute'] >= 5) & (df['minute'] <= 35)].copy()

    X_gold = analysis_df[['gold_diff']].values
    y_agg = analysis_df['aggression_diff'].values

    model_expected = LinearRegression()
    model_expected.fit(X_gold, y_agg)

    print(f"   Aggression = {model_expected.coef_[0]:.6f} * gold_diff + {model_expected.intercept_:.4f}")
    print(f"   R-squared: {model_expected.score(X_gold, y_agg):.3f}")

    # Step 2: Calculate unexplained aggression (residual)
    print("\n" + "-" * 50)
    print("Step 2: Calculate unexplained aggression")
    print("-" * 50)

    analysis_df['expected_aggression'] = model_expected.predict(X_gold)
    analysis_df['unexplained_aggression'] = analysis_df['aggression_diff'] - analysis_df['expected_aggression']

    print(f"   Mean unexplained aggression: {analysis_df['unexplained_aggression'].mean():.4f}")
    print(f"   Std unexplained aggression:  {analysis_df['unexplained_aggression'].std():.4f}")

    # Step 3: Does unexplained aggression predict wins?
    print("\n" + "-" * 50)
    print("Step 3: Does unexplained aggression predict WINS?")
    print("-" * 50)

    # Aggregate per game
    game_agg = analysis_df.groupby('game_id').agg({
        'unexplained_aggression': 'mean',
        'gold_diff': 'mean',
        'winner': 'first'
    }).dropna()

    X_unexp = game_agg[['unexplained_aggression']].values
    y_win = game_agg['winner'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_unexp)

    model_win = LogisticRegression(max_iter=1000)
    model_win.fit(X_scaled, y_win)

    print(f"   Unexplained aggression coefficient: {model_win.coef_[0][0]:+.3f}")

    if model_win.coef_[0][0] > 0.1:
        print("   -> Teams that are MORE aggressive than expected WIN more!")
    elif model_win.coef_[0][0] < -0.1:
        print("   -> Teams that are MORE aggressive than expected LOSE more!")
    else:
        print("   -> Unexplained aggression has minimal effect on wins")

    # Step 4: Does unexplained aggression predict gold CHANGE?
    print("\n" + "-" * 50)
    print("Step 4: Does unexplained aggression predict GOLD CHANGE?")
    print("-" * 50)

    # Calculate gold change for next minute
    rows = []
    for game_id in analysis_df['game_id'].unique():
        game_df = analysis_df[analysis_df['game_id'] == game_id].sort_values('minute')

        for i in range(len(game_df) - 1):
            current = game_df.iloc[i]
            next_row = game_df.iloc[i + 1]

            gold_change = next_row['gold_diff'] - current['gold_diff']

            rows.append({
                'unexplained_aggression': current['unexplained_aggression'],
                'gold_diff': current['gold_diff'],
                'gold_change_next': gold_change,
                'minute': current['minute']
            })

    change_df = pd.DataFrame(rows)

    X_change = change_df[['unexplained_aggression', 'gold_diff']].values
    y_change = change_df['gold_change_next'].values

    X_change_scaled = scaler.fit_transform(X_change)
    model_change = LinearRegression()
    model_change.fit(X_change_scaled, y_change)

    print(f"   Unexplained aggression -> gold change: {model_change.coef_[0]:+.2f}")
    print(f"   Current gold -> gold change:          {model_change.coef_[1]:+.2f}")

    if model_change.coef_[0] > 10:
        print("   -> Being more aggressive than expected INCREASES gold gains!")
    elif model_change.coef_[0] < -10:
        print("   -> Being more aggressive than expected DECREASES gold (risky!)")
    else:
        print("   -> Unexplained aggression has minimal effect on gold swings")

    # Step 5: By game phase
    print("\n" + "-" * 50)
    print("Step 5: Unexplained aggression effect BY PHASE")
    print("-" * 50)

    for phase_name, min_start, min_end in [('Early (5-15)', 5, 15), ('Mid (15-25)', 15, 25), ('Late (25+)', 25, 40)]:
        phase_df = change_df[(change_df['minute'] >= min_start) & (change_df['minute'] < min_end)]
        if len(phase_df) < 100:
            continue

        X_phase = phase_df[['unexplained_aggression']].values
        y_phase = phase_df['gold_change_next'].values

        X_phase_scaled = scaler.fit_transform(X_phase)
        model_phase = LinearRegression()
        model_phase.fit(X_phase_scaled, y_phase)

        effect = model_phase.coef_[0]
        interpretation = "helps" if effect > 10 else ("hurts" if effect < -10 else "neutral")
        print(f"   {phase_name}: {effect:+.1f} gold/min ({interpretation})")

    # Summary
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print("\n'Unexplained aggression' = being more aggressive than your gold would suggest")
    print("\nThis measures STRATEGIC POSITIONING CHOICES beyond just 'we're ahead so we push'")

    unexp_win_coef = model_win.coef_[0][0]
    unexp_gold_coef = model_change.coef_[0]

    if unexp_win_coef > 0.1 and unexp_gold_coef > 10:
        print("\n-> FINDING: Strategic aggression (beyond gold) HELPS teams win and gain gold")
        print("   This suggests good teams make positioning choices that create advantages")
    elif unexp_win_coef < -0.1 or unexp_gold_coef < -10:
        print("\n-> FINDING: Over-aggression relative to gold lead is PUNISHED")
        print("   Teams should match their aggression to their actual advantage")
    else:
        print("\n-> FINDING: Unexplained aggression has mixed/neutral effects")
        print("   Positioning mostly reflects game state rather than causing it")

    # Save
    analysis_df.to_csv('analysis_unexplained_aggression_data.csv', index=False)
    print("\nData saved to analysis_unexplained_aggression_data.csv")


if __name__ == '__main__':
    main()
