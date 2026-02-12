"""
Analysis 1: Time-Slice Win Prediction
Does aggression at different game phases predict wins differently?
Early game aggression should be more "causal" than late game.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


def main():
    df = pd.read_csv('game_timeseries.csv')
    print(f"Loaded {len(df)} data points from {df['game_id'].nunique()} games\n")

    # Define time slices
    slices = [
        ('Early (0-10 min)', 0, 10),
        ('Mid (10-20 min)', 10, 20),
        ('Late (20-30 min)', 20, 30),
        ('Very Late (30+ min)', 30, 60)
    ]

    print("=" * 70)
    print("TIME-SLICE WIN PREDICTION")
    print("=" * 70)
    print("\nQuestion: Does aggression at different game phases predict wins?")
    print("Hypothesis: Early aggression is more 'causal', late is more 'symptomatic'\n")

    results = []

    for slice_name, min_start, min_end in slices:
        # Filter to this time slice
        slice_df = df[(df['minute'] >= min_start) & (df['minute'] < min_end)]

        # Aggregate per game
        game_agg = slice_df.groupby('game_id').agg({
            'blue_aggression': 'mean',
            'red_aggression': 'mean',
            'aggression_diff': 'mean',
            'gold_diff': 'mean',
            'winner': 'first'
        }).dropna()

        if len(game_agg) < 30:
            print(f"{slice_name}: Insufficient data ({len(game_agg)} games)")
            continue

        # Features: just aggression (not gold - we want to see if aggression alone predicts)
        X_agg_only = game_agg[['aggression_diff']].values
        # Features: aggression + gold
        X_with_gold = game_agg[['aggression_diff', 'gold_diff']].values
        y = game_agg['winner'].values

        scaler = StandardScaler()

        # Model 1: Aggression only
        X_scaled = scaler.fit_transform(X_agg_only)
        model_agg = LogisticRegression(max_iter=1000)
        scores_agg = cross_val_score(model_agg, X_scaled, y, cv=5)

        # Model 2: Aggression + Gold
        X_scaled2 = scaler.fit_transform(X_with_gold)
        model_both = LogisticRegression(max_iter=1000)
        scores_both = cross_val_score(model_both, X_scaled2, y, cv=5)

        # Model 3: Gold only (baseline)
        X_gold = game_agg[['gold_diff']].values
        X_scaled3 = scaler.fit_transform(X_gold)
        model_gold = LogisticRegression(max_iter=1000)
        scores_gold = cross_val_score(model_gold, X_scaled3, y, cv=5)

        # Get coefficient for aggression when controlling for gold
        model_both.fit(X_scaled2, y)
        agg_coef = model_both.coef_[0][0]
        gold_coef = model_both.coef_[0][1]

        print(f"\n{slice_name} ({len(game_agg)} games):")
        print(f"  Aggression-only accuracy:  {scores_agg.mean():.1%} (+/- {scores_agg.std()*2:.1%})")
        print(f"  Gold-only accuracy:        {scores_gold.mean():.1%} (+/- {scores_gold.std()*2:.1%})")
        print(f"  Aggression+Gold accuracy:  {scores_both.mean():.1%} (+/- {scores_both.std()*2:.1%})")
        print(f"  ---")
        print(f"  Aggression coefficient (controlled): {agg_coef:+.3f}")
        print(f"  Gold coefficient:                    {gold_coef:+.3f}")

        # Interpretation
        added_value = scores_both.mean() - scores_gold.mean()
        print(f"  Added value of aggression: {added_value:+.1%}")

        results.append({
            'slice': slice_name,
            'n_games': len(game_agg),
            'acc_aggression_only': scores_agg.mean(),
            'acc_gold_only': scores_gold.mean(),
            'acc_both': scores_both.mean(),
            'agg_coef_controlled': agg_coef,
            'gold_coef': gold_coef,
            'added_value': added_value
        })

    # Summary
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if results:
        early = next((r for r in results if 'Early' in r['slice']), None)
        late = next((r for r in results if 'Late' in r['slice'] and 'Very' not in r['slice']), None)

        if early and late:
            print(f"\nEarly game aggression coefficient: {early['agg_coef_controlled']:+.3f}")
            print(f"Late game aggression coefficient:  {late['agg_coef_controlled']:+.3f}")

            if abs(early['agg_coef_controlled']) > abs(late['agg_coef_controlled']):
                print("\n-> Early aggression has LARGER effect than late aggression!")
                print("   This supports the hypothesis that early positioning is more causal.")
            else:
                print("\n-> Late aggression has larger effect than early aggression.")
                print("   This suggests positioning matters more when stakes are higher.")

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('analysis_timeslice_results.csv', index=False)
    print("\nResults saved to analysis_timeslice_results.csv")


if __name__ == '__main__':
    main()
