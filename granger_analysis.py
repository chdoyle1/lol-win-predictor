"""
Granger Causality Analysis:
Does aggression at time T predict gold difference at T+1?
Or does gold difference at T predict aggression at T+1?
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')


def analyze_single_game(game_df, maxlag=3):
    """Run Granger causality tests for a single game."""

    # Need enough data points
    if len(game_df) < maxlag + 5:
        return None

    # Normalize the series for comparison
    gold = game_df['gold_diff'].values
    aggression = game_df['aggression_diff'].values

    # Standardize
    if gold.std() > 0:
        gold = (gold - gold.mean()) / gold.std()
    if aggression.std() > 0:
        aggression = (aggression - aggression.mean()) / aggression.std()

    data = pd.DataFrame({'gold': gold, 'aggression': aggression})

    results = {}

    try:
        # Test: Does aggression Granger-cause gold?
        # (Can past aggression help predict gold beyond past gold alone?)
        test1 = grangercausalitytests(data[['gold', 'aggression']], maxlag=maxlag, verbose=False)
        # Get p-value for best lag
        pvals1 = [test1[lag][0]['ssr_ftest'][1] for lag in range(1, maxlag+1)]
        results['aggression_causes_gold'] = min(pvals1)
        results['agg_to_gold_best_lag'] = pvals1.index(min(pvals1)) + 1

        # Test: Does gold Granger-cause aggression?
        test2 = grangercausalitytests(data[['aggression', 'gold']], maxlag=maxlag, verbose=False)
        pvals2 = [test2[lag][0]['ssr_ftest'][1] for lag in range(1, maxlag+1)]
        results['gold_causes_aggression'] = min(pvals2)
        results['gold_to_agg_best_lag'] = pvals2.index(min(pvals2)) + 1

    except Exception as e:
        return None

    return results


def main():
    # Load time series data
    df = pd.read_csv('game_timeseries.csv')
    print(f"Loaded {len(df)} data points from {df['game_id'].nunique()} games\n")

    # Analyze each game
    game_results = []
    for game_id in df['game_id'].unique():
        game_df = df[df['game_id'] == game_id].sort_values('minute')
        result = analyze_single_game(game_df)
        if result:
            result['game_id'] = game_id
            result['winner'] = game_df['winner'].iloc[0]
            game_results.append(result)

    print(f"Successfully analyzed {len(game_results)} games\n")

    # Aggregate results
    results_df = pd.DataFrame(game_results)

    # Count significant results (p < 0.05)
    agg_causes_gold = (results_df['aggression_causes_gold'] < 0.05).sum()
    gold_causes_agg = (results_df['gold_causes_aggression'] < 0.05).sum()
    total = len(results_df)

    print("=" * 60)
    print("GRANGER CAUSALITY RESULTS")
    print("=" * 60)

    print(f"\n1. Does AGGRESSION Granger-cause GOLD?")
    print(f"   Significant in {agg_causes_gold}/{total} games ({100*agg_causes_gold/total:.1f}%)")
    print(f"   Mean p-value: {results_df['aggression_causes_gold'].mean():.4f}")
    print(f"   Median p-value: {results_df['aggression_causes_gold'].median():.4f}")

    print(f"\n2. Does GOLD Granger-cause AGGRESSION?")
    print(f"   Significant in {gold_causes_agg}/{total} games ({100*gold_causes_agg/total:.1f}%)")
    print(f"   Mean p-value: {results_df['gold_causes_aggression'].mean():.4f}")
    print(f"   Median p-value: {results_df['gold_causes_aggression'].median():.4f}")

    # Interpretation
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)

    if agg_causes_gold > gold_causes_agg:
        print("\n-> Aggression appears to LEAD gold changes more than gold leads aggression.")
        print("   This suggests positioning has some causal effect on generating advantages.")
    elif gold_causes_agg > agg_causes_gold:
        print("\n-> Gold appears to LEAD aggression changes more than aggression leads gold.")
        print("   This suggests aggression is mostly a CONSEQUENCE of having gold leads.")
    else:
        print("\n-> Bidirectional relationship detected.")
        print("   Gold and aggression appear to mutually influence each other.")

    # Check by winner
    print("\n" + "=" * 60)
    print("BREAKDOWN BY GAME OUTCOME")
    print("=" * 60)

    for winner_val, winner_name in [(1, 'Blue wins'), (0, 'Red wins')]:
        subset = results_df[results_df['winner'] == winner_val]
        if len(subset) > 0:
            agg_sig = (subset['aggression_causes_gold'] < 0.05).sum()
            gold_sig = (subset['gold_causes_aggression'] < 0.05).sum()
            print(f"\n{winner_name} ({len(subset)} games):")
            print(f"   Aggression -> Gold significant: {agg_sig}/{len(subset)} ({100*agg_sig/len(subset):.1f}%)")
            print(f"   Gold -> Aggression significant: {gold_sig}/{len(subset)} ({100*gold_sig/len(subset):.1f}%)")

    # Best lags
    print("\n" + "=" * 60)
    print("TIMING ANALYSIS (Lag Structure)")
    print("=" * 60)

    print(f"\nMost common lag for Aggression -> Gold: {results_df['agg_to_gold_best_lag'].mode().values[0]} minutes")
    print(f"Most common lag for Gold -> Aggression: {results_df['gold_to_agg_best_lag'].mode().values[0]} minutes")

    # Save detailed results
    results_df.to_csv('granger_results.csv', index=False)
    print("\nDetailed results saved to granger_results.csv")


if __name__ == '__main__':
    main()
