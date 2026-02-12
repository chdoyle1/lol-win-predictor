"""
Analysis 4: Comeback Analysis
When teams are behind, does aggression help or hurt?
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    df = pd.read_csv('game_timeseries.csv')
    print(f"Loaded {len(df)} data points from {df['game_id'].nunique()} games\n")

    print("=" * 70)
    print("COMEBACK ANALYSIS")
    print("=" * 70)
    print("\nQuestion: When a team is BEHIND, does aggression help them come back?")
    print("Or does it make things worse?\n")

    # Define "behind" thresholds
    BEHIND_THRESHOLD = 2000  # 2k gold behind
    FAR_BEHIND_THRESHOLD = 5000  # 5k gold behind

    # Filter to mid-game (where comebacks happen)
    analysis_df = df[(df['minute'] >= 10) & (df['minute'] <= 30)].copy()

    print("-" * 50)
    print("1. Games where BLUE team is behind")
    print("-" * 50)

    # Blue team behind scenarios
    blue_behind = analysis_df[analysis_df['gold_diff'] < -BEHIND_THRESHOLD].copy()
    print(f"   Total minutes where blue is 2k+ behind: {len(blue_behind)}")

    # Group by game to see outcomes
    games_blue_behind = blue_behind.groupby('game_id').agg({
        'blue_aggression': 'mean',
        'gold_diff': 'mean',
        'winner': 'first'
    }).dropna()

    blue_comebacks = games_blue_behind[games_blue_behind['winner'] == 1]
    blue_losses = games_blue_behind[games_blue_behind['winner'] == 0]

    print(f"   Games where blue was behind: {len(games_blue_behind)}")
    print(f"   Blue came back to win: {len(blue_comebacks)} ({100*len(blue_comebacks)/len(games_blue_behind):.1f}%)")
    print(f"   Blue lost: {len(blue_losses)} ({100*len(blue_losses)/len(games_blue_behind):.1f}%)")

    if len(blue_comebacks) > 5 and len(blue_losses) > 5:
        avg_agg_comeback = blue_comebacks['blue_aggression'].mean()
        avg_agg_loss = blue_losses['blue_aggression'].mean()
        print(f"\n   Avg blue aggression in COMEBACK wins: {avg_agg_comeback:.4f}")
        print(f"   Avg blue aggression in losses:        {avg_agg_loss:.4f}")
        print(f"   Difference: {avg_agg_comeback - avg_agg_loss:+.4f}")

        if avg_agg_comeback > avg_agg_loss:
            print("   -> Teams that came back were MORE aggressive while behind!")
        else:
            print("   -> Teams that came back were LESS aggressive while behind")

    # Analysis: Predict comeback from aggression (while behind)
    print("\n" + "-" * 50)
    print("2. Does aggression WHILE BEHIND predict comeback?")
    print("-" * 50)

    if len(games_blue_behind) >= 20:
        X = games_blue_behind[['blue_aggression', 'gold_diff']].values
        y = games_blue_behind['winner'].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = LogisticRegression(max_iter=1000)
        model.fit(X_scaled, y)

        print(f"   Aggression coefficient (controlled for deficit): {model.coef_[0][0]:+.3f}")
        print(f"   Gold deficit coefficient:                        {model.coef_[0][1]:+.3f}")

        if model.coef_[0][0] > 0.1:
            print("\n   -> When behind, MORE aggression correlates with BETTER comeback odds!")
        elif model.coef_[0][0] < -0.1:
            print("\n   -> When behind, MORE aggression correlates with WORSE outcomes!")
        else:
            print("\n   -> Aggression has minimal effect on comeback probability")

    # Analysis: Far behind scenarios
    print("\n" + "-" * 50)
    print("3. FAR BEHIND analysis (5k+ gold deficit)")
    print("-" * 50)

    far_behind = analysis_df[analysis_df['gold_diff'] < -FAR_BEHIND_THRESHOLD]
    games_far_behind = far_behind.groupby('game_id').agg({
        'blue_aggression': 'mean',
        'winner': 'first'
    }).dropna()

    print(f"   Games where blue was 5k+ behind: {len(games_far_behind)}")
    comebacks_far = games_far_behind[games_far_behind['winner'] == 1]
    print(f"   Comeback rate: {100*len(comebacks_far)/len(games_far_behind):.1f}%")

    if len(comebacks_far) > 3:
        avg_agg_far_comeback = comebacks_far['blue_aggression'].mean()
        avg_agg_far_loss = games_far_behind[games_far_behind['winner'] == 0]['blue_aggression'].mean()
        print(f"   Aggression in far-behind comebacks: {avg_agg_far_comeback:.4f}")
        print(f"   Aggression in far-behind losses:    {avg_agg_far_loss:.4f}")

    # Minute-by-minute: does aggression when behind lead to closing the gap?
    print("\n" + "-" * 50)
    print("4. Does aggression when behind close the gold gap?")
    print("-" * 50)

    # Calculate gold change for teams that are behind
    rows = []
    for game_id in analysis_df['game_id'].unique():
        game_df = analysis_df[analysis_df['game_id'] == game_id].sort_values('minute')

        for i in range(len(game_df) - 1):
            current = game_df.iloc[i]
            next_row = game_df.iloc[i + 1]

            # Only when blue is behind
            if current['gold_diff'] >= -BEHIND_THRESHOLD:
                continue

            gold_change = next_row['gold_diff'] - current['gold_diff']  # Positive = blue gained relative

            rows.append({
                'blue_aggression': current['blue_aggression'],
                'gold_diff': current['gold_diff'],
                'gold_change': gold_change
            })

    if rows:
        behind_df = pd.DataFrame(rows)

        # Correlate aggression with gold change
        correlation = behind_df['blue_aggression'].corr(behind_df['gold_change'])
        print(f"   Correlation (aggression vs gold change when behind): {correlation:+.3f}")

        # Regression
        from sklearn.linear_model import LinearRegression
        X_behind = behind_df[['blue_aggression']].values
        y_change = behind_df['gold_change'].values

        model_change = LinearRegression()
        model_change.fit(X_behind, y_change)

        print(f"   Aggression effect on gold change: {model_change.coef_[0]:+.1f} gold per aggression unit")

        if model_change.coef_[0] > 50:
            print("\n   -> Aggression when behind HELPS close the gap!")
        elif model_change.coef_[0] < -50:
            print("\n   -> Aggression when behind makes the gap WORSE!")
        else:
            print("\n   -> Aggression has minimal effect on closing gold gap")

    # Summary
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print("\nThis analysis helps answer: 'Should losing teams play aggressive or passive?'")
    print("\nKey insight for coaches: If aggression when behind helps close gaps,")
    print("teams should be encouraged to take risks. If it hurts, play safe.")


if __name__ == '__main__':
    main()
