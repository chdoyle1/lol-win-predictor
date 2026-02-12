"""
Objective Analysis: Does positioning predict objective control, controlling for gold?
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    # Load objectives data
    df = pd.read_csv('objectives.csv')
    print(f"Loaded {len(df)} objectives from {df['game_id'].nunique()} games\n")

    # Filter to major objectives only
    major = df[df['objective_type'].isin(['dragon', 'baron', 'riftHerald'])]
    print(f"Major objectives (dragon/baron/herald): {len(major)}\n")

    # Create binary outcome: did blue team secure it?
    major = major.copy()
    major['blue_secured'] = (major['secured_by'] == 'blue').astype(int)

    print("="*60)
    print("RAW CORRELATIONS")
    print("="*60)

    # Position advantage
    pos_adv = major[major['position_advantage'] != 0]
    pos_correct = (
        ((pos_adv['position_advantage'] > 0) & (pos_adv['blue_secured'] == 1)) |
        ((pos_adv['position_advantage'] < 0) & (pos_adv['blue_secured'] == 0))
    ).sum()
    print(f"\nPosition advantage predicts objective: {pos_correct}/{len(pos_adv)} ({100*pos_correct/len(pos_adv):.1f}%)")

    # Gold advantage
    gold_adv = major[abs(major['gold_diff']) > 500]
    gold_correct = (
        ((gold_adv['gold_diff'] > 500) & (gold_adv['blue_secured'] == 1)) |
        ((gold_adv['gold_diff'] < -500) & (gold_adv['blue_secured'] == 0))
    ).sum()
    print(f"Gold advantage predicts objective: {gold_correct}/{len(gold_adv)} ({100*gold_correct/len(gold_adv):.1f}%)")

    print("\n" + "="*60)
    print("LOGISTIC REGRESSION: CONTROLLING FOR GOLD")
    print("="*60)

    # Prepare features
    features = ['gold_diff', 'position_advantage', 'blue_near_pit', 'red_near_pit', 'aggression_diff']

    X = major[features].fillna(0)
    y = major['blue_secured']

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit logistic regression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)

    print("\nCoefficients (standardized):")
    print("-" * 40)

    coefs = list(zip(features, model.coef_[0]))
    coefs.sort(key=lambda x: abs(x[1]), reverse=True)

    for name, coef in coefs:
        direction = "+" if coef > 0 else "-"
        bar = "#" * int(abs(coef) * 10)
        print(f"  {name:20} {coef:+.3f} {bar}")

    # Interpretation
    print("\n" + "="*60)
    print("INTERPRETATION")
    print("="*60)

    # Find position coefficient
    gold_coef = dict(coefs)['gold_diff']
    pos_coef = dict(coefs)['position_advantage']

    print(f"\nGold diff coefficient: {gold_coef:.3f}")
    print(f"Position advantage coefficient: {pos_coef:.3f}")

    if abs(pos_coef) > 0.1 and abs(pos_coef) > abs(gold_coef) * 0.3:
        print("\n-> Position advantage has MEANINGFUL effect beyond gold!")
        print("   Teams with better positioning win objectives more often,")
        print("   even when controlling for gold difference.")
    elif abs(pos_coef) < 0.1:
        print("\n-> Position advantage has MINIMAL effect after controlling for gold.")
        print("   Objective outcomes are mostly determined by which team is ahead.")
    else:
        print("\n-> Both gold and position matter, but gold dominates.")

    # Breakdown by objective type
    print("\n" + "="*60)
    print("BREAKDOWN BY OBJECTIVE TYPE")
    print("="*60)

    for obj_type in ['dragon', 'baron', 'riftHerald']:
        subset = major[major['objective_type'] == obj_type]
        if len(subset) < 20:
            continue

        X_sub = subset[features].fillna(0)
        y_sub = subset['blue_secured']

        X_sub_scaled = scaler.fit_transform(X_sub)
        model_sub = LogisticRegression(max_iter=1000)
        model_sub.fit(X_sub_scaled, y_sub)

        pos_coef = model_sub.coef_[0][features.index('position_advantage')]
        gold_coef = model_sub.coef_[0][features.index('gold_diff')]

        print(f"\n{obj_type.upper()} (n={len(subset)}):")
        print(f"  Gold coefficient: {gold_coef:+.3f}")
        print(f"  Position coefficient: {pos_coef:+.3f}")

        if abs(pos_coef) > abs(gold_coef):
            print(f"  -> Position matters MORE than gold for {obj_type}!")
        else:
            print(f"  -> Gold matters more than position for {obj_type}")


if __name__ == '__main__':
    main()
