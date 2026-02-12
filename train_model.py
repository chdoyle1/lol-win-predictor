import json
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

def main():
    # Load features
    features_path = os.path.join(os.path.dirname(__file__), 'game_features.json')

    if not os.path.exists(features_path):
        print("Run extract_features.py first!")
        return

    with open(features_path, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} games\n")

    # Prepare X and y
    feature_names = [k for k in data[0].keys() if k != 'winner']
    X = np.array([[d[f] for f in feature_names] for d in data])
    y = np.array([d['winner'] for d in data])

    print(f"Features: {feature_names}")
    print(f"Blue wins: {sum(y)}, Red wins: {len(y) - sum(y)}\n")

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)

    # Cross-validation (5-fold)
    scores = cross_val_score(model, X_scaled, y, cv=5)
    print(f"Cross-validation accuracy: {scores.mean():.2%} (+/- {scores.std()*2:.2%})")

    # Train on all data to get feature importance
    model.fit(X_scaled, y)

    print("\n=== Feature Importance ===")
    importances = list(zip(feature_names, model.feature_importances_))
    importances.sort(key=lambda x: x[1], reverse=True)

    for name, importance in importances:
        bar = '#' * int(importance * 50)
        print(f"{name:20} {importance:.3f} {bar}")

    # Interpretation
    print("\n=== Insights ===")
    top_feature = importances[0][0]
    print(f"Most predictive feature: {top_feature}")

    if 'aggression' in top_feature:
        print("-> Teams that push into enemy territory tend to win more")
    elif 'spread' in top_feature:
        print("-> Team coordination (grouping) correlates with winning")
    elif 'river' in top_feature:
        print("-> River/objective control is key to winning")
    elif 'jungle' in top_feature:
        print("-> Invading enemy jungle correlates with winning")


if __name__ == '__main__':
    main()
