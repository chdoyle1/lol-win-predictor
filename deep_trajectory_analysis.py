"""
Deep Trajectory Analysis - Let the Data Speak
==============================================
Instead of hand-crafted features, let ML discover patterns in:
1. Raw position sequences (how teams approach objectives)
2. Clustering to find natural movement archetypes
3. What distinguishes winning vs losing approaches

This goes beyond "position coefficient at 20s" to find the underlying patterns.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import json, glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Constants
DRAGON_PIT = (9866, 4414)
BARON_PIT = (5007, 10471)
CONTEST_RADIUS = 2000
CONTEST_TIME = 15000

def dist(x, y, pit):
    return ((x - pit[0])**2 + (y - pit[1])**2) ** 0.5

def get_pit(obj_type):
    if obj_type in ['baron', 'atakhan', 'herald']:
        return BARON_PIT
    return DRAGON_PIT

# Time windows for trajectory (in seconds before objective)
TRAJECTORY_TIMES = [120, 90, 60, 45, 30, 25, 20, 15, 10, 5]

print("="*70)
print("DEEP TRAJECTORY ANALYSIS")
print("="*70)
print("\nLoading contested objectives with full trajectories...", flush=True)

files = glob.glob('lck_livestats/*_riot.jsonl') + glob.glob('../game/*_riot.jsonl')
print(f'Processing {len(files)} files...', flush=True)

all_trajectories = []

for fi, fp in enumerate(files):
    if (fi+1) % 50 == 0:
        print(f'  {fi+1}/{len(files)}...', flush=True)

    states = {}
    objectives = []
    kills = []
    winner = None

    with open(fp, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                e = json.loads(line)
            except:
                continue

            schema = e.get('rfc461Schema', '')
            gt = e.get('gameTime', 0)

            if schema == 'stats_update':
                ps = e.get('participants', [])
                blue_gold, red_gold = 0, 0
                blue_pos, red_pos = [], []

                for p in ps:
                    pid = p.get('participantID', 0)
                    gs = p.get('goldStats', {})
                    g = sum(gs.values()) if gs else p.get('currentGold', 0)
                    pos = p.get('position', {})
                    x, z = pos.get('x', 0), pos.get('z', 0)

                    if 1 <= pid <= 5:
                        blue_gold += g
                        blue_pos.append((x, z))
                    elif 6 <= pid <= 10:
                        red_gold += g
                        red_pos.append((x, z))

                if blue_pos and red_pos:
                    states[gt] = {
                        'gold_diff': blue_gold - red_gold,
                        'blue_pos': blue_pos,
                        'red_pos': red_pos
                    }

            if schema == 'epic_monster_kill':
                mt = e.get('monsterType', '').lower()
                obj_type = None
                if 'baron' in mt:
                    obj_type = 'baron'
                elif 'atakhan' in mt:
                    obj_type = 'atakhan'
                elif 'dragon' in mt:
                    obj_type = 'dragon_late' if gt >= 20*60*1000 else 'dragon_early'
                elif 'herald' in mt:
                    obj_type = 'herald'

                if obj_type:
                    objectives.append({
                        'type': obj_type,
                        'time': gt,
                        'blue_took': e.get('killerTeamID') == 100,
                        'pit': get_pit(obj_type)
                    })

            if schema == 'champion_kill':
                pos = e.get('position', {})
                kills.append({
                    'time': gt,
                    'x': pos.get('x', 0),
                    'y': pos.get('z', 0)
                })

            if schema == 'game_end':
                winner = 'blue' if e.get('winningTeam') == 100 else 'red'

    # Process contested objectives
    for obj in objectives:
        pit = obj['pit']

        # Check if contested
        contested = False
        for kill in kills:
            time_diff = kill['time'] - obj['time']
            if -CONTEST_TIME <= time_diff <= CONTEST_TIME:
                if dist(kill['x'], kill['y'], pit) <= CONTEST_RADIUS:
                    contested = True
                    break

        if not contested:
            continue

        # Only high-stakes objectives
        if obj['type'] not in ['baron', 'dragon_late']:
            continue

        # Build full trajectory for BOTH teams
        trajectory = {
            'type': obj['type'],
            'blue_took': 1 if obj['blue_took'] else 0,
            'taker_won_game': 1 if (obj['blue_took'] and winner == 'blue') or (not obj['blue_took'] and winner == 'red') else 0
        }

        valid = True
        for t in TRAJECTORY_TIMES:
            target = obj['time'] - t * 1000
            if target < 0 or not states:
                valid = False
                break

            closest = min(states.keys(), key=lambda x: abs(x - target))
            if abs(closest - target) > 15000:
                valid = False
                break

            s = states[closest]

            # Raw positions: distances of each player to pit
            blue_dists = sorted([dist(x, y, pit) for x, y in s['blue_pos']])
            red_dists = sorted([dist(x, y, pit) for x, y in s['red_pos']])

            # Store sorted distances (closest to farthest)
            for i, d in enumerate(blue_dists):
                trajectory[f'blue_p{i}_dist_{t}'] = d
            for i, d in enumerate(red_dists):
                trajectory[f'red_p{i}_dist_{t}'] = d

            # Also store aggregate stats
            trajectory[f'blue_closest_{t}'] = min(blue_dists)
            trajectory[f'red_closest_{t}'] = min(red_dists)
            trajectory[f'blue_avg_dist_{t}'] = np.mean(blue_dists)
            trajectory[f'red_avg_dist_{t}'] = np.mean(red_dists)
            trajectory[f'blue_spread_{t}'] = np.std(blue_dists)
            trajectory[f'red_spread_{t}'] = np.std(red_dists)
            trajectory[f'gold_diff_{t}'] = s['gold_diff']

            # Count players within various radii
            for radius in [1500, 3000, 5000]:
                trajectory[f'blue_within_{radius}_{t}'] = sum(1 for d in blue_dists if d < radius)
                trajectory[f'red_within_{radius}_{t}'] = sum(1 for d in red_dists if d < radius)

        if valid:
            all_trajectories.append(trajectory)

print(f'\nCollected {len(all_trajectories)} contested high-stakes trajectories')
df = pd.DataFrame(all_trajectories)
print(f"Baron: {len(df[df['type']=='baron'])}, Dragon Late: {len(df[df['type']=='dragon_late'])}")

# ============================================================================
# ANALYSIS 1: Cluster the approach patterns
# ============================================================================
print('\n' + '='*70)
print('ANALYSIS 1: Discovering Natural Movement Archetypes')
print('='*70)

# Build feature matrix from the TAKER's trajectory
# (normalize so we're looking at the team that took it, regardless of side)
def get_taker_features(row):
    """Extract taker's approach trajectory."""
    features = []
    for t in TRAJECTORY_TIMES:
        if row['blue_took']:
            features.extend([
                row.get(f'blue_closest_{t}', np.nan),
                row.get(f'blue_avg_dist_{t}', np.nan),
                row.get(f'blue_spread_{t}', np.nan),
                row.get(f'blue_within_3000_{t}', np.nan),
            ])
        else:
            features.extend([
                row.get(f'red_closest_{t}', np.nan),
                row.get(f'red_avg_dist_{t}', np.nan),
                row.get(f'red_spread_{t}', np.nan),
                row.get(f'red_within_3000_{t}', np.nan),
            ])
    return features

def get_defender_features(row):
    """Extract defender's approach trajectory."""
    features = []
    for t in TRAJECTORY_TIMES:
        if row['blue_took']:
            features.extend([
                row.get(f'red_closest_{t}', np.nan),
                row.get(f'red_avg_dist_{t}', np.nan),
                row.get(f'red_spread_{t}', np.nan),
                row.get(f'red_within_3000_{t}', np.nan),
            ])
        else:
            features.extend([
                row.get(f'blue_closest_{t}', np.nan),
                row.get(f'blue_avg_dist_{t}', np.nan),
                row.get(f'blue_spread_{t}', np.nan),
                row.get(f'blue_within_3000_{t}', np.nan),
            ])
    return features

# Build matrices
taker_features = np.array([get_taker_features(row) for _, row in df.iterrows()])
defender_features = np.array([get_defender_features(row) for _, row in df.iterrows()])

# Combined: taker and defender trajectories together
combined_features = np.hstack([taker_features, defender_features])

# Add gold trajectory
gold_features = np.array([[row.get(f'gold_diff_{t}', 0) * (1 if row['blue_took'] else -1)
                           for t in TRAJECTORY_TIMES] for _, row in df.iterrows()])

all_features = np.hstack([combined_features, gold_features])

# Remove rows with NaN
valid_mask = ~np.isnan(all_features).any(axis=1)
all_features_clean = all_features[valid_mask]
df_clean = df[valid_mask].reset_index(drop=True)

print(f"Valid trajectories after cleaning: {len(df_clean)}")

# Scale features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(all_features_clean)

# Cluster using KMeans
print("\nClustering approach patterns...")
n_clusters = 5
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
clusters = kmeans.fit_predict(features_scaled)
df_clean['cluster'] = clusters

# Analyze clusters
print(f"\nCluster Analysis ({n_clusters} clusters):")
print("-" * 50)
for c in range(n_clusters):
    subset = df_clean[df_clean['cluster'] == c]
    n = len(subset)
    take_rate = subset['blue_took'].mean() if 'blue_took' in subset.columns else 0

    # What distinguishes this cluster?
    cluster_mask = clusters == c
    cluster_features = all_features_clean[cluster_mask]
    other_features = all_features_clean[~cluster_mask]

    # Get taker's avg distance at key times
    # Features are: closest, avg_dist, spread, within_3000 for each time
    # Times: 120, 90, 60, 45, 30, 25, 20, 15, 10, 5
    taker_dist_20 = cluster_features[:, 6*4 + 1].mean()  # 20s is index 6, avg_dist is offset 1
    taker_dist_60 = cluster_features[:, 2*4 + 1].mean()  # 60s is index 2
    defender_dist_20 = cluster_features[:, 10*4 + 6*4 + 1].mean()  # defender starts at 10*4

    print(f"\nCluster {c}: n={n} ({n/len(df_clean)*100:.1f}%)")
    print(f"  Taker avg dist at 60s: {taker_dist_60:.0f}")
    print(f"  Taker avg dist at 20s: {taker_dist_20:.0f}")
    print(f"  Defender avg dist at 20s: {defender_dist_20:.0f}")

# ============================================================================
# ANALYSIS 2: What patterns predict winning the game (not just the objective)?
# ============================================================================
print('\n' + '='*70)
print('ANALYSIS 2: Which Approach Patterns Lead to GAME Wins?')
print('='*70)

# Train classifier to predict game win from trajectory
y_game_win = df_clean['taker_won_game'].values

rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
scores = cross_val_score(rf, features_scaled, y_game_win, cv=5)
print(f"\nPredicting game win from trajectory: {scores.mean():.1%} (+/- {scores.std()*2:.1%})")

# Fit and get feature importance
rf.fit(features_scaled, y_game_win)

# Map feature indices to names
feature_names = []
for prefix in ['taker', 'defender']:
    for t in TRAJECTORY_TIMES:
        feature_names.extend([f'{prefix}_closest_{t}', f'{prefix}_avg_{t}',
                             f'{prefix}_spread_{t}', f'{prefix}_within3k_{t}'])
for t in TRAJECTORY_TIMES:
    feature_names.append(f'gold_{t}')

print("\nTop 15 features predicting GAME win:")
importances = list(zip(feature_names, rf.feature_importances_))
importances.sort(key=lambda x: -x[1])
for name, imp in importances[:15]:
    print(f"  {name}: {imp:.3f}")

# ============================================================================
# ANALYSIS 3: Dimensionality Reduction - Visualize the Pattern Space
# ============================================================================
print('\n' + '='*70)
print('ANALYSIS 3: Visualizing Trajectory Space')
print('='*70)

# PCA
pca = PCA(n_components=2)
pca_coords = pca.fit_transform(features_scaled)
print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.1%}")

# t-SNE for better visualization
print("Running t-SNE (this may take a moment)...", flush=True)
tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(df_clean)-1))
tsne_coords = tsne.fit_transform(features_scaled)

# Plot
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# PCA colored by cluster
ax = axes[0, 0]
scatter = ax.scatter(pca_coords[:, 0], pca_coords[:, 1], c=clusters, cmap='tab10', alpha=0.7)
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_title('PCA: Colored by Cluster')
plt.colorbar(scatter, ax=ax)

# PCA colored by game outcome
ax = axes[0, 1]
colors = ['red' if w == 0 else 'green' for w in df_clean['taker_won_game']]
ax.scatter(pca_coords[:, 0], pca_coords[:, 1], c=colors, alpha=0.7)
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_title('PCA: Green=Taker Won Game, Red=Taker Lost')

# t-SNE colored by cluster
ax = axes[1, 0]
scatter = ax.scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=clusters, cmap='tab10', alpha=0.7)
ax.set_xlabel('t-SNE 1')
ax.set_ylabel('t-SNE 2')
ax.set_title('t-SNE: Colored by Cluster')
plt.colorbar(scatter, ax=ax)

# t-SNE colored by objective type
ax = axes[1, 1]
colors = ['purple' if t == 'baron' else 'orange' for t in df_clean['type']]
ax.scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=colors, alpha=0.7)
ax.set_xlabel('t-SNE 1')
ax.set_ylabel('t-SNE 2')
ax.set_title('t-SNE: Purple=Baron, Orange=Dragon')

plt.tight_layout()
plt.savefig('trajectory_space.png', dpi=150)
plt.close()
print("Saved: trajectory_space.png")

# ============================================================================
# ANALYSIS 4: Find the "Winning" Trajectory Pattern
# ============================================================================
print('\n' + '='*70)
print('ANALYSIS 4: What Does a Winning Approach Look Like?')
print('='*70)

# Split by game outcome
winners = df_clean[df_clean['taker_won_game'] == 1]
losers = df_clean[df_clean['taker_won_game'] == 0]

print(f"\nObjective takers who WON the game: {len(winners)}")
print(f"Objective takers who LOST the game: {len(losers)}")

# Compare trajectories
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Taker's approach distance over time
ax = axes[0, 0]
win_taker_dists = []
lose_taker_dists = []
for t in TRAJECTORY_TIMES:
    col = f'blue_avg_dist_{t}'  # We'll compute taker-normalized version
    win_vals = []
    lose_vals = []
    for _, row in winners.iterrows():
        if row['blue_took']:
            win_vals.append(row.get(f'blue_avg_dist_{t}', np.nan))
        else:
            win_vals.append(row.get(f'red_avg_dist_{t}', np.nan))
    for _, row in losers.iterrows():
        if row['blue_took']:
            lose_vals.append(row.get(f'blue_avg_dist_{t}', np.nan))
        else:
            lose_vals.append(row.get(f'red_avg_dist_{t}', np.nan))
    win_taker_dists.append(np.nanmean(win_vals))
    lose_taker_dists.append(np.nanmean(lose_vals))

ax.plot(TRAJECTORY_TIMES, win_taker_dists, 'g-o', lw=2, ms=8, label='Taker won game')
ax.plot(TRAJECTORY_TIMES, lose_taker_dists, 'r-s', lw=2, ms=8, label='Taker lost game')
ax.set_xlabel('Seconds Before Objective')
ax.set_ylabel('Taker Avg Distance to Pit')
ax.set_title("Taker's Approach: Winners vs Losers")
ax.invert_xaxis()
ax.legend()
ax.grid(True, alpha=0.3)

# Defender's distance over time
ax = axes[0, 1]
win_def_dists = []
lose_def_dists = []
for t in TRAJECTORY_TIMES:
    win_vals = []
    lose_vals = []
    for _, row in winners.iterrows():
        if row['blue_took']:
            win_vals.append(row.get(f'red_avg_dist_{t}', np.nan))
        else:
            win_vals.append(row.get(f'blue_avg_dist_{t}', np.nan))
    for _, row in losers.iterrows():
        if row['blue_took']:
            lose_vals.append(row.get(f'red_avg_dist_{t}', np.nan))
        else:
            lose_vals.append(row.get(f'blue_avg_dist_{t}', np.nan))
    win_def_dists.append(np.nanmean(win_vals))
    lose_def_dists.append(np.nanmean(lose_vals))

ax.plot(TRAJECTORY_TIMES, win_def_dists, 'g-o', lw=2, ms=8, label='Defender (taker won)')
ax.plot(TRAJECTORY_TIMES, lose_def_dists, 'r-s', lw=2, ms=8, label='Defender (taker lost)')
ax.set_xlabel('Seconds Before Objective')
ax.set_ylabel('Defender Avg Distance to Pit')
ax.set_title("Defender's Position: When Taker Wins vs Loses")
ax.invert_xaxis()
ax.legend()
ax.grid(True, alpha=0.3)

# Spread comparison
ax = axes[1, 0]
win_spread = []
lose_spread = []
for t in TRAJECTORY_TIMES:
    win_vals = []
    lose_vals = []
    for _, row in winners.iterrows():
        if row['blue_took']:
            win_vals.append(row.get(f'blue_spread_{t}', np.nan))
        else:
            win_vals.append(row.get(f'red_spread_{t}', np.nan))
    for _, row in losers.iterrows():
        if row['blue_took']:
            lose_vals.append(row.get(f'blue_spread_{t}', np.nan))
        else:
            lose_vals.append(row.get(f'red_spread_{t}', np.nan))
    win_spread.append(np.nanmean(win_vals))
    lose_spread.append(np.nanmean(lose_vals))

ax.plot(TRAJECTORY_TIMES, win_spread, 'g-o', lw=2, ms=8, label='Taker won game')
ax.plot(TRAJECTORY_TIMES, lose_spread, 'r-s', lw=2, ms=8, label='Taker lost game')
ax.set_xlabel('Seconds Before Objective')
ax.set_ylabel('Taker Team Spread (std of distances)')
ax.set_title("Team Coordination: Winners vs Losers")
ax.invert_xaxis()
ax.legend()
ax.grid(True, alpha=0.3)

# Gold trajectory
ax = axes[1, 1]
win_gold = []
lose_gold = []
for t in TRAJECTORY_TIMES:
    win_vals = []
    lose_vals = []
    for _, row in winners.iterrows():
        g = row.get(f'gold_diff_{t}', 0)
        win_vals.append(g if row['blue_took'] else -g)
    for _, row in losers.iterrows():
        g = row.get(f'gold_diff_{t}', 0)
        lose_vals.append(g if row['blue_took'] else -g)
    win_gold.append(np.nanmean(win_vals))
    lose_gold.append(np.nanmean(lose_vals))

ax.plot(TRAJECTORY_TIMES, win_gold, 'g-o', lw=2, ms=8, label='Taker won game')
ax.plot(TRAJECTORY_TIMES, lose_gold, 'r-s', lw=2, ms=8, label='Taker lost game')
ax.axhline(0, color='gray', ls='--', alpha=0.5)
ax.set_xlabel('Seconds Before Objective')
ax.set_ylabel('Taker Gold Advantage')
ax.set_title("Gold Lead: Winners vs Losers")
ax.invert_xaxis()
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('winning_trajectory_patterns.png', dpi=150)
plt.close()
print("Saved: winning_trajectory_patterns.png")

# ============================================================================
# ANALYSIS 5: Learn a "Trajectory Quality" Score
# ============================================================================
print('\n' + '='*70)
print('ANALYSIS 5: Learning a Trajectory Quality Score')
print('='*70)

# Use logistic regression to learn what trajectory features predict game win
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=1000, C=0.1)
lr.fit(features_scaled, y_game_win)

# Get trajectory "quality" scores
quality_scores = lr.predict_proba(features_scaled)[:, 1]
df_clean['trajectory_quality'] = quality_scores

print("\nTrajectory Quality Score Distribution:")
print(f"  Winners mean: {df_clean[df_clean['taker_won_game']==1]['trajectory_quality'].mean():.3f}")
print(f"  Losers mean: {df_clean[df_clean['taker_won_game']==0]['trajectory_quality'].mean():.3f}")

# What are the coefficients telling us?
print("\nTop trajectory factors for game win (logistic regression):")
coef_importance = list(zip(feature_names, lr.coef_[0]))
coef_importance.sort(key=lambda x: -abs(x[1]))
for name, coef in coef_importance[:15]:
    direction = "+" if coef > 0 else "-"
    print(f"  {direction} {name}: {coef:.3f}")

# ============================================================================
# ANALYSIS 6: Cluster Quality - Which Movement Archetypes Win Games?
# ============================================================================
print('\n' + '='*70)
print('ANALYSIS 6: Which Movement Archetypes Win Games?')
print('='*70)

print("\nGame win rate by cluster:")
for c in range(n_clusters):
    subset = df_clean[df_clean['cluster'] == c]
    win_rate = subset['taker_won_game'].mean()
    n = len(subset)
    print(f"  Cluster {c}: {win_rate:.1%} win rate (n={n})")

# Save results
df_clean.to_csv('trajectory_analysis_data.csv', index=False)

print('\n' + '='*70)
print('COMPLETE!')
print('='*70)
print('\nOutput files:')
print('  - trajectory_space.png: PCA and t-SNE visualizations')
print('  - winning_trajectory_patterns.png: Winner vs loser approach patterns')
print('  - trajectory_analysis_data.csv: Full data with clusters and quality scores')
