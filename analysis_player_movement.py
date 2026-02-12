"""
Analysis 7: Individual Player Movement Metrics
Quantify and rank players based on positioning quality.
"""

import pandas as pd
import numpy as np
import json
import os
import glob
from collections import defaultdict


# Map landmarks
DRAGON_PIT = (9866, 4414)
BARON_PIT = (5007, 10471)
MAP_CENTER = (7500, 7500)
BLUE_BASE = (1000, 1000)
RED_BASE = (14000, 14000)


def distance(p1, p2):
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2) ** 0.5


def extract_player_metrics(filepath):
    """Extract per-player positioning metrics from a game."""

    game_id = os.path.basename(filepath).split('_')[1]

    # Player data: {participant_id: {name, team, positions, ...}}
    players = defaultdict(lambda: {
        'name': None,
        'champion': None,
        'team': None,
        'positions': [],
        'gold_over_time': [],
        'kills': 0,
        'deaths': 0,
        'assists': 0
    })

    game_states = []
    winner = None
    game_duration = 0

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                event = json.loads(line)
            except:
                continue

            schema = event.get('rfc461Schema', '')
            game_time = event.get('gameTime', 0)

            if schema == 'game_end':
                winner = 1 if event.get('winningTeam') == 100 else 0
                game_duration = game_time / 60000  # minutes

            if schema == 'stats_update':
                participants = event.get('participants', [])
                team_gold = {'blue': 0, 'red': 0}

                for p in participants:
                    pid = p.get('participantID', 0)
                    if pid == 0:
                        continue

                    team = 'blue' if 1 <= pid <= 5 else 'red'
                    pos = p.get('position', {})
                    x, z = pos.get('x', 0), pos.get('z', 0)

                    players[pid]['name'] = p.get('playerName') or p.get('riotId', {}).get('displayName', f'Player{pid}')
                    players[pid]['champion'] = p.get('championName', 'Unknown')
                    players[pid]['team'] = team

                    # Track position with timestamp
                    players[pid]['positions'].append({
                        'x': x,
                        'y': z,
                        'time': game_time / 60000,  # minutes
                        'alive': p.get('alive', True)
                    })

                    # Gold
                    gold_stats = p.get('goldStats', {})
                    gold = sum(gold_stats.values()) if gold_stats else p.get('currentGold', 0)
                    players[pid]['gold_over_time'].append(gold)
                    team_gold[team] += gold

                game_states.append({
                    'time': game_time / 60000,
                    'blue_gold': team_gold['blue'],
                    'red_gold': team_gold['red'],
                    'gold_diff': team_gold['blue'] - team_gold['red']
                })

            # Track kills/deaths
            if schema == 'champion_kill':
                killer = event.get('killer', {})
                victim = event.get('victim', {})

                if isinstance(killer, dict):
                    killer_id = killer.get('participantID', 0)
                else:
                    killer_id = killer if isinstance(killer, int) else 0

                if isinstance(victim, dict):
                    victim_id = victim.get('participantID', 0)
                else:
                    victim_id = victim if isinstance(victim, int) else 0

                if killer_id in players:
                    players[killer_id]['kills'] += 1
                if victim_id in players:
                    players[victim_id]['deaths'] += 1

    if winner is None or game_duration < 15:
        return None

    # Calculate metrics for each player
    results = []

    for pid, player in players.items():
        if not player['positions'] or player['team'] is None:
            continue

        positions = player['positions']
        team = player['team']
        won = (team == 'blue' and winner == 1) or (team == 'red' and winner == 0)

        # Enemy base for aggression calculation
        enemy_base = RED_BASE if team == 'blue' else BLUE_BASE

        # Basic position stats
        xs = [p['x'] for p in positions if p.get('alive', True)]
        ys = [p['y'] for p in positions if p.get('alive', True)]

        if not xs:
            continue

        avg_x = np.mean(xs)
        avg_y = np.mean(ys)

        # 1. AGGRESSION: Average distance toward enemy base (normalized)
        if team == 'blue':
            aggression = (avg_x + avg_y) / 30000
        else:
            aggression = 1 - (avg_x + avg_y) / 30000

        # 2. MAP COVERAGE: How much of the map do they traverse?
        x_range = max(xs) - min(xs)
        y_range = max(ys) - min(ys)
        coverage = (x_range * y_range) / (15000 * 15000)  # Fraction of map

        # 3. POSITIONING CONSISTENCY: Standard deviation of positions
        position_std = np.std(xs) + np.std(ys)

        # 4. OBJECTIVE PROXIMITY: Time spent near dragon/baron pits
        time_near_dragon = sum(1 for p in positions if distance((p['x'], p['y']), DRAGON_PIT) < 3000)
        time_near_baron = sum(1 for p in positions if distance((p['x'], p['y']), BARON_PIT) < 3000)
        objective_focus = (time_near_dragon + time_near_baron) / len(positions)

        # 5. FORWARD POSITIONING: How often ahead of team average?
        forward_count = 0
        for i, p in enumerate(positions):
            # Compare to team's average at that time (simplified)
            if team == 'blue' and p['x'] + p['y'] > avg_x + avg_y:
                forward_count += 1
            elif team == 'red' and p['x'] + p['y'] < avg_x + avg_y:
                forward_count += 1
        forward_rate = forward_count / len(positions)

        # 6. SURVIVAL POSITIONING: Deaths per game (lower is better positioning)
        deaths = player['deaths']
        death_rate = deaths / max(1, game_duration / 10)  # Deaths per 10 min

        # 7. ROAMING: Position variance over time (higher = more roaming)
        if len(positions) > 10:
            position_changes = []
            for i in range(1, len(positions)):
                dx = positions[i]['x'] - positions[i-1]['x']
                dy = positions[i]['y'] - positions[i-1]['y']
                position_changes.append(np.sqrt(dx**2 + dy**2))
            roaming_score = np.mean(position_changes) if position_changes else 0
        else:
            roaming_score = 0

        results.append({
            'game_id': game_id,
            'player_name': player['name'],
            'champion': player['champion'],
            'team': team,
            'won': won,
            'game_duration': game_duration,

            # Metrics
            'aggression': round(aggression, 4),
            'map_coverage': round(coverage, 4),
            'position_variance': round(position_std, 1),
            'objective_focus': round(objective_focus, 4),
            'forward_rate': round(forward_rate, 4),
            'death_rate': round(death_rate, 2),
            'roaming_score': round(roaming_score, 1),

            # Raw stats for context
            'kills': player['kills'],
            'deaths': deaths,
            'assists': player['assists'],
            'avg_x': round(avg_x, 0),
            'avg_y': round(avg_y, 0)
        })

    return results


def main():
    print("=" * 70)
    print("INDIVIDUAL PLAYER MOVEMENT ANALYSIS")
    print("=" * 70)
    print("\nExtracting per-player positioning metrics...\n")

    # Get all game files
    base_dir = os.path.dirname(__file__)
    game_folders = [
        os.path.join(base_dir, '..', 'game'),
        os.path.join(base_dir, 'lck_livestats')
    ]

    files = []
    for folder in game_folders:
        if os.path.exists(folder):
            files.extend(glob.glob(os.path.join(folder, '*_riot.jsonl')))

    print(f"Processing {len(files)} game files...")

    all_players = []
    for i, f in enumerate(files):
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(files)}...")
        results = extract_player_metrics(f)
        if results:
            all_players.extend(results)

    print(f"\nExtracted metrics for {len(all_players)} player-games\n")

    df = pd.DataFrame(all_players)

    # Aggregate by player (across all games)
    print("-" * 50)
    print("PLAYER RANKINGS (min 3 games)")
    print("-" * 50)

    player_agg = df.groupby('player_name').agg({
        'aggression': 'mean',
        'map_coverage': 'mean',
        'objective_focus': 'mean',
        'forward_rate': 'mean',
        'death_rate': 'mean',
        'roaming_score': 'mean',
        'won': ['mean', 'count'],
        'kills': 'mean',
        'deaths': 'mean'
    }).round(4)

    player_agg.columns = ['aggression', 'map_coverage', 'objective_focus', 'forward_rate',
                          'death_rate', 'roaming_score', 'win_rate', 'games', 'avg_kills', 'avg_deaths']

    # Filter to players with 3+ games
    player_agg = player_agg[player_agg['games'] >= 3].copy()

    print(f"\nPlayers with 3+ games: {len(player_agg)}\n")

    # Create composite "positioning score"
    # Higher is better: more aggression, coverage, objective focus, less deaths
    player_agg['positioning_score'] = (
        player_agg['aggression'] * 0.3 +
        player_agg['map_coverage'] * 0.2 +
        player_agg['objective_focus'] * 0.2 +
        player_agg['forward_rate'] * 0.15 -
        player_agg['death_rate'] * 0.1 +
        player_agg['roaming_score'] / 10000 * 0.05
    )

    # Rankings
    print("\n--- TOP 10 BY POSITIONING SCORE ---")
    top_pos = player_agg.nlargest(10, 'positioning_score')[['positioning_score', 'win_rate', 'games', 'aggression', 'objective_focus']]
    print(top_pos.to_string())

    print("\n--- TOP 10 BY AGGRESSION ---")
    top_agg = player_agg.nlargest(10, 'aggression')[['aggression', 'win_rate', 'games', 'death_rate']]
    print(top_agg.to_string())

    print("\n--- TOP 10 BY OBJECTIVE FOCUS ---")
    top_obj = player_agg.nlargest(10, 'objective_focus')[['objective_focus', 'win_rate', 'games', 'aggression']]
    print(top_obj.to_string())

    print("\n--- LOWEST DEATH RATE (Best Survival) ---")
    low_death = player_agg.nsmallest(10, 'death_rate')[['death_rate', 'win_rate', 'games', 'aggression']]
    print(low_death.to_string())

    # Correlation analysis
    print("\n" + "-" * 50)
    print("METRIC CORRELATIONS WITH WIN RATE")
    print("-" * 50)

    metrics = ['aggression', 'map_coverage', 'objective_focus', 'forward_rate', 'death_rate', 'roaming_score']
    for metric in metrics:
        corr = player_agg[metric].corr(player_agg['win_rate'])
        indicator = "+" if corr > 0.1 else ("-" if corr < -0.1 else "~")
        print(f"   {metric:20} vs win_rate: {corr:+.3f} {indicator}")

    # Per-game analysis: do metrics in a game predict winning that game?
    print("\n" + "-" * 50)
    print("PER-GAME: Do metrics predict winning?")
    print("-" * 50)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = df[metrics].values
    y = df['won'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)

    print("\nLogistic regression coefficients (per-game win prediction):")
    for metric, coef in zip(metrics, model.coef_[0]):
        indicator = "GOOD" if coef > 0.1 else ("BAD" if coef < -0.1 else "neutral")
        print(f"   {metric:20}: {coef:+.3f} ({indicator})")

    # Summary
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    print("\nPositioning Score = weighted combination of:")
    print("  + Aggression (30%): How far forward they position")
    print("  + Map Coverage (20%): How much map area they traverse")
    print("  + Objective Focus (20%): Time near dragon/baron")
    print("  + Forward Rate (15%): How often ahead of team")
    print("  - Death Rate (10%): Deaths per 10 min (penalized)")
    print("  + Roaming (5%): Movement frequency")

    print("\nThese metrics can identify players who:")
    print("  - Position aggressively without dying")
    print("  - Prioritize objective areas")
    print("  - Roam effectively across the map")

    # Save
    df.to_csv('analysis_player_metrics_pergame.csv', index=False)
    player_agg.to_csv('analysis_player_rankings.csv')
    print("\nData saved to analysis_player_metrics_pergame.csv and analysis_player_rankings.csv")


if __name__ == '__main__':
    main()
