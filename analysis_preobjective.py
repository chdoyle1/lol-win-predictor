"""
Analysis 5: Pre-Objective Windows (Deeper)
Does positioning 60s, 90s, 120s before objective affect who gets it?
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json
import os
import glob
from collections import defaultdict


# Pit locations
DRAGON_PIT = (9866, 4414)
BARON_PIT = (5007, 10471)


def distance_to_pit(x, y, pit):
    return ((x - pit[0])**2 + (y - pit[1])**2) ** 0.5


def extract_preobjective_data(filepath, windows=[30, 60, 90, 120]):
    """Extract positioning data at multiple windows before each objective."""

    game_id = os.path.basename(filepath).split('_')[1]

    # Collect all data
    game_states = {}  # game_time_ms -> state
    objectives = []
    winner = None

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

            if schema == 'stats_update':
                participants = event.get('participants', [])

                blue_gold = 0
                red_gold = 0
                blue_positions = []
                red_positions = []

                for p in participants:
                    pid = p.get('participantID', 0)
                    gold_stats = p.get('goldStats', {})
                    gold = sum(gold_stats.values()) if gold_stats else p.get('currentGold', 0)

                    pos = p.get('position', {})
                    x, z = pos.get('x', 0), pos.get('z', 0)

                    if 1 <= pid <= 5:
                        blue_gold += gold
                        blue_positions.append((x, z))
                    elif 6 <= pid <= 10:
                        red_gold += gold
                        red_positions.append((x, z))

                if blue_positions and red_positions:
                    game_states[game_time] = {
                        'blue_gold': blue_gold,
                        'red_gold': red_gold,
                        'gold_diff': blue_gold - red_gold,
                        'blue_positions': blue_positions,
                        'red_positions': red_positions
                    }

            if schema == 'epic_monster_kill':
                monster_type = event.get('monsterType', '')
                if monster_type in ['dragon', 'baron', 'riftHerald']:
                    objectives.append({
                        'type': monster_type,
                        'time_ms': game_time,
                        'secured_by': 'blue' if event.get('killerTeamID') == 100 else 'red'
                    })

    if winner is None or not objectives:
        return None

    # For each objective, get state at each window
    results = []

    for obj in objectives:
        obj_time = obj['time_ms']
        pit = DRAGON_PIT if obj['type'] == 'dragon' else BARON_PIT

        row = {
            'game_id': game_id,
            'objective_type': obj['type'],
            'objective_time': obj_time / 60000,  # minutes
            'secured_by_blue': 1 if obj['secured_by'] == 'blue' else 0,
            'winner': winner
        }

        for window_sec in windows:
            window_ms = window_sec * 1000
            target_time = obj_time - window_ms

            # Find closest state to target time
            closest_time = min(game_states.keys(), key=lambda t: abs(t - target_time), default=None)

            if closest_time is None or abs(closest_time - target_time) > 30000:  # within 30s
                continue

            state = game_states[closest_time]

            # Calculate metrics
            blue_distances = [distance_to_pit(x, y, pit) for x, y in state['blue_positions']]
            red_distances = [distance_to_pit(x, y, pit) for x, y in state['red_positions']]

            blue_near = sum(1 for d in blue_distances if d < 3000)
            red_near = sum(1 for d in red_distances if d < 3000)

            row[f'blue_near_{window_sec}s'] = blue_near
            row[f'red_near_{window_sec}s'] = red_near
            row[f'position_adv_{window_sec}s'] = blue_near - red_near
            row[f'gold_diff_{window_sec}s'] = state['gold_diff']

        if f'position_adv_60s' in row:  # Has at least basic data
            results.append(row)

    return results


def main():
    print("=" * 70)
    print("PRE-OBJECTIVE WINDOW ANALYSIS")
    print("=" * 70)
    print("\nQuestion: How early does positioning before objectives matter?")
    print("Comparing: 30s, 60s, 90s, 120s before dragon/baron\n")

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

    all_objectives = []
    for i, f in enumerate(files):
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(files)}...")
        results = extract_preobjective_data(f)
        if results:
            all_objectives.extend(results)

    print(f"\nExtracted {len(all_objectives)} objectives with window data\n")

    df = pd.DataFrame(all_objectives)

    # Analyze each window
    print("-" * 50)
    print("Position advantage coefficient by window (controlling for gold)")
    print("-" * 50)

    windows = [30, 60, 90, 120]
    window_results = []

    for window in windows:
        pos_col = f'position_adv_{window}s'
        gold_col = f'gold_diff_{window}s'

        if pos_col not in df.columns or gold_col not in df.columns:
            continue

        valid_df = df[[pos_col, gold_col, 'secured_by_blue']].dropna()
        if len(valid_df) < 50:
            continue

        X = valid_df[[pos_col, gold_col]].values
        y = valid_df['secured_by_blue'].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = LogisticRegression(max_iter=1000)
        model.fit(X_scaled, y)

        pos_coef = model.coef_[0][0]
        gold_coef = model.coef_[0][1]

        print(f"\n  {window}s before objective (n={len(valid_df)}):")
        print(f"    Position coefficient: {pos_coef:+.3f}")
        print(f"    Gold coefficient:     {gold_coef:+.3f}")

        window_results.append({
            'window_sec': window,
            'n': len(valid_df),
            'position_coef': pos_coef,
            'gold_coef': gold_coef
        })

    # By objective type
    print("\n" + "-" * 50)
    print("By objective type (60s window)")
    print("-" * 50)

    for obj_type in ['dragon', 'baron', 'riftHerald']:
        type_df = df[df['objective_type'] == obj_type]
        if len(type_df) < 30:
            continue

        valid_df = type_df[['position_adv_60s', 'gold_diff_60s', 'secured_by_blue']].dropna()
        if len(valid_df) < 20:
            continue

        X = valid_df[['position_adv_60s', 'gold_diff_60s']].values
        y = valid_df['secured_by_blue'].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = LogisticRegression(max_iter=1000)
        model.fit(X_scaled, y)

        print(f"\n  {obj_type.upper()} (n={len(valid_df)}):")
        print(f"    Position (60s): {model.coef_[0][0]:+.3f}")
        print(f"    Gold (60s):     {model.coef_[0][1]:+.3f}")

    # Summary
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if window_results:
        early_window = next((r for r in window_results if r['window_sec'] == 120), None)
        late_window = next((r for r in window_results if r['window_sec'] == 30), None)

        if early_window and late_window:
            print(f"\nPosition coefficient at 120s: {early_window['position_coef']:+.3f}")
            print(f"Position coefficient at 30s:  {late_window['position_coef']:+.3f}")

            if early_window['position_coef'] > late_window['position_coef']:
                print("\n-> EARLY setup (2 min before) matters MORE than late rotation!")
                print("   Teams should be positioning well in advance.")
            else:
                print("\n-> LATE positioning (30s before) matters more.")
                print("   Quick rotations just before objective are key.")

    # Save
    df.to_csv('analysis_preobjective_data.csv', index=False)
    pd.DataFrame(window_results).to_csv('analysis_preobjective_windows.csv', index=False)
    print("\nData saved to analysis_preobjective_data.csv")


if __name__ == '__main__':
    main()
