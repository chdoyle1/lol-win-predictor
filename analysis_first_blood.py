"""
Analysis 6: First Blood / First Tower
Does early positioning predict first blood and first tower?
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json
import os
import glob


def extract_early_game_data(filepath):
    """Extract early game positioning and first blood/tower outcomes."""

    game_id = os.path.basename(filepath).split('_')[1]

    # Track early positions and events
    early_positions = {'blue': [], 'red': []}
    first_blood = None
    first_tower = None
    winner = None

    first_blood_time = None
    first_tower_time = None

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

            # Track positions in first 5 minutes
            if schema == 'stats_update' and game_time < 300000:  # 5 min
                participants = event.get('participants', [])

                for p in participants:
                    pid = p.get('participantID', 0)
                    pos = p.get('position', {})
                    x, z = pos.get('x', 0), pos.get('z', 0)

                    if 1 <= pid <= 5:
                        early_positions['blue'].append((x, z, game_time))
                    elif 6 <= pid <= 10:
                        early_positions['red'].append((x, z, game_time))

            # First blood
            if schema == 'champion_kill' and first_blood is None:
                killer = event.get('killer', {})
                if isinstance(killer, dict):
                    killer_id = killer.get('participantID', 0)
                else:
                    killer_id = killer if isinstance(killer, int) else 0

                first_blood = 'blue' if 1 <= killer_id <= 5 else 'red'
                first_blood_time = game_time

            # First tower
            if schema == 'building_destroyed' and first_tower is None:
                building_type = event.get('buildingType', '')
                if 'TOWER' in building_type.upper():
                    team_destroyed = event.get('teamID', 0)  # Team that LOST the tower
                    first_tower = 'blue' if team_destroyed == 200 else 'red'  # Other team got it
                    first_tower_time = game_time

    if winner is None or not early_positions['blue']:
        return None

    # Calculate early game metrics
    blue_pos = early_positions['blue']
    red_pos = early_positions['red']

    # Average position (0-5 min)
    blue_avg_x = np.mean([p[0] for p in blue_pos])
    blue_avg_y = np.mean([p[1] for p in blue_pos])
    red_avg_x = np.mean([p[0] for p in red_pos])
    red_avg_y = np.mean([p[1] for p in red_pos])

    # Aggression (how far into enemy territory)
    blue_aggression = (blue_avg_x + blue_avg_y) / 30000
    red_aggression = 1 - (red_avg_x + red_avg_y) / 30000

    return {
        'game_id': game_id,
        'blue_avg_x': blue_avg_x,
        'blue_avg_y': blue_avg_y,
        'red_avg_x': red_avg_x,
        'red_avg_y': red_avg_y,
        'blue_aggression_early': blue_aggression,
        'red_aggression_early': red_aggression,
        'aggression_diff_early': blue_aggression - red_aggression,
        'first_blood_blue': 1 if first_blood == 'blue' else (0 if first_blood == 'red' else None),
        'first_tower_blue': 1 if first_tower == 'blue' else (0 if first_tower == 'red' else None),
        'first_blood_time': first_blood_time / 60000 if first_blood_time else None,
        'first_tower_time': first_tower_time / 60000 if first_tower_time else None,
        'winner': winner
    }


def main():
    print("=" * 70)
    print("FIRST BLOOD / FIRST TOWER ANALYSIS")
    print("=" * 70)
    print("\nQuestion: Does early game positioning (0-5 min) predict first blood/tower?\n")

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

    all_games = []
    for i, f in enumerate(files):
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(files)}...")
        result = extract_early_game_data(f)
        if result:
            all_games.append(result)

    print(f"\nExtracted early game data from {len(all_games)} games\n")

    df = pd.DataFrame(all_games)

    # Analysis 1: First Blood
    print("-" * 50)
    print("1. Early Positioning -> First Blood")
    print("-" * 50)

    fb_df = df[df['first_blood_blue'].notna()].copy()
    print(f"   Games with first blood data: {len(fb_df)}")
    print(f"   Blue first blood rate: {fb_df['first_blood_blue'].mean():.1%}")

    X = fb_df[['aggression_diff_early']].values
    y = fb_df['first_blood_blue'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model_fb = LogisticRegression(max_iter=1000)
    model_fb.fit(X_scaled, y)

    print(f"\n   Early aggression coefficient: {model_fb.coef_[0][0]:+.3f}")

    if model_fb.coef_[0][0] > 0.1:
        print("   -> More aggressive early positioning INCREASES first blood odds!")
    elif model_fb.coef_[0][0] < -0.1:
        print("   -> More aggressive early positioning DECREASES first blood odds!")
    else:
        print("   -> Early positioning has minimal effect on first blood")

    # Analysis 2: First Tower
    print("\n" + "-" * 50)
    print("2. Early Positioning -> First Tower")
    print("-" * 50)

    ft_df = df[df['first_tower_blue'].notna()].copy()
    print(f"   Games with first tower data: {len(ft_df)}")
    print(f"   Blue first tower rate: {ft_df['first_tower_blue'].mean():.1%}")

    if len(ft_df) > 30:
        X = ft_df[['aggression_diff_early']].values
        y = ft_df['first_tower_blue'].values

        X_scaled = scaler.fit_transform(X)
        model_ft = LogisticRegression(max_iter=1000)
        model_ft.fit(X_scaled, y)

        print(f"\n   Early aggression coefficient: {model_ft.coef_[0][0]:+.3f}")

        if model_ft.coef_[0][0] > 0.1:
            print("   -> More aggressive early positioning INCREASES first tower odds!")
        elif model_ft.coef_[0][0] < -0.1:
            print("   -> More aggressive early positioning DECREASES first tower odds!")
        else:
            print("   -> Early positioning has minimal effect on first tower")

    # Analysis 3: Does first blood/tower predict win?
    print("\n" + "-" * 50)
    print("3. First Blood/Tower -> Win Rate")
    print("-" * 50)

    fb_win_rate = fb_df[fb_df['first_blood_blue'] == 1]['winner'].mean()
    fb_lose_rate = fb_df[fb_df['first_blood_blue'] == 0]['winner'].mean()
    print(f"   Blue win rate with first blood:    {fb_win_rate:.1%}")
    print(f"   Blue win rate without first blood: {fb_lose_rate:.1%}")
    print(f"   First blood advantage: {fb_win_rate - fb_lose_rate:+.1%}")

    if len(ft_df) > 30:
        ft_win_rate = ft_df[ft_df['first_tower_blue'] == 1]['winner'].mean()
        ft_lose_rate = ft_df[ft_df['first_tower_blue'] == 0]['winner'].mean()
        print(f"\n   Blue win rate with first tower:    {ft_win_rate:.1%}")
        print(f"   Blue win rate without first tower: {ft_lose_rate:.1%}")
        print(f"   First tower advantage: {ft_win_rate - ft_lose_rate:+.1%}")

    # Analysis 4: Timing
    print("\n" + "-" * 50)
    print("4. First Blood Timing Analysis")
    print("-" * 50)

    if 'first_blood_time' in df.columns:
        fb_times = df['first_blood_time'].dropna()
        print(f"   Average first blood time: {fb_times.mean():.1f} min")
        print(f"   Earliest first blood: {fb_times.min():.1f} min")
        print(f"   Latest first blood: {fb_times.max():.1f} min")

    # Summary
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    fb_coef = model_fb.coef_[0][0] if len(fb_df) > 30 else 0

    if fb_coef > 0.1:
        print("\n-> Early game aggression (0-5 min) PREDICTS first blood!")
        print("   Teams that position aggressively early are more likely to get kills.")
        print("   This suggests early positioning choices have causal impact.")
    else:
        print("\n-> Early positioning has limited impact on first blood.")
        print("   First blood may be more about skill/champion matchups than positioning.")

    # Save
    df.to_csv('analysis_first_blood_data.csv', index=False)
    print("\nData saved to analysis_first_blood_data.csv")


if __name__ == '__main__':
    main()
