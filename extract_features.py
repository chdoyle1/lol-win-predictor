import json
import os
import glob
import numpy as np

def extract_game_features(filepath):
    """Extract movement-based features from a single game."""

    # Track positions per team
    blue_positions = []  # participants 1-5
    red_positions = []   # participants 6-10
    winner = None

    with open(filepath, 'r') as f:
        for line in f:
            try:
                event = json.loads(line)
            except:
                continue

            # Get winner
            if event.get('rfc461Schema') == 'game_end':
                winner = 1 if event.get('winningTeam') == 100 else 0  # 1=blue wins, 0=red wins

            # Get positions from stats_update
            if event.get('rfc461Schema') == 'stats_update':
                participants = event.get('participants', [])
                for p in participants:
                    pos = p.get('position', {})
                    x, z = pos.get('x', 0), pos.get('z', 0)
                    pid = p.get('participantID', 0)

                    if 1 <= pid <= 5:
                        blue_positions.append((x, z))
                    elif 6 <= pid <= 10:
                        red_positions.append((x, z))

    if winner is None or len(blue_positions) < 100 or len(red_positions) < 100:
        return None

    blue_positions = np.array(blue_positions)
    red_positions = np.array(red_positions)

    # Map center is roughly (7500, 7500), enemy bases at corners
    # Blue base: (0, 0), Red base: (15000, 15000)

    features = {}

    # Feature 1-2: Average position (higher = more aggressive for blue)
    features['blue_avg_x'] = np.mean(blue_positions[:, 0])
    features['blue_avg_y'] = np.mean(blue_positions[:, 1])
    features['red_avg_x'] = np.mean(red_positions[:, 0])
    features['red_avg_y'] = np.mean(red_positions[:, 1])

    # Feature 3-4: How far into enemy territory (normalized 0-1)
    features['blue_aggression'] = np.mean(blue_positions[:, 0] + blue_positions[:, 1]) / 30000
    features['red_aggression'] = 1 - np.mean(red_positions[:, 0] + red_positions[:, 1]) / 30000

    # Feature 5-6: Position spread (team coordination - lower = more grouped)
    features['blue_spread'] = np.std(blue_positions[:, 0]) + np.std(blue_positions[:, 1])
    features['red_spread'] = np.std(red_positions[:, 0]) + np.std(red_positions[:, 1])

    # Feature 7-8: Time in enemy jungle (rough estimate: x > 9000 for blue, x < 6000 for red)
    features['blue_enemy_jungle'] = np.mean(blue_positions[:, 0] > 9000)
    features['red_enemy_jungle'] = np.mean(red_positions[:, 0] < 6000)

    # Feature 9-10: River control (middle of map: 6000 < x < 9000)
    features['blue_river'] = np.mean((blue_positions[:, 0] > 6000) & (blue_positions[:, 0] < 9000))
    features['red_river'] = np.mean((red_positions[:, 0] > 6000) & (red_positions[:, 0] < 9000))

    features['winner'] = winner

    return features


def main():
    # Check both game folders
    base_dir = os.path.dirname(__file__)
    game_folders = [
        os.path.join(base_dir, '..', 'game'),
        os.path.join(base_dir, 'lck_livestats')
    ]

    files = []
    for folder in game_folders:
        if os.path.exists(folder):
            files.extend(glob.glob(os.path.join(folder, '*_riot.jsonl')))

    print(f"Found {len(files)} game files")

    all_features = []
    for i, f in enumerate(files):
        print(f"Processing {i+1}/{len(files)}: {os.path.basename(f)}")
        features = extract_game_features(f)
        if features:
            all_features.append(features)

    print(f"\nSuccessfully extracted features from {len(all_features)} games")

    # Save to JSON
    output_path = os.path.join(os.path.dirname(__file__), 'game_features.json')
    with open(output_path, 'w') as f:
        json.dump(all_features, f, indent=2)

    print(f"Saved to {output_path}")

    # Print sample
    if all_features:
        print("\nSample features (first game):")
        for k, v in all_features[0].items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == '__main__':
    main()
