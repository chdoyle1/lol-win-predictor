"""
Extract per-minute time series data from game files.
Outputs: game_id, minute, gold_diff, aggression, positions, etc.
Foundation for Granger causality and objective analysis.
"""

import json
import os
import glob
import csv
from collections import defaultdict


def extract_game_timeseries(filepath):
    """Extract minute-by-minute data from a single game."""

    # Store data per minute
    minutes_data = defaultdict(lambda: {
        'blue_gold': 0, 'red_gold': 0,
        'blue_positions': [], 'red_positions': [],
        'blue_kills': 0, 'red_kills': 0
    })

    winner = None
    game_id = os.path.basename(filepath).split('_')[1]

    with open(filepath, 'r') as f:
        for line in f:
            try:
                event = json.loads(line)
            except:
                continue

            schema = event.get('rfc461Schema', '')

            # Get winner
            if schema == 'game_end':
                winner = 1 if event.get('winningTeam') == 100 else 0

            # Get positions and gold from stats_update
            if schema == 'stats_update':
                game_time = event.get('gameTime', 0)
                minute = game_time // 60000  # Convert ms to minutes

                if minute > 60:  # Skip unreasonable values
                    continue

                participants = event.get('participants', [])
                for p in participants:
                    pid = p.get('participantID', 0)
                    gold = p.get('currentGold', 0) + p.get('goldStats', {}).get('spent', 0)
                    # Total gold = current + spent
                    total_gold = p.get('currentGold', 0)
                    gold_stats = p.get('goldStats', {})
                    if gold_stats:
                        total_gold = sum(gold_stats.values())

                    pos = p.get('position', {})
                    x, z = pos.get('x', 0), pos.get('z', 0)

                    if 1 <= pid <= 5:
                        minutes_data[minute]['blue_gold'] = max(
                            minutes_data[minute]['blue_gold'],
                            minutes_data[minute].get('blue_gold_sum', 0)
                        )
                        minutes_data[minute].setdefault('blue_gold_list', []).append(total_gold)
                        minutes_data[minute]['blue_positions'].append((x, z))
                    elif 6 <= pid <= 10:
                        minutes_data[minute].setdefault('red_gold_list', []).append(total_gold)
                        minutes_data[minute]['red_positions'].append((x, z))

            # Track kills
            if schema == 'champion_kill':
                game_time = event.get('gameTime', 0)
                minute = game_time // 60000
                killer = event.get('killer', {})
                if isinstance(killer, dict):
                    killer_id = killer.get('participantID', 0)
                else:
                    killer_id = killer if isinstance(killer, int) else 0

                if 1 <= killer_id <= 5:
                    minutes_data[minute]['blue_kills'] += 1
                elif 6 <= killer_id <= 10:
                    minutes_data[minute]['red_kills'] += 1

    if winner is None:
        return None

    # Process into rows
    rows = []
    cumulative_blue_kills = 0
    cumulative_red_kills = 0

    for minute in sorted(minutes_data.keys()):
        data = minutes_data[minute]

        # Skip minutes with no data
        if not data['blue_positions'] or not data['red_positions']:
            continue

        # Calculate gold totals
        blue_gold = sum(data.get('blue_gold_list', [0]))
        red_gold = sum(data.get('red_gold_list', [0]))

        # Calculate positions
        blue_pos = data['blue_positions']
        red_pos = data['red_positions']

        blue_avg_x = sum(p[0] for p in blue_pos) / len(blue_pos)
        blue_avg_y = sum(p[1] for p in blue_pos) / len(blue_pos)
        red_avg_x = sum(p[0] for p in red_pos) / len(red_pos)
        red_avg_y = sum(p[1] for p in red_pos) / len(red_pos)

        # Aggression: normalized distance toward enemy base
        blue_aggression = (blue_avg_x + blue_avg_y) / 30000
        red_aggression = 1 - (red_avg_x + red_avg_y) / 30000

        # Cumulative kills
        cumulative_blue_kills += data['blue_kills']
        cumulative_red_kills += data['red_kills']

        rows.append({
            'game_id': game_id,
            'minute': minute,
            'blue_gold': blue_gold,
            'red_gold': red_gold,
            'gold_diff': blue_gold - red_gold,
            'blue_avg_x': round(blue_avg_x, 1),
            'blue_avg_y': round(blue_avg_y, 1),
            'red_avg_x': round(red_avg_x, 1),
            'red_avg_y': round(red_avg_y, 1),
            'blue_aggression': round(blue_aggression, 4),
            'red_aggression': round(red_aggression, 4),
            'aggression_diff': round(blue_aggression - red_aggression, 4),
            'blue_kills_total': cumulative_blue_kills,
            'red_kills_total': cumulative_red_kills,
            'kill_diff': cumulative_blue_kills - cumulative_red_kills,
            'winner': winner
        })

    return rows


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

    all_rows = []
    successful = 0

    for i, f in enumerate(files):
        print(f"Processing {i+1}/{len(files)}: {os.path.basename(f)}")
        rows = extract_game_timeseries(f)
        if rows:
            all_rows.extend(rows)
            successful += 1

    print(f"\nSuccessfully extracted time series from {successful} games")
    print(f"Total data points: {len(all_rows)}")

    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), 'game_timeseries.csv')

    if all_rows:
        fieldnames = all_rows[0].keys()
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

        print(f"Saved to {output_path}")

        # Preview
        print("\nSample data (first game, minutes 10-15):")
        game1 = all_rows[0]['game_id']
        for row in all_rows:
            if row['game_id'] == game1 and 10 <= row['minute'] <= 15:
                print(f"  Min {row['minute']}: gold_diff={row['gold_diff']:+,} | "
                      f"aggression_diff={row['aggression_diff']:+.3f} | "
                      f"kills={row['kill_diff']:+}")


if __name__ == '__main__':
    main()
