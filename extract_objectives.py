"""
Objective Extraction Script
Extracts dragon, baron, herald, atakhan, and grub events with game state context.
For each objective: who took it, game state before, positioning before.
"""

import json
import os
import glob
import csv
from collections import defaultdict


# Major objectives we care about
MAJOR_OBJECTIVES = {'dragon', 'baron', 'riftHerald', 'VoidGrub', 'ThornboundAtakhan', 'RuinedAtakhan', 'VoidbornAtakhan'}

# Dragon pit location (approximate center)
DRAGON_PIT = (9866, 4414)
# Baron pit location
BARON_PIT = (5007, 10471)


def distance_to_pit(x, y, pit):
    """Calculate distance from position to objective pit."""
    return ((x - pit[0])**2 + (y - pit[1])**2) ** 0.5


def extract_game_objectives(filepath):
    """Extract all major objective events from a game with context."""

    game_id = os.path.basename(filepath).split('_')[1]

    # Store game state over time
    game_states = {}  # minute -> state
    objectives = []
    winner = None

    # First pass: collect game states and objectives
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                event = json.loads(line)
            except:
                continue

            schema = event.get('rfc461Schema', '')
            game_time = event.get('gameTime', 0)
            minute = game_time // 60000

            # Get winner
            if schema == 'game_end':
                winner = 1 if event.get('winningTeam') == 100 else 0

            # Collect game state from stats_update
            if schema == 'stats_update':
                participants = event.get('participants', [])

                blue_gold = 0
                red_gold = 0
                blue_positions = []
                red_positions = []

                for p in participants:
                    pid = p.get('participantID', 0)
                    gold = p.get('currentGold', 0)
                    gold_stats = p.get('goldStats', {})
                    if gold_stats:
                        gold = sum(gold_stats.values())

                    pos = p.get('position', {})
                    x, z = pos.get('x', 0), pos.get('z', 0)

                    if 1 <= pid <= 5:
                        blue_gold += gold
                        blue_positions.append((x, z))
                    elif 6 <= pid <= 10:
                        red_gold += gold
                        red_positions.append((x, z))

                if blue_positions and red_positions:
                    game_states[minute] = {
                        'blue_gold': blue_gold,
                        'red_gold': red_gold,
                        'gold_diff': blue_gold - red_gold,
                        'blue_positions': blue_positions,
                        'red_positions': red_positions
                    }

            # Collect objective kills
            if schema == 'epic_monster_kill':
                monster_type = event.get('monsterType', '')

                if monster_type in MAJOR_OBJECTIVES or 'dragon' in monster_type.lower() or 'atakhan' in monster_type.lower():
                    killer_team = event.get('killerTeamID', 0)
                    secured_by = 'blue' if killer_team == 100 else 'red'

                    objectives.append({
                        'game_time_ms': game_time,
                        'minute': minute,
                        'objective_type': monster_type,
                        'secured_by': secured_by,
                        'killer_id': event.get('killer'),
                        'position': event.get('position', {})
                    })

    if winner is None or not objectives:
        return None

    # Second pass: add context to each objective
    results = []

    for obj in objectives:
        minute = obj['minute']

        # Get state 1 minute before objective (decision window)
        context_minute = max(0, minute - 1)
        state = game_states.get(context_minute) or game_states.get(minute)

        if not state:
            continue

        # Determine which pit
        obj_type = obj['objective_type'].lower()
        if 'dragon' in obj_type:
            pit = DRAGON_PIT
            pit_name = 'dragon'
        elif 'baron' in obj_type or 'herald' in obj_type:
            pit = BARON_PIT
            pit_name = 'baron'
        else:
            pit = DRAGON_PIT  # default for atakhan/grubs
            pit_name = 'other'

        # Calculate team proximity to pit
        blue_distances = [distance_to_pit(x, y, pit) for x, y in state['blue_positions']]
        red_distances = [distance_to_pit(x, y, pit) for x, y in state['red_positions']]

        blue_near_pit = sum(1 for d in blue_distances if d < 3000)
        red_near_pit = sum(1 for d in red_distances if d < 3000)

        blue_avg_dist = sum(blue_distances) / len(blue_distances)
        red_avg_dist = sum(red_distances) / len(red_distances)

        # Aggression metrics
        blue_aggression = sum(x + y for x, y in state['blue_positions']) / (len(state['blue_positions']) * 30000)
        red_aggression = 1 - sum(x + y for x, y in state['red_positions']) / (len(state['red_positions']) * 30000)

        results.append({
            'game_id': game_id,
            'objective_type': obj['objective_type'],
            'pit_type': pit_name,
            'game_minute': obj['minute'],
            'secured_by': obj['secured_by'],
            'winner': winner,

            # Gold state
            'gold_diff': state['gold_diff'],
            'blue_gold': state['blue_gold'],
            'red_gold': state['red_gold'],

            # Positioning (1 min before)
            'blue_near_pit': blue_near_pit,
            'red_near_pit': red_near_pit,
            'blue_avg_distance': round(blue_avg_dist, 0),
            'red_avg_distance': round(red_avg_dist, 0),
            'position_advantage': blue_near_pit - red_near_pit,

            # Aggression
            'blue_aggression': round(blue_aggression, 4),
            'red_aggression': round(red_aggression, 4),
            'aggression_diff': round(blue_aggression - red_aggression, 4),

            # Derived: did the team with position advantage win the objective?
            'position_leader': 'blue' if blue_near_pit > red_near_pit else ('red' if red_near_pit > blue_near_pit else 'tied'),
            'gold_leader': 'blue' if state['gold_diff'] > 500 else ('red' if state['gold_diff'] < -500 else 'even'),
        })

    return results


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

    print(f"Extracting objectives from {len(files)} game files...\n")

    all_objectives = []
    games_with_objectives = 0

    for i, f in enumerate(files):
        if (i + 1) % 20 == 0:
            print(f"Processing {i+1}/{len(files)}...")

        results = extract_game_objectives(f)
        if results:
            all_objectives.extend(results)
            games_with_objectives += 1

    print(f"\nExtracted {len(all_objectives)} objectives from {games_with_objectives} games")

    if not all_objectives:
        print("No objectives found!")
        return

    # Summary by type
    print("\n--- Objectives by Type ---")
    type_counts = defaultdict(int)
    for obj in all_objectives:
        type_counts[obj['objective_type']] += 1

    for obj_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {obj_type}: {count}")

    # Quick analysis: does positioning predict objective?
    print("\n--- Position vs Outcome (all objectives) ---")

    position_correct = 0
    gold_correct = 0
    total = 0

    for obj in all_objectives:
        if obj['position_leader'] in ['blue', 'red']:
            total += 1
            if obj['position_leader'] == obj['secured_by']:
                position_correct += 1
            if obj['gold_leader'] == obj['secured_by']:
                gold_correct += 1

    if total > 0:
        print(f"  Team with more players near pit won objective: {position_correct}/{total} ({100*position_correct/total:.1f}%)")
        print(f"  Team with gold lead won objective: {gold_correct}/{total} ({100*gold_correct/total:.1f}%)")

    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), 'objectives.csv')

    fieldnames = all_objectives[0].keys()
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_objectives)

    print(f"\nSaved to {output_path}")


if __name__ == '__main__':
    main()
