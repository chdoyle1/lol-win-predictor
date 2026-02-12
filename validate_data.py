"""
Data Validation Script
Checks game files for completeness and quality before analysis.
Run this after adding new data to identify problematic files.
"""

import json
import os
import glob
from collections import defaultdict


def validate_game(filepath):
    """Check a single game file for completeness."""

    issues = []
    stats = {
        'has_game_end': False,
        'has_stats_updates': False,
        'has_positions': False,
        'winner': None,
        'game_duration_ms': 0,
        'participant_count': set(),
        'schemas_found': set(),
        'stats_update_count': 0,
        'line_count': 0
    }

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                stats['line_count'] += 1
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    issues.append(f"Invalid JSON on line {stats['line_count']}")
                    continue

                schema = event.get('rfc461Schema', '')
                stats['schemas_found'].add(schema)

                # Check for game_end
                if schema == 'game_end':
                    stats['has_game_end'] = True
                    stats['winner'] = event.get('winningTeam')
                    stats['game_duration_ms'] = event.get('gameTime', 0)

                # Check for stats_update with positions
                if schema == 'stats_update':
                    stats['has_stats_updates'] = True
                    stats['stats_update_count'] += 1

                    participants = event.get('participants', [])
                    for p in participants:
                        pid = p.get('participantID')
                        if pid:
                            stats['participant_count'].add(pid)

                        pos = p.get('position', {})
                        if pos.get('x') and pos.get('z'):
                            stats['has_positions'] = True

    except Exception as e:
        issues.append(f"File read error: {str(e)}")
        return {'valid': False, 'issues': issues, 'stats': stats}

    # Validation checks
    if not stats['has_game_end']:
        issues.append("Missing game_end event (incomplete game?)")

    if not stats['has_stats_updates']:
        issues.append("No stats_update events found")

    if not stats['has_positions']:
        issues.append("No position data found")

    if len(stats['participant_count']) != 10:
        issues.append(f"Expected 10 participants, found {len(stats['participant_count'])}")

    if stats['winner'] not in [100, 200]:
        issues.append(f"Invalid winner value: {stats['winner']}")

    if stats['game_duration_ms'] < 600000:  # Less than 10 minutes
        issues.append(f"Very short game: {stats['game_duration_ms']/60000:.1f} minutes")

    if stats['stats_update_count'] < 100:
        issues.append(f"Low stats_update count: {stats['stats_update_count']}")

    stats['participant_count'] = len(stats['participant_count'])
    stats['schemas_found'] = list(stats['schemas_found'])

    return {
        'valid': len(issues) == 0,
        'issues': issues,
        'stats': stats
    }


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

    print(f"Validating {len(files)} game files...\n")

    valid_games = []
    invalid_games = []

    for filepath in files:
        filename = os.path.basename(filepath)
        result = validate_game(filepath)

        if result['valid']:
            valid_games.append({
                'file': filename,
                'duration_min': result['stats']['game_duration_ms'] / 60000,
                'winner': 'Blue' if result['stats']['winner'] == 100 else 'Red',
                'stats_updates': result['stats']['stats_update_count']
            })
        else:
            invalid_games.append({
                'file': filename,
                'issues': result['issues']
            })

    # Summary
    print("=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    print(f"\nTotal files:   {len(files)}")
    print(f"Valid games:   {len(valid_games)} ({100*len(valid_games)/len(files):.1f}%)")
    print(f"Invalid games: {len(invalid_games)} ({100*len(invalid_games)/len(files):.1f}%)")

    # Valid games stats
    if valid_games:
        durations = [g['duration_min'] for g in valid_games]
        blue_wins = sum(1 for g in valid_games if g['winner'] == 'Blue')

        print(f"\n--- Valid Games Stats ---")
        print(f"Avg duration:  {sum(durations)/len(durations):.1f} min")
        print(f"Min duration:  {min(durations):.1f} min")
        print(f"Max duration:  {max(durations):.1f} min")
        print(f"Blue wins:     {blue_wins} ({100*blue_wins/len(valid_games):.1f}%)")
        print(f"Red wins:      {len(valid_games)-blue_wins} ({100*(len(valid_games)-blue_wins)/len(valid_games):.1f}%)")

    # Invalid games details
    if invalid_games:
        print(f"\n--- Invalid Games ---")
        for game in invalid_games[:10]:  # Show first 10
            print(f"\n{game['file']}:")
            for issue in game['issues']:
                print(f"  - {issue}")

        if len(invalid_games) > 10:
            print(f"\n... and {len(invalid_games) - 10} more invalid files")

    # Save report
    report = {
        'total_files': len(files),
        'valid_count': len(valid_games),
        'invalid_count': len(invalid_games),
        'valid_games': valid_games,
        'invalid_games': invalid_games
    }

    report_path = os.path.join(os.path.dirname(__file__), 'validation_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\nFull report saved to validation_report.json")

    return len(valid_games)


if __name__ == '__main__':
    main()
