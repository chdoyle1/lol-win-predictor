"""
Master Pipeline Script
Runs all extraction and analysis steps in sequence.
Use this after adding new game data.

Usage:
    python run_all.py              # Run everything
    python run_all.py --validate   # Only validate data
    python run_all.py --extract    # Only extract features
    python run_all.py --analyze    # Only run analysis (assumes data extracted)
"""

import sys
import os
import time

def run_step(name, module_name):
    """Run a step and report timing."""
    print(f"\n{'='*60}")
    print(f"STEP: {name}")
    print(f"{'='*60}\n")

    start = time.time()

    try:
        # Import and run the module's main function
        module = __import__(module_name)
        if hasattr(module, 'main'):
            result = module.main()
        else:
            print(f"Warning: {module_name} has no main() function")
            result = None

        elapsed = time.time() - start
        print(f"\n[Completed in {elapsed:.1f}s]")
        return True, result

    except Exception as e:
        elapsed = time.time() - start
        print(f"\n[FAILED after {elapsed:.1f}s]: {str(e)}")
        return False, None


def main():
    args = sys.argv[1:]

    run_validate = '--validate' in args or not args
    run_extract = '--extract' in args or not args
    run_analyze = '--analyze' in args or not args

    print("\n" + "="*60)
    print("LOL WIN PREDICTION PIPELINE")
    print("="*60)

    results = {}

    # Step 1: Validate data
    if run_validate:
        success, valid_count = run_step("Data Validation", "validate_data")
        results['validate'] = success
        if not success:
            print("\nValidation failed. Fix data issues before continuing.")
            if not ('--extract' in args or '--analyze' in args):
                return

    # Step 2: Extract features
    if run_extract:
        # 2a: Game-level features
        success, _ = run_step("Extract Game Features", "extract_features")
        results['features'] = success

        # 2b: Time series
        success, _ = run_step("Extract Time Series", "extract_timeseries")
        results['timeseries'] = success

        # 2c: Objectives
        success, _ = run_step("Extract Objectives", "extract_objectives")
        results['objectives'] = success

    # Step 3: Run analysis
    if run_analyze:
        # 3a: Train model
        success, _ = run_step("Train Win Prediction Model", "train_model")
        results['train'] = success

        # 3b: Granger causality
        success, _ = run_step("Granger Causality Analysis", "granger_analysis")
        results['granger'] = success

    # Summary
    print("\n" + "="*60)
    print("PIPELINE SUMMARY")
    print("="*60)

    for step, success in results.items():
        status = "OK" if success else "FAILED"
        print(f"  {step}: {status}")

    print("\nOutput files:")
    outputs = [
        'validation_report.json',
        'game_features.json',
        'game_timeseries.csv',
        'objectives.csv',
        'granger_results.csv'
    ]

    for f in outputs:
        path = os.path.join(os.path.dirname(__file__), f)
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"  {f}: {size:,} bytes")
        else:
            print(f"  {f}: (not created)")


if __name__ == '__main__':
    main()
