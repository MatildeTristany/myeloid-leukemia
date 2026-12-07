#!/usr/bin/env python3
"""
Quick test script for ensemble pipeline.

This runs the full pipeline with minimal iterations to verify:
- Data loading and alignment
- Feature engineering and selection
- Model training and prediction
- Output file generation

Run with:
    python ensemble/main_ensemble_test.py

Expected runtime: 2-5 minutes
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ensemble.main_ensemble import main


def test_pipeline():
    """Run ensemble pipeline with minimal settings for quick testing."""

    # Override sys.argv to provide test arguments
    sys.argv = [
        "main_ensemble_test.py",
        "--data_dir",
        "data",
        "--output_dir",
        "ensemble_test_output",
        "--random_state",
        "42",
        "--n_cv_folds",
        "2",  # Reduced from 5
        "--n_tuning_iters",
        "3",  # Reduced from 30
        "--n_features",
        "15",  # Reduced from 100 (even smaller)
        "--impute_method",
        "median",  # Faster than KNN
        "--outlier_method",
        "none",  # Skip outlier detection
        "--selection_method",
        "importance",  # Faster than combined
        "--weight_optimization",
        "minimize",  # Faster than differential_evolution
        "--ensemble_strategy",
        "weighted",
        # Don't create interactions or polynomials for testing
    ]

    print("=" * 80)
    print("QUICK TEST: ENSEMBLE PIPELINE")
    print("=" * 80)
    print("\nConfiguration:")
    print("  - CV folds: 2 (fast)")
    print("  - Tuning iterations: 3 (minimal)")
    print("  - Features to select: 15 (minimal)")
    print("  - Imputation: median (fast)")
    print("  - No outlier detection")
    print("  - No feature interactions/polynomials")
    print("  - Selection: importance-based (fast)")
    print("  - Weight optimization: minimize (fast)")
    print("\nExpected runtime: 2-5 minutes")
    print("=" * 80)
    print()

    try:
        main()
        print("\n" + "=" * 80)
        print("✓ TEST PASSED: Pipeline completed successfully!")
        print("=" * 80)
        print("\nVerify outputs:")
        print("  - ensemble_test_output/submission.csv")
        print("  - ensemble_test_output/results/ensemble/Y_test.csv")
        print("  - ensemble_test_output/artifacts/*.joblib")
        return True

    except Exception as e:
        print("\n" + "=" * 80)
        print("✗ TEST FAILED")
        print("=" * 80)
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_pipeline()
    sys.exit(0 if success else 1)
