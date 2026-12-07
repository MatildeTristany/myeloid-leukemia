#!/usr/bin/env python3
"""
Quick test script for main pipeline.

This runs the full pipeline with minimal settings to verify all components work.

Run with:
    python main_test.py

Expected runtime: 1-3 minutes
"""

import sys
from pathlib import Path

from data_preprocessing import PreprocessConfig
from main import PipelineConfig, run
from models import ModelRanges


def test_main_pipeline():
    """Run main pipeline with minimal settings for quick testing."""

    print("=" * 80)
    print("QUICK TEST: MAIN PIPELINE")
    print("=" * 80)
    print("\nConfiguration:")
    print("  - Validation split: 0.3 (faster)")
    print("  - Random search iterations: 3 (minimal)")
    print("  - Minimal model complexity")
    print("\nExpected runtime: 1-3 minutes")
    print("=" * 80)
    print()

    # Configure for fast testing
    preprocess = PreprocessConfig(
        scaling_method="standard",
        outlier_method=None,  # Skip outlier detection
        power_transform_method=None,  # Skip power transform
        kbest_k=20,  # Limit features
        random_state=42,
    )

    model_ranges = ModelRanges(
        # Cox parameters - minimal
        cox_l1_ratio_choices=[0.5],
        cox_alpha_min_ratio_choices=[0.01],
        # RSF parameters - minimal
        rsf_n_estimators_choices=[50],  # Reduced from 100+
        rsf_max_depth_choices=[3],
        rsf_min_samples_split_choices=[10],
        # GBSA parameters - minimal
        gb_n_estimators_choices=[50],  # Reduced
        gb_learning_rate_choices=[0.1],
        gb_max_depth_choices=[3],
        # Tuning parameters
        n_tuning_iterations=3,  # Minimal
        tau_years=5.0,
        random_state=42,
    )

    cfg = PipelineConfig(
        data_dir=Path("data"),
        artifacts_dir=Path("test_artifacts"),
        results_dir=Path("test_results"),
        out_csv=Path("test_submission.csv"),
        random_state=42,
        val_fraction=0.3,  # Larger validation set, smaller training
        risk_scale_method="rank",
        preprocess=preprocess,
        model_ranges=model_ranges,
    )

    try:
        run(cfg)
        print("\n" + "=" * 80)
        print("✓ TEST PASSED: Pipeline completed successfully!")
        print("=" * 80)
        print("\nVerify outputs:")
        print("  - test_submission.csv")
        print("  - test_results/*/Y_test.csv")
        print("  - test_artifacts/*.joblib")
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
    success = test_main_pipeline()
    sys.exit(0 if success else 1)
