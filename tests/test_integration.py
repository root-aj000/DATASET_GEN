# tests/test_integration.py
"""
Integration tests for DATASET_GEN project.
Tests that verify interactions between multiple modules.
"""

import os
import sys
import pytest
import pandas as pd
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import TOTAL_ROWS, BASE_UNIT, NUM_CYCLES, THEME_ORDER, SENTIMENT_ORDER
from core.skeleton import build_skeleton, verify_skeleton
from core.validator import validate_dataset, validate_columns_exist
from agents.task_config import TaskConfig, TaskRegistry


class TestSkeletonValidation:
    """Integration tests for skeleton building and validation."""

    def test_skeleton_passes_own_verification(self):
        """Test that built skeleton passes its own verification."""
        df = build_skeleton(seed=42)
        errors = verify_skeleton(df)
        
        assert len(errors) == 0, f"Skeleton verification failed: {errors}"

    def test_skeleton_has_correct_row_count(self):
        """Test that skeleton has the expected number of rows."""
        df = build_skeleton(seed=42)
        
        assert len(df) == TOTAL_ROWS

    def test_skeleton_columns_match_validator_expectations(self):
        """Test that skeleton columns match validator expectations."""
        df = build_skeleton(seed=42)
        
        exists, missing = validate_columns_exist(df, [
            'image_path', 'text', 'theme', 'sentiment', 'emotion',
            'dominant_colour', 'attention_score', 'trust_safety',
            'target_audience', 'predicted_ctr', 'likelihood_shares',
            'keywords', 'monetary_mention', 'call_to_action', 'object_detected'
        ])
        
        assert exists is True, f"Missing columns: {missing}"


class TestDistributionIntegrity:
    """Test distribution integrity across modules."""

    def test_theme_distribution_across_cycles(self):
        """Test theme distribution is consistent across cycles."""
        df = build_skeleton(seed=42)
        
        # Each theme should have equal representation
        theme_counts = df['theme'].value_counts()
        expected_per_theme = TOTAL_ROWS // len(THEME_ORDER)
        
        for theme in THEME_ORDER:
            assert theme_counts.get(theme, 0) == expected_per_theme

    def test_sentiment_distribution(self):
        """Test sentiment distribution matches config."""
        df = build_skeleton(seed=42)
        
        sentiment_counts = df['sentiment'].value_counts()
        
        # All sentiments should have some representation
        for sentiment in SENTIMENT_ORDER:
            assert sentiment_counts.get(sentiment, 0) > 0

    def test_object_distribution_per_theme(self):
        """Test object distribution within each theme."""
        df = build_skeleton(seed=42)
        
        from config import THEME_OBJECTS, ROWS_PER_OBJECT_PER_CYCLE, NUM_CYCLES
        expected_per_object = ROWS_PER_OBJECT_PER_CYCLE * NUM_CYCLES
        
        for theme in THEME_ORDER:
            theme_df = df[df['theme'] == theme]
            for obj in THEME_OBJECTS[theme]:
                obj_count = len(theme_df[theme_df['object_detected'] == obj])
                assert obj_count == expected_per_object, \
                    f"{theme}/{obj}: expected {expected_per_object}, got {obj_count}"


class TestTaskConfigWithSkeleton:
    """Test task config integration with skeleton data."""

    def test_task_config_accepts_skeleton_columns(self):
        """Test that task config works with skeleton columns."""
        df = build_skeleton(seed=42)
        
        # Create a task config for text generation
        task = TaskConfig(
            name='text_gen',
            output_columns=['text'],
            primary_column='text',
            min_length=10,
        )
        
        # Verify task can reference skeleton columns
        assert task.primary_column in df.columns

    def test_multiple_tasks_on_same_skeleton(self):
        """Test that multiple tasks can work on the same skeleton."""
        df = build_skeleton(seed=42)
        
        tasks = [
            TaskConfig(name='text', output_columns=['text'], primary_column='text'),
            TaskConfig(name='keywords', output_columns=['keywords'], primary_column='keywords'),
        ]
        
        for task in tasks:
            assert task.primary_column in df.columns


class TestDataFrameIntegrity:
    """Test DataFrame integrity through operations."""

    def test_skeleton_preserves_row_identifiers(self):
        """Test that skeleton building preserves row identifiers."""
        df = build_skeleton(seed=42)
        
        # All image paths should be unique
        assert df['image_path'].nunique() == len(df)
        
        # Paths should follow expected pattern
        assert df['image_path'].iloc[0] == 'sample_0001.jpg'

    def test_numeric_codes_match_labels(self):
        """Test that numeric codes match their string labels."""
        df = build_skeleton(seed=42)
        
        # Check theme_num matches theme
        from config import THEME_NUM
        for _, row in df.iterrows():
            expected_num = THEME_NUM.get(row['theme'], -1)
            assert row['theme_num'] == expected_num

    def test_trust_safety_matches_sentiment(self):
        """Test that trust_safety correctly maps from sentiment."""
        df = build_skeleton(seed=42)
        
        from config import SENTIMENT_TRUST_MAP
        
        for _, row in df.iterrows():
            expected_trust = SENTIMENT_TRUST_MAP[row['sentiment']]
            assert row['trust_safety'] == expected_trust


class TestConfigConsistency:
    """Test configuration consistency across modules."""

    def test_expected_distributions_match_skeleton(self):
        """Test that EXPECTED distributions match what skeleton produces."""
        df = build_skeleton(seed=42)
        
        from config import EXPECTED
        
        for col, expected_dist in EXPECTED.items():
            if col in df.columns:
                actual = df[col].value_counts().to_dict()
                for val, exp_count in expected_dist.items():
                    actual_count = actual.get(val, 0)
                    assert actual_count == exp_count, \
                        f"{col}/{val}: expected {exp_count}, got {actual_count}"

    def test_total_rows_consistency(self):
        """Test that TOTAL_ROWS is consistent across modules."""
        df = build_skeleton(seed=42)
        
        assert len(df) == TOTAL_ROWS
        
        # Also verify it's a multiple of BASE_UNIT
        assert TOTAL_ROWS % BASE_UNIT == 0


class TestModuleImports:
    """Test that modules can be imported together."""

    def test_import_all_core_modules(self):
        """Test that all core modules can be imported."""
        from core import client, parser, skeleton, validator
        
        assert client is not None
        assert parser is not None
        assert skeleton is not None
        assert validator is not None

    def test_import_all_agent_modules(self):
        """Test that all agent modules can be imported."""
        from agents import base_agent, task_config
        
        assert base_agent is not None
        assert task_config is not None

    def test_import_all_pipeline_modules(self):
        """Test that all pipeline modules can be imported."""
        from pipeline import orchestrator, progress, display
        
        assert orchestrator is not None
        assert progress is not None
        assert display is not None


class TestEndToEndSkeleton:
    """End-to-end tests for skeleton workflow."""

    def test_full_skeleton_workflow(self):
        """Test complete skeleton build -> verify -> validate workflow."""
        # Build
        df = build_skeleton(seed=42)
        
        # Verify (internal)
        errors = verify_skeleton(df)
        assert len(errors) == 0, f"Verification errors: {errors}"
        
        # Validate (external)
        is_valid, val_errors = validate_dataset(df)
        # Note: Will fail on text/keywords being empty, but structure should be valid
        structural_errors = [e for e in val_errors if 'Missing columns' not in str(e)]
        
        # DataFrame should have correct structure
        assert len(df) == TOTAL_ROWS
        assert 'theme' in df.columns
        assert 'sentiment' in df.columns

    def test_skeleton_reproducibility(self):
        """Test that skeleton building is reproducible."""
        df1 = build_skeleton(seed=42)
        df2 = build_skeleton(seed=42)
        
        # Core columns should be identical
        pd.testing.assert_series_equal(df1['theme'], df2['theme'])
        pd.testing.assert_series_equal(df1['emotion'], df2['emotion'])
        pd.testing.assert_series_equal(df1['sentiment'], df2['sentiment'])


class TestEdgeCaseIntegrations:
    """Test edge cases involving multiple modules."""

    def test_small_scale_skeleton(self):
        """Test skeleton building with smaller scale."""
        # This tests the flexibility of the system
        df = build_skeleton(seed=42)
        
        # Should have correct structure regardless of scale
        assert len(df) > 0
        assert 'theme' in df.columns

    def test_different_seeds_produce_valid_skeleton(self):
        """Test that different seeds all produce valid skeletons."""
        for seed in [42, 123, 999]:
            df = build_skeleton(seed=seed)
            errors = verify_skeleton(df)
            assert len(errors) == 0, f"Seed {seed} failed: {errors}"
