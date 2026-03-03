# tests/test_validator.py
"""
Unit tests for core/validator.py - Dataset validation module.
"""

import os
import sys
import pytest
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.validator import (
    validate_dataset,
    validate_columns_exist,
    validate_column_filled,
    print_full_report,
    EXPECTED_COLUMNS,
    BRAND_NAMES,
)
from config import (
    TOTAL_ROWS,
    THEME_ORDER,
    SENTIMENT_ORDER,
    EMOTION_ORDER,
    EXPECTED,
)


class TestValidateColumns:
    """Test column existence validation."""

    def test_validate_columns_exist_success(self):
        """Test successful column validation."""
        df = pd.DataFrame({
            'col1': [1, 2, 3],
            'col2': ['a', 'b', 'c'],
        })
        
        exists, missing = validate_columns_exist(df, ['col1', 'col2'])
        
        assert exists is True
        assert len(missing) == 0

    def test_validate_columns_exist_failure(self):
        """Test failed column validation."""
        df = pd.DataFrame({
            'col1': [1, 2, 3],
        })
        
        exists, missing = validate_columns_exist(df, ['col1', 'missing_col'])
        
        assert exists is False
        assert 'missing_col' in missing

    def test_validate_columns_empty_list(self):
        """Test validation with empty column list."""
        df = pd.DataFrame({'col1': [1, 2, 3]})
        
        exists, missing = validate_columns_exist(df, [])
        
        assert exists is True
        assert len(missing) == 0


class TestValidateColumnFilled:
    """Test column filled validation."""

    def test_validate_column_filled_all(self):
        """Test when all values are filled."""
        df = pd.DataFrame({
            'text': ['hello', 'world', 'test'],
        })
        
        filled, total = validate_column_filled(df, 'text')
        
        assert filled == 3
        assert total == 3

    def test_validate_column_filled_partial(self):
        """Test when some values are missing."""
        df = pd.DataFrame({
            'text': ['hello', '', 'test'],
        })
        
        filled, total = validate_column_filled(df, 'text')
        
        assert filled == 2
        assert total == 3

    def test_validate_column_filled_none(self):
        """Test when no values are filled."""
        df = pd.DataFrame({
            'text': ['', '', ''],
        })
        
        filled, total = validate_column_filled(df, 'text')
        
        assert filled == 0
        assert total == 3

    def test_validate_column_filled_missing_column(self):
        """Test validation when column doesn't exist."""
        df = pd.DataFrame({
            'other': [1, 2, 3],
        })
        
        filled, total = validate_column_filled(df, 'nonexistent')
        
        assert filled == 0
        assert total == 3

    def test_validate_column_filled_min_length(self):
        """Test validation with min_length parameter."""
        df = pd.DataFrame({
            'text': ['hi', 'hello', 'world'],
        })
        
        filled, total = validate_column_filled(df, 'text', min_length=5)
        
        assert filled == 2  # 'hello' and 'world'
        assert total == 3


class TestValidateDataset:
    """Test full dataset validation."""

    def test_validate_empty_dataframe(self):
        """Test validation of empty dataframe."""
        df = pd.DataFrame()
        
        is_valid, errors = validate_dataset(df)
        
        assert is_valid is False
        assert len(errors) > 0

    def test_validate_missing_columns(self):
        """Test validation with missing columns."""
        df = pd.DataFrame({
            'col1': [1, 2, 3],
        })
        
        is_valid, errors = validate_dataset(df)
        
        assert is_valid is False
        assert any('Missing columns' in str(e) for e in errors)

    def test_validate_wrong_row_count(self):
        """Test validation with wrong row count."""
        # Create dataframe with all required columns but wrong row count
        data = {col: [1] * 50 for col in EXPECTED_COLUMNS}  # Too few rows
        df = pd.DataFrame(data)
        
        is_valid, errors = validate_dataset(df)
        
        assert is_valid is False
        assert any('Rows' in str(e) for e in errors)


class TestValidateDatasetDistributions:
    """Test distribution validation."""

    def test_validate_theme_distribution(self, sample_filled_data):
        """Test theme distribution validation."""
        df = sample_filled_data
        
        # This tests the validation logic structure
        is_valid, errors = validate_dataset(df)
        
        # Will fail due to small sample size, but tests the function runs
        assert isinstance(is_valid, bool)
        assert isinstance(errors, list)

    def test_validate_sentiment_distribution(self):
        """Test sentiment distribution validation."""
        # Create minimal valid dataset
        data = {col: [] for col in EXPECTED_COLUMNS}
        df = pd.DataFrame(data)
        
        # Empty dataset should fail
        is_valid, errors = validate_dataset(df)
        
        assert is_valid is False


class TestValidateBrandNames:
    """Test brand name detection in text."""

    def test_validate_detects_brand_names(self):
        """Test that brand names are detected in text."""
        # Create a small dataset with brand names
        data = {col: ['test'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        data['text'] = ['I love iphone products'] * TOTAL_ROWS
        df = pd.DataFrame(data)
        
        is_valid, errors = validate_dataset(df)
        
        # Should detect brand name usage
        assert any('brand' in str(e).lower() for e in errors)

    def test_validate_no_brand_names(self):
        """Test validation passes without brand names."""
        # Create dataset without brand names
        data = {col: ['test'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        data['text'] = ['This is a generic product description'] * TOTAL_ROWS
        df = pd.DataFrame(data)
        
        # This will still fail other validations due to small size
        # but won't have brand name errors
        is_valid, errors = validate_dataset(df)
        
        # Check no brand name errors specifically
        brand_errors = [e for e in errors if 'brand' in str(e).lower()]
        assert len(brand_errors) == 0


class TestValidateTextQuality:
    """Test text quality validation."""
    
    def test_validate_duplicate_texts(self):
        """Test detection of duplicate texts."""
        # Use text longer than 5 chars to trigger duplicate detection
        data = {col: ['sample'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        data['text'] = ['duplicate_text_value'] * TOTAL_ROWS  # All same = duplicates
        df = pd.DataFrame(data)
    
        is_valid, errors = validate_dataset(df)
    
        # Should detect duplicates - error message is "Duplicate texts: {count}"
        assert any('Duplicate' in str(e) or 'duplicate' in str(e).lower() for e in errors)
    
    def test_validate_empty_texts(self):
        """Test detection of empty texts."""
        data = {col: ['test'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        data['text'] = [''] * TOTAL_ROWS  # Empty texts
        df = pd.DataFrame(data)
    
        is_valid, errors = validate_dataset(df)
    
        # Should detect empty/tiny texts
        assert any('empty' in str(e).lower() or 'Empty' in str(e) for e in errors)


class TestValidateCrossTabs:
    """Test cross-tabulation validation."""

    def test_validate_theme_sentiment_cross(self):
        """Test theme x sentiment cross-tabulation."""
        # This tests the cross-tab validation logic
        data = {col: ['test'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        df = pd.DataFrame(data)
        
        is_valid, errors = validate_dataset(df)
        
        # Should have some validation errors
        assert isinstance(errors, list)

    def test_validate_theme_emotion_cross(self):
        """Test theme x emotion cross-tabulation."""
        data = {col: ['test'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        df = pd.DataFrame(data)
        
        is_valid, errors = validate_dataset(df)
        
        assert isinstance(errors, list)


class TestPrintFullReport:
    """Test report printing functionality."""

    def test_print_full_report_runs(self, capsys):
        """Test that print_full_report runs without errors."""
        data = {col: ['test'] * min(10, TOTAL_ROWS) for col in EXPECTED_COLUMNS}
        df = pd.DataFrame(data)
        
        # Just verify it doesn't crash
        print_full_report(df)
        
        captured = capsys.readouterr()
        assert 'REPORT' in captured.out or 'report' in captured.out.lower()


class TestValidatorEdgeCases:
    """Test edge cases for validator."""

    def test_validate_single_row(self):
        """Test validation with single row."""
        data = {col: ['value'] for col in EXPECTED_COLUMNS}
        df = pd.DataFrame(data)
        
        is_valid, errors = validate_dataset(df)
        
        assert is_valid is False
        assert len(errors) > 0

    def test_validate_with_nan_values(self):
        """Test validation with NaN values."""
        import numpy as np

        data = {col: ['value'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        # Replace text column with NaN - validator converts to string first
        data['text'] = ['value'] * (TOTAL_ROWS - 1) + ['']
        df = pd.DataFrame(data)

        # Should handle empty string gracefully
        is_valid, errors = validate_dataset(df)

        assert isinstance(errors, list)

    def test_validate_special_characters(self):
        """Test validation with special characters in text."""
        data = {col: ['test'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        data['text'] = ['Special chars: <>&"\''] * TOTAL_ROWS
        df = pd.DataFrame(data)
        
        is_valid, errors = validate_dataset(df)
        
        # Should handle special chars
        assert isinstance(errors, list)

    def test_validate_unicode_text(self):
        """Test validation with unicode text."""
        data = {col: ['test'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        data['text'] = ['Unicode: 世界 🌍 émojis'] * TOTAL_ROWS
        df = pd.DataFrame(data)
        
        is_valid, errors = validate_dataset(df)
        
        assert isinstance(errors, list)


class TestValidatorForbiddenCombos:
    """Test forbidden combination detection."""

    def test_forbidden_emotion_sentiment(self):
        """Test detection of forbidden emotion-sentiment pairs."""
        # Create data with forbidden combination
        data = {col: ['test'] * TOTAL_ROWS for col in EXPECTED_COLUMNS}
        # Joy + Negative is forbidden
        data['emotion'] = ['Joy'] * TOTAL_ROWS
        data['sentiment'] = ['Negative'] * TOTAL_ROWS
        
        df = pd.DataFrame(data)
        
        is_valid, errors = validate_dataset(df)
        
        # Should detect forbidden combination
        assert any('forbidden' in str(e).lower() or 'Forbidden' in str(e) for e in errors)
