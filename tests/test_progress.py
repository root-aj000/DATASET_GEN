# tests/test_progress.py
"""
Unit tests for pipeline/progress.py - ProgressManager module.
"""

import os
import sys
import pytest
import json
import pandas as pd
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline.progress import ProgressManager
from config import OUTPUT_DIR, TOTAL_ROWS, TEXT_BATCH_SIZE, MODEL_NAME


class TestProgressManagerInit:
    """Test ProgressManager initialization."""

    def test_init_creates_paths(self, tmp_path):
        """Test that init creates file paths."""
        task_name = 'test_task'
        
        # Use temp directory
        original_output = OUTPUT_DIR
        import config
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager(task_name)
            
            assert 'test_task' in pm.progress_file
            assert 'test_task' in pm.progress_csv
        finally:
            config.OUTPUT_DIR = original_output

    def test_init_creates_directory(self, tmp_path):
        """Test that init creates output directory."""
        task_name = 'test_task'
        
        original_output = OUTPUT_DIR
        import config
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager(task_name)
            
            assert os.path.exists(tmp_path)
        finally:
            config.OUTPUT_DIR = original_output


class TestProgressManagerSave:
    """Test ProgressManager save functionality."""

    def test_save_creates_files(self, tmp_path):
        """Test that save creates JSON and CSV files."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('save_test')
            
            # Create test dataframe
            df = pd.DataFrame({'col1': [1, 2], 'col2': ['a', 'b']})
            
            pm.save(df, completed_batches=1, total_batches=10, primary_column='col1')
            
            assert os.path.exists(pm.progress_file)
            assert os.path.exists(pm.progress_csv)
        finally:
            config.OUTPUT_DIR = original_output

    def test_save_json_content(self, tmp_path):
        """Test that save creates correct JSON content."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('json_test')
            
            df = pd.DataFrame({'col1': [1, 2]})
            
            pm.save(df, completed_batches=3, total_batches=10, primary_column='col1')
            
            with open(pm.progress_file, 'r') as f:
                data = json.load(f)
            
            assert data['task_name'] == 'json_test'
            assert data['completed_batches'] == 3
            assert data['total_batches'] == 10
        finally:
            config.OUTPUT_DIR = original_output

    def test_save_csv_content(self, tmp_path):
        """Test that save creates correct CSV content."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('csv_test')
            
            df = pd.DataFrame({'col1': [1, 2, 3], 'col2': ['a', 'b', 'c']})
            
            pm.save(df, completed_batches=1, total_batches=5, primary_column='col1')
            
            loaded_df = pd.read_csv(pm.progress_csv)
            
            assert len(loaded_df) == 3
            assert list(loaded_df['col1']) == [1, 2, 3]
        finally:
            config.OUTPUT_DIR = original_output

    def test_save_counts_filled_rows(self, tmp_path):
        """Test that save correctly counts filled rows."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('count_test')
            
            df = pd.DataFrame({'text': ['filled', '', 'also filled']})
            
            pm.save(df, completed_batches=1, total_batches=5, primary_column='text', min_length=3)
            
            with open(pm.progress_file, 'r') as f:
                data = json.load(f)
            
            assert data['completed_rows'] == 2  # Two filled rows
        finally:
            config.OUTPUT_DIR = original_output


class TestProgressManagerLoad:
    """Test ProgressManager load functionality."""

    def test_load_nonexistent(self, tmp_path):
        """Test loading when no progress exists."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('nonexistent')
            
            result = pm.load()
            
            assert result is None
        finally:
            config.OUTPUT_DIR = original_output

    def test_load_existing(self, tmp_path):
        """Test loading existing progress."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('load_test')
            
            # First save
            df = pd.DataFrame({'col': [1, 2]})
            pm.save(df, completed_batches=2, total_batches=10, primary_column='col')
            
            # Then load
            result = pm.load()
            
            assert result is not None
            assert result['task_name'] == 'load_test'
            assert result['completed_batches'] == 2
        finally:
            config.OUTPUT_DIR = original_output

    def test_load_wrong_task(self, tmp_path):
        """Test loading progress for wrong task."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            # Save with one task name
            pm1 = ProgressManager('task_a')
            df = pd.DataFrame({'col': [1]})
            pm1.save(df, completed_batches=1, total_batches=5, primary_column='col')
            
            # Try to load with different task name
            pm2 = ProgressManager('task_b')
            result = pm2.load()
            
            assert result is None
        finally:
            config.OUTPUT_DIR = original_output

    def test_load_complete_task(self, tmp_path):
        """Test loading progress when task is complete."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('complete_test')
            
            df = pd.DataFrame({'col': [1, 2]})
            
            # Save as complete
            pm.save(df, completed_batches=10, total_batches=10, primary_column='col')
            
            # Load should return None for complete task
            result = pm.load()
            
            assert result is None
        finally:
            config.OUTPUT_DIR = original_output


class TestProgressManagerLoadDataframe:
    """Test ProgressManager load_dataframe functionality."""

    def test_load_dataframe_exists(self, tmp_path):
        """Test loading dataframe when file exists."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('df_test')
            
            original_df = pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']})
            pm.save(original_df, completed_batches=1, total_batches=5, primary_column='a')
            
            loaded_df = pm.load_dataframe()
            
            assert len(loaded_df) == 2
            assert list(loaded_df['a']) == [1, 2]
        finally:
            config.OUTPUT_DIR = original_output

    def test_load_dataframe_not_exists(self, tmp_path):
        """Test loading dataframe when file doesn't exist."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('no_df')
            
            result = pm.load_dataframe()
            
            assert result is None
        finally:
            config.OUTPUT_DIR = original_output


class TestProgressManagerCleanup:
    """Test ProgressManager cleanup functionality."""

    def test_cleanup_removes_files(self, tmp_path):
        """Test that cleanup removes progress files."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('cleanup_test')
            
            # Create files
            df = pd.DataFrame({'col': [1]})
            pm.save(df, completed_batches=1, total_batches=5, primary_column='col')
            
            assert os.path.exists(pm.progress_file)
            assert os.path.exists(pm.progress_csv)
            
            # Cleanup
            pm.cleanup()
            
            assert not os.path.exists(pm.progress_file)
            assert not os.path.exists(pm.progress_csv)
        finally:
            config.OUTPUT_DIR = original_output

    def test_cleanup_no_files(self, tmp_path):
        """Test cleanup when no files exist."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('no_cleanup')
            
            # Should not raise error
            pm.cleanup()
        finally:
            config.OUTPUT_DIR = original_output


class TestProgressManagerDisplay:
    """Test ProgressManager display functionality."""

    def test_display_progress(self, capsys, tmp_path):
        """Test displaying progress info."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('display_test')
            
            df = pd.DataFrame({'col': [1, 2, 3]})
            pm.save(df, completed_batches=2, total_batches=10, primary_column='col')
            
            progress = pm.load()
            
            # Should not raise error
            pm.display_progress(progress)
        finally:
            config.OUTPUT_DIR = original_output


class TestProgressManagerEdgeCases:
    """Test edge cases for ProgressManager."""

    def test_special_characters_in_task_name(self, tmp_path):
        """Test handling of special characters in task name."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('task_with_special-chars')
            
            df = pd.DataFrame({'col': [1]})
            pm.save(df, completed_batches=1, total_batches=5, primary_column='col')
            
            assert os.path.exists(pm.progress_file)
        finally:
            config.OUTPUT_DIR = original_output

    def test_large_dataframe(self, tmp_path):
        """Test handling of large dataframes."""
        import config
        original_output = config.OUTPUT_DIR
        config.OUTPUT_DIR = str(tmp_path)
        
        try:
            pm = ProgressManager('large_df')
            
            df = pd.DataFrame({
                'col1': range(1000),
                'col2': [f'text_{i}' for i in range(1000)]
            })
            
            pm.save(df, completed_batches=1, total_batches=10, primary_column='col1')
            
            loaded_df = pm.load_dataframe()
            
            assert len(loaded_df) == 1000
        finally:
            config.OUTPUT_DIR = original_output
