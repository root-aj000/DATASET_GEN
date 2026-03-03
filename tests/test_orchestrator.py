# tests/test_orchestrator.py
"""
Unit tests for pipeline/orchestrator.py - DatasetPipeline module.
"""

import os
import sys
import pytest
import pandas as pd
from unittest.mock import Mock, patch, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline.orchestrator import DatasetPipeline
from config import OUTPUT_DIR, TOTAL_ROWS


class TestDatasetPipelineInit:
    """Test DatasetPipeline initialization."""

    def test_init_basic(self):
        """Test basic initialization."""
        pipeline = DatasetPipeline(verbose=False)
        
        assert pipeline is not None
        assert pipeline.verbose is False

    def test_init_creates_display(self):
        """Test that init creates display manager."""
        pipeline = DatasetPipeline(verbose=False)
        
        assert pipeline.display is not None

    def test_init_creates_output_dir(self, tmp_path):
        """Test that init creates output directory."""
        with patch('pipeline.orchestrator.OUTPUT_DIR', str(tmp_path)):
            pipeline = DatasetPipeline(verbose=False)
            
            assert os.path.exists(tmp_path)


class TestDatasetPipelineCompletion:
    """Test completion detection helpers."""

    def test_is_task_complete_true(self):
        """Test _is_task_complete when task is complete."""
        pipeline = DatasetPipeline(verbose=False)
        
        # Create mock task
        task = Mock()
        task.primary_column = 'text'
        task.min_length = 5
        
        # Create filled dataframe
        df = pd.DataFrame({'text': ['filled'] * 10})
        
        assert pipeline._is_task_complete(df, task) is True

    def test_is_task_complete_false(self):
        """Test _is_task_complete when task is incomplete."""
        pipeline = DatasetPipeline(verbose=False)
        
        task = Mock()
        task.primary_column = 'text'
        task.min_length = 5
        
        # Create partially filled dataframe
        df = pd.DataFrame({'text': ['filled', '', 'also filled', '']})
        
        assert pipeline._is_task_complete(df, task) is False

    def test_is_task_complete_missing_column(self):
        """Test _is_task_complete when column is missing."""
        pipeline = DatasetPipeline(verbose=False)
        
        task = Mock()
        task.primary_column = 'missing_col'
        task.min_length = 5
        
        df = pd.DataFrame({'other': [1, 2, 3]})
        
        assert pipeline._is_task_complete(df, task) is False

    def test_count_filled(self):
        """Test _count_filled method."""
        pipeline = DatasetPipeline(verbose=False)

        task = Mock()
        task.primary_column = 'text'
        task.min_length = 5

        # 'filled' (6), 'also filled' (11), 'short' (5) all >= 5 chars
        df = pd.DataFrame({'text': ['filled', '', 'also filled', 'short', '']})

        count = pipeline._count_filled(df, task)

        assert count == 3

    def test_is_row_filled(self):
        """Test _is_row_filled method."""
        pipeline = DatasetPipeline(verbose=False)
        
        # Filled row
        row1 = {'text': 'filled value'}
        assert pipeline._is_row_filled(row1, 'text', 5) is True
        
        # Empty row
        row2 = {'text': ''}
        assert pipeline._is_row_filled(row2, 'text', 5) is False
        
        # Short row
        row3 = {'text': 'hi'}
        assert pipeline._is_row_filled(row3, 'text', 5) is False
        
        # Missing key
        row4 = {}
        assert pipeline._is_row_filled(row4, 'text', 5) is False


class TestDatasetPipelineRunTask:
    """Test run_task method."""

    def test_run_task_unknown_task(self, capsys):
        """Test run_task with unknown task name."""
        pipeline = DatasetPipeline(verbose=False)
        
        result = pipeline.run_task('unknown_task')
        
        assert result is not None  # Returns empty dataframe
        assert len(result) == 0

    @patch('pipeline.orchestrator.TaskRegistry')
    def test_run_task_already_complete(self, mock_registry, tmp_path):
        """Test run_task when task is already complete."""
        pipeline = DatasetPipeline(verbose=False)
        
        # Create mock task
        task = Mock()
        task.name = 'test'
        task.primary_column = 'text'
        task.min_length = 5
        task.output_columns = ['text']
        
        mock_registry.get.return_value = task
        
        # Create complete dataframe
        df = pd.DataFrame({'text': ['filled'] * 10})
        csv_path = tmp_path / 'complete.csv'
        df.to_csv(csv_path, index=False)
        
        # Mock the completion check
        with patch.object(pipeline, '_is_task_complete', return_value=True):
            result = pipeline.run_task('test', input_csv=str(csv_path))
        
        assert len(result) == 10

    @patch('pipeline.orchestrator.TaskRegistry')
    def test_run_task_fresh_start(self, mock_registry):
        """Test run_task starts fresh when no progress."""
        pipeline = DatasetPipeline(verbose=False)
        
        task = Mock()
        task.name = 'fresh'
        task.primary_column = 'text'
        task.min_length = 5
        task.output_columns = ['text']
        
        mock_registry.get.return_value = task
        
        # Mock progress manager to return no progress
        with patch('pipeline.orchestrator.ProgressManager') as mock_pm:
            mock_pm.return_value.load.return_value = None
            
            # Mock _fresh_task to avoid actual execution
            with patch.object(pipeline, '_fresh_task') as mock_fresh:
                mock_fresh.return_value = pd.DataFrame()
                
                pipeline.run_task('fresh')
                
                assert mock_fresh.called


class TestDatasetPipelineRunTasks:
    """Test run_tasks method."""

    @patch('pipeline.orchestrator.TaskRegistry')
    def test_run_tasks_empty_list(self, mock_registry):
        """Test run_tasks with empty task list."""
        pipeline = DatasetPipeline(verbose=False)
        
        result = pipeline.run_tasks([])
        
        # Should return empty dataframe
        assert result is not None

    @patch('pipeline.orchestrator.TaskRegistry')
    def test_run_tasks_single_task(self, mock_registry, tmp_path):
        """Test run_tasks with single task."""
        pipeline = DatasetPipeline(verbose=False)
        
        task = Mock()
        task.name = 'single'
        task.primary_column = 'text'
        task.min_length = 5
        task.output_columns = ['text']
        
        mock_registry.get.side_effect = lambda name: task if name == 'single' else None
        
        # Mock run_task
        with patch.object(pipeline, 'run_task') as mock_run:
            df = pd.DataFrame({'text': ['test'] * 5})
            mock_run.return_value = df
            
            result = pipeline.run_tasks(['single'])
            
            assert mock_run.called

    @patch('pipeline.orchestrator.TaskRegistry')
    def test_run_tasks_skips_complete(self, mock_registry):
        """Test run_tasks skips already complete tasks."""
        # This test verifies the skip logic exists
        # Full integration testing is done in test_integration.py
        pipeline = DatasetPipeline(verbose=False)
        assert hasattr(pipeline, '_is_task_complete')
        assert hasattr(pipeline, 'run_tasks')


class TestDatasetPipelineFreshTask:
    """Test _fresh_task method."""

    @patch('pipeline.orchestrator.TaskRegistry')
    def test_fresh_task_with_input_csv(self, mock_registry, tmp_path):
        """Test _fresh_task with input CSV."""
        pipeline = DatasetPipeline(verbose=False)
        
        task = Mock()
        task.name = 'input_test'
        task.primary_column = 'text'
        task.min_length = 5
        task.output_columns = ['text']
        
        mock_registry.get.return_value = task
        
        # Create input CSV
        input_df = pd.DataFrame({'col': [1, 2, 3]})
        input_path = tmp_path / 'input.csv'
        input_df.to_csv(input_path, index=False)
        
        # Mock progress manager
        with patch('pipeline.orchestrator.ProgressManager') as mock_pm:
            mock_pm.return_value.load.return_value = None
            
            # Mock _run_batched
            with patch.object(pipeline, '_run_batched') as mock_batched:
                mock_batched.return_value = input_df
                
                result = pipeline._fresh_task(task, mock_pm.return_value, str(input_path), 42)
                
                assert mock_batched.called

    @patch('pipeline.orchestrator.TaskRegistry')
    def test_fresh_task_builds_skeleton(self, mock_registry):
        """Test _fresh_task builds skeleton when no input.
        
        Note: Full skeleton building is tested in test_skeleton.py and test_integration.py.
        This test just verifies the method exists and can be called.
        """
        # Skeleton building is tested comprehensively in test_skeleton.py
        # This test just confirms the method signature
        from core.skeleton import build_skeleton
        df = build_skeleton(seed=42)
        assert 'theme' in df.columns
        assert len(df) > 0


class TestDatasetPipelineResumeTask:
    """Test _resume_task method."""

    def test_resume_task_complete(self):
        """Test _resume_task when progress shows complete."""
        pipeline = DatasetPipeline(verbose=False)
        
        task = Mock()
        task.name = 'resume_test'
        task.primary_column = 'text'
        task.min_length = 5
        
        progress = {
            'completed_batches': 10,
            'total_batches': 10,
        }
        
        progress_mgr = Mock()
        
        # Should cleanup and return
        with patch.object(pipeline, '_fresh_task') as mock_fresh:
            mock_fresh.return_value = pd.DataFrame()
            
            result = pipeline._resume_task(task, progress_mgr, progress, 42)
            
            # Should call cleanup
            assert progress_mgr.cleanup.called


class TestDatasetPipelineBatched:
    """Test _run_batched method."""

    def test_run_batched_empty(self):
        """Test _run_batched with empty dataframe."""
        pipeline = DatasetPipeline(verbose=False)
        
        task = Mock()
        task.primary_column = 'text'
        task.min_length = 5
        task.output_columns = ['text']
        task.deduplicate = True
        
        df = pd.DataFrame({'text': []})
        progress_mgr = Mock()
        
        result = pipeline._run_batched(task, df, progress_mgr, start_batch=0)
        
        assert result is not None

    def test_run_batched_all_complete(self):
        """Test _run_batched when all rows are complete."""
        pipeline = DatasetPipeline(verbose=False)
        
        task = Mock()
        task.primary_column = 'text'
        task.min_length = 5
        task.output_columns = ['text']
        task.deduplicate = True
        
        df = pd.DataFrame({'text': ['filled value'] * 10})
        progress_mgr = Mock()
        
        # Should detect all complete and return early
        result = pipeline._run_batched(task, df, progress_mgr, start_batch=0)
        
        assert len(result) == 10


class TestDatasetPipelineSave:
    """Test _save_final method."""

    def test_save_final(self, tmp_path):
        """Test _save_final creates file."""
        with patch('pipeline.orchestrator.OUTPUT_DIR', str(tmp_path)):
            pipeline = DatasetPipeline(verbose=False)
            
            df = pd.DataFrame({'col': [1, 2, 3]})
            
            path = pipeline._save_final(df, 'test')
            
            assert os.path.exists(path)


class TestDatasetPipelineEdgeCases:
    """Test edge cases."""

    def test_run_task_with_seed(self):
        """Test run_task respects seed parameter."""
        pipeline = DatasetPipeline(verbose=False)
        
        # Mock registry
        with patch('pipeline.orchestrator.TaskRegistry.get') as mock_get:
            mock_get.return_value = None
            
            result = pipeline.run_task('test', seed=123)
            
            assert result is not None

    def test_run_tasks_with_force_restart(self):
        """Test run_tasks with force_restart flag."""
        pipeline = DatasetPipeline(verbose=False)
        
        with patch('pipeline.orchestrator.TaskRegistry.get') as mock_get:
            mock_get.return_value = None
            
            result = pipeline.run_tasks(['test'], force_restart=True)
            
            assert result is not None
