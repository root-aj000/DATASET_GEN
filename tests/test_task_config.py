# tests/test_task_config.py
"""
Unit tests for agents/task_config.py - TaskConfig and TaskRegistry.
"""

import os
import sys
import pytest
from dataclasses import fields

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.task_config import TaskConfig, TaskRegistry


class TestTaskConfigInit:
    """Test TaskConfig initialization."""

    def test_init_basic(self):
        """Test basic initialization."""
        task = TaskConfig(
            name='test_task',
            output_columns=['text'],
        )
        
        assert task.name == 'test_task'
        assert task.output_columns == ['text']

    def test_init_sets_primary_column(self):
        """Test that primary_column is set to first output column."""
        task = TaskConfig(
            name='test',
            output_columns=['text', 'keywords'],
        )
        
        assert task.primary_column == 'text'

    def test_init_explicit_primary_column(self):
        """Test explicit primary_column override."""
        task = TaskConfig(
            name='test',
            output_columns=['text', 'keywords'],
            primary_column='keywords',
        )
        
        assert task.primary_column == 'keywords'

    def test_init_default_min_length(self):
        """Test default min_length value."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
        )
        
        assert task.min_length == 10

    def test_init_custom_min_length(self):
        """Test custom min_length value."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
            min_length=50,
        )
        
        assert task.min_length == 50

    def test_init_default_prompts(self):
        """Test default prompt values."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
        )
        
        assert task.system_prompt == ''
        assert task.system_prompt_single == ''

    def test_init_deduplicate_default(self):
        """Test default deduplicate value."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
        )
        
        assert task.deduplicate is True


class TestTaskConfigValidation:
    """Test TaskConfig validation."""

    def test_validation_requires_output_columns(self):
        """Test that output_columns is required."""
        with pytest.raises(ValueError):
            TaskConfig(
                name='invalid',
                output_columns=[],
            )

    def test_validation_primary_column_in_output_columns(self):
        """Test that primary_column must be in output_columns."""
        with pytest.raises(ValueError):
            TaskConfig(
                name='invalid',
                output_columns=['text'],
                primary_column='missing',
            )

    def test_validation_accepts_valid_config(self):
        """Test that valid config passes validation."""
        task = TaskConfig(
            name='valid',
            output_columns=['text', 'keywords'],
        )
        
        assert task.name == 'valid'
        assert len(task.output_columns) == 2


class TestTaskConfigPrompts:
    """Test TaskConfig prompt configuration."""

    def test_batch_prompt_builder(self):
        """Test batch_prompt_builder assignment."""
        def builder(rows):
            return "prompt"
        
        task = TaskConfig(
            name='test',
            output_columns=['text'],
            batch_prompt_builder=builder,
        )
        
        assert task.batch_prompt_builder is builder

    def test_single_prompt_builder(self):
        """Test single_prompt_builder assignment."""
        def builder(row, variation):
            return "prompt"
        
        task = TaskConfig(
            name='test',
            output_columns=['text'],
            single_prompt_builder=builder,
        )
        
        assert task.single_prompt_builder is builder

    def test_fallback_builder(self):
        """Test fallback_builder assignment."""
        def builder(row):
            return {'text': 'fallback'}
        
        task = TaskConfig(
            name='test',
            output_columns=['text'],
            fallback_builder=builder,
        )
        
        assert task.fallback_builder is builder

    def test_get_system_prompt_single(self):
        """Test get_system_prompt_single method."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
            system_prompt='base prompt',
            system_prompt_single='single prompt',
        )
        
        assert task.get_system_prompt_single() == 'single prompt'

    def test_get_system_prompt_single_fallback(self):
        """Test get_system_prompt_single falls back to base."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
            system_prompt='base prompt',
        )
        
        assert task.get_system_prompt_single() == 'base prompt'


class TestTaskConfigTemperature:
    """Test TaskConfig temperature configuration."""

    def test_temperature_none_by_default(self):
        """Test temperature is None by default."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
        )
        
        assert task.temperature is None

    def test_temperature_override(self):
        """Test temperature override."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
            temperature=0.8,
        )
        
        assert task.temperature == 0.8

    def test_max_retries_override(self):
        """Test max_retries override."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
            max_retries=5,
        )
        
        assert task.max_retries == 5

    def test_retry_delay_override(self):
        """Test retry_delay override."""
        task = TaskConfig(
            name='test',
            output_columns=['text'],
            retry_delay=2.0,
        )
        
        assert task.retry_delay == 2.0


class TestTaskRegistry:
    """Test TaskRegistry functionality."""

    def setup_method(self):
        """Clear registry before each test."""
        TaskRegistry._tasks = {}

    def test_register_task(self):
        """Test registering a task."""
        task = TaskConfig(
            name='registered_task',
            output_columns=['text'],
        )
        
        TaskRegistry.register(task)
        
        assert 'registered_task' in TaskRegistry._tasks

    def test_get_registered_task(self):
        """Test getting a registered task."""
        task = TaskConfig(
            name='get_task',
            output_columns=['text'],
        )
        
        TaskRegistry.register(task)
        
        retrieved = TaskRegistry.get('get_task')
        
        assert retrieved is task

    def test_get_unregistered_task(self):
        """Test getting an unregistered task."""
        retrieved = TaskRegistry.get('nonexistent')
        
        assert retrieved is None

    def test_list_tasks(self):
        """Test listing registered tasks."""
        TaskRegistry._tasks = {}  # Clear
        
        task1 = TaskConfig(name='task1', output_columns=['text'])
        task2 = TaskConfig(name='task2', output_columns=['text'])
        
        TaskRegistry.register(task1)
        TaskRegistry.register(task2)
        
        tasks = TaskRegistry.list_tasks()
        
        assert 'task1' in tasks
        assert 'task2' in tasks
        assert len(tasks) == 2

    def test_all_returns_copy(self):
        """Test that all() returns a copy."""
        TaskRegistry._tasks = {}  # Clear
        
        task = TaskConfig(name='copy_test', output_columns=['text'])
        TaskRegistry.register(task)
        
        all_tasks = TaskRegistry.all()
        
        assert all_tasks is not TaskRegistry._tasks
        assert 'copy_test' in all_tasks

    def test_registry_isolation(self):
        """Test that registry maintains separate tasks."""
        TaskRegistry._tasks = {}  # Clear
        
        task1 = TaskConfig(name='iso1', output_columns=['text'])
        task2 = TaskConfig(name='iso2', output_columns=['keywords'])
        
        TaskRegistry.register(task1)
        TaskRegistry.register(task2)
        
        # Get both tasks
        got1 = TaskRegistry.get('iso1')
        got2 = TaskRegistry.get('iso2')
        
        assert got1.output_columns == ['text']
        assert got2.output_columns == ['keywords']


class TestTaskConfigEdgeCases:
    """Test edge cases for TaskConfig."""

    def test_multiple_output_columns(self):
        """Test task with multiple output columns."""
        task = TaskConfig(
            name='multi',
            output_columns=['text', 'keywords', 'summary'],
        )
        
        assert len(task.output_columns) == 3
        assert task.primary_column == 'text'

    def test_empty_system_prompt(self):
        """Test task with empty system prompt."""
        task = TaskConfig(
            name='empty_prompt',
            output_columns=['text'],
            system_prompt='',
        )
        
        assert task.system_prompt == ''

    def test_callable_builders(self):
        """Test task with callable builders."""
        def batch_fn(rows):
            return f"Batch: {len(rows)}"
        
        def single_fn(row, var):
            return f"Single: {var}"
        
        def fallback_fn(row):
            return {'text': 'fallback'}
        
        task = TaskConfig(
            name='callables',
            output_columns=['text'],
            batch_prompt_builder=batch_fn,
            single_prompt_builder=single_fn,
            fallback_builder=fallback_fn,
        )
        
        # Test callables work
        assert task.batch_prompt_builder([{'id': 1}]) == "Batch: 1"
        assert task.single_prompt_builder({'id': 1}, 0) == "Single: 0"
        assert task.fallback_builder({'id': 1}) == {'text': 'fallback'}

    def test_deduplicate_false(self):
        """Test task with deduplicate=False."""
        task = TaskConfig(
            name='no_dedup',
            output_columns=['text'],
            deduplicate=False,
        )
        
        assert task.deduplicate is False


class TestTaskConfigDataclassFields:
    """Test that all expected dataclass fields exist."""

    def test_all_fields_exist(self):
        """Test that all expected fields are present."""
        task = TaskConfig(
            name='field_test',
            output_columns=['text'],
        )
        
        expected_fields = [
            'name', 'output_columns', 'primary_column', 'min_length',
            'system_prompt', 'system_prompt_single',
            'batch_prompt_builder', 'single_prompt_builder', 'fallback_builder',
            'deduplicate', 'temperature', 'max_retries', 'retry_delay',
        ]
        
        for field in expected_fields:
            assert hasattr(task, field)
