# tests/test_base_agent.py
"""
Unit tests for agents/base_agent.py - BaseAgent module.
"""

import os
import sys
import pytest
from unittest.mock import Mock, patch, MagicMock
from dataclasses import dataclass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.base_agent import BaseAgent
from agents.task_config import TaskConfig


@dataclass
class MockTaskConfig:
    """Mock task config for testing."""
    name: str = "test_task"
    output_columns: list = None
    primary_column: str = "text"
    min_length: int = 5
    system_prompt: str = "Test system prompt"
    system_prompt_single: str = ""
    batch_prompt_builder: callable = None
    single_prompt_builder: callable = None
    fallback_builder: callable = None
    deduplicate: bool = True
    temperature: float = None
    max_retries: int = None
    retry_delay: float = None
    
    def __post_init__(self):
        if self.output_columns is None:
            self.output_columns = ["text"]
    
    def get_system_prompt_single(self):
        return self.system_prompt_single or self.system_prompt


class TestBaseAgentInit:
    """Test BaseAgent initialization."""

    def test_init_basic(self):
        """Test basic initialization."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        assert agent.task.name == "test_task"
        assert agent.verbose is False

    def test_init_with_verbose(self):
        """Test initialization with verbose flag."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=True)
        
        assert agent.verbose is True

    def test_init_creates_client(self):
        """Test that agent creates a client."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        assert agent.client is not None

    def test_init_creates_parser(self):
        """Test that agent creates a parser."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        assert agent.parser is not None

    def test_init_deduplication_set(self):
        """Test deduplication tracking is initialized."""
        task = MockTaskConfig(deduplicate=True)
        agent = BaseAgent(task, verbose=False)
        
        assert agent._used_values is not None
        assert len(agent._used_values) == 0


class TestBaseAgentGenerate:
    """Test BaseAgent generate method."""

    def test_generate_empty_input(self):
        """Test generation with empty input."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        result = agent.generate([])
        
        assert result == []

    def test_generate_initializes_output_columns(self):
        """Test that generate initializes output columns."""
        task = MockTaskConfig(output_columns=['text', 'keywords'])
        agent = BaseAgent(task, verbose=False)
        
        rows = [{'id': 1}, {'id': 2}]
        
        # Mock all phases to return empty
        with patch.object(agent, '_phase_full'):
            with patch.object(agent, '_phase_retry'):
                with patch.object(agent, '_phase_micro'):
                    with patch.object(agent, '_phase_single'):
                        with patch.object(agent, '_phase_fallback'):
                            result = agent.generate(rows)
        
        # Check that output columns are initialized
        for row in result:
            assert 'text' in row
            assert 'keywords' in row

    def test_generate_executes_phases(self):
        """Test that generate executes all phases."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        rows = [{'id': 1}]
        
        with patch.object(agent, '_phase_full') as mock_full:
            with patch.object(agent, '_phase_retry') as mock_retry:
                with patch.object(agent, '_phase_micro') as mock_micro:
                    with patch.object(agent, '_phase_single') as mock_single:
                        with patch.object(agent, '_phase_fallback') as mock_fallback:
                            agent.generate(rows)
        
        assert mock_full.called
        # Other phases may or may not be called depending on results


class TestBaseAgentPhases:
    """Test BaseAgent phase implementations."""

    def test_phase_full_calls_batch(self):
        """Test phase 1 calls batch API."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        rows = [{'id': 1}]
        result = [row.copy() for row in rows]
        
        with patch.object(agent, '_call_batch') as mock_call:
            mock_call.return_value = []
            agent._phase_full(rows, result, 'test', 1)
        
        assert mock_call.called

    def test_phase_retry_finds_gaps(self):
        """Test phase 2 retries gaps."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        rows = [{'id': 1}]
        result = [row.copy() for row in rows]
        
        with patch.object(agent, '_find_gaps') as mock_gaps:
            with patch.object(agent, '_call_batch') as mock_call:
                mock_gaps.return_value = [0]
                mock_call.return_value = []
                agent._phase_retry(rows, result, 'test', 1)
        
        assert mock_gaps.called

    def test_phase_micro_batches(self):
        """Test phase 3 creates micro-batches."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        rows = [{'id': i} for i in range(10)]
        result = [row.copy() for row in rows]
        
        with patch.object(agent, '_find_gaps') as mock_gaps:
            mock_gaps.return_value = list(range(10))
            
            with patch.object(agent, '_call_batch') as mock_call:
                mock_call.return_value = []
                agent._phase_micro(rows, result, 'test', 10)
        
        # Should call batch for each micro-batch
        assert mock_call.called

    def test_phase_single_generation(self):
        """Test phase 4 single generation."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        rows = [{'id': 1}]
        result = [row.copy() for row in rows]
        
        with patch.object(agent, '_find_gaps') as mock_gaps:
            mock_gaps.return_value = [0]
            
            with patch.object(agent, '_single_generate') as mock_single:
                mock_single.return_value = None
                agent._phase_single(rows, result, 'test', 1)
        
        assert mock_gaps.called

    def test_phase_fallback(self):
        """Test phase 5 fallback."""
        task = MockTaskConfig()
        agent = BaseAgent(task, verbose=False)
        
        rows = [{'id': 1}]
        result = [row.copy() for row in rows]
        
        with patch.object(agent, '_find_gaps') as mock_gaps:
            mock_gaps.return_value = [0]
            
            # No fallback builder - should handle gracefully
            agent._phase_fallback(rows, result, 'test', 1)


class TestBaseAgentFillHelpers:
    """Test BaseAgent fill helper methods."""

    def test_fill_applies_values(self):
        """Test that _fill applies values correctly."""
        task = MockTaskConfig(output_columns=['text'])
        agent = BaseAgent(task, verbose=False)
        
        result = [{'id': 1, 'text': ''}]
        items = [{'text': 'filled'}]
        indices = [0]
        
        agent._fill(result, items, indices)
        
        assert result[0]['text'] == 'filled'

    def test_fill_skips_filled_rows(self):
        """Test that _fill skips already filled rows."""
        task = MockTaskConfig(output_columns=['text'], min_length=5)
        agent = BaseAgent(task, verbose=False)
        
        # Row already filled
        result = [{'id': 1, 'text': 'already filled'}]
        items = [{'text': 'new'}]
        indices = [0]
        
        agent._fill(result, items, indices)
        
        # Should keep original value
        assert result[0]['text'] == 'already filled'

    def test_extract_values(self):
        """Test _extract_values method."""
        task = MockTaskConfig(output_columns=['text', 'keywords'])
        agent = BaseAgent(task, verbose=False)
        
        item = {'text': 'hello', 'keywords': 'test', 'extra': 'ignored'}
        
        values = agent._extract_values(item)
        
        assert 'text' in values
        assert 'keywords' in values

    def test_apply_values(self):
        """Test _apply_values method."""
        task = MockTaskConfig(output_columns=['text'])
        agent = BaseAgent(task, verbose=False)
        
        row = {'id': 1}
        values = {'text': 'applied'}
        
        agent._apply_values(row, values)
        
        assert row['text'] == 'applied'

    def test_check_dedup(self):
        """Test _check_dedup method."""
        task = MockTaskConfig(output_columns=['text'], deduplicate=True)
        agent = BaseAgent(task, verbose=False)
        
        # First use should pass
        values1 = {'text': 'unique'}
        assert agent._check_dedup(values1) is True
        
        # Mark as used
        agent._used_values.add('unique')
        
        # Second use should fail
        values2 = {'text': 'unique'}
        assert agent._check_dedup(values2) is False


class TestBaseAgentValidation:
    """Test BaseAgent validation methods."""

    def test_is_valid_success(self):
        """Test _is_valid with valid values."""
        task = MockTaskConfig(output_columns=['text'], min_length=5)
        agent = BaseAgent(task, verbose=False)
        
        values = {'text': 'valid text'}
        
        assert agent._is_valid(values) is True

    def test_is_valid_failure(self):
        """Test _is_valid with invalid values."""
        task = MockTaskConfig(output_columns=['text'], min_length=10)
        agent = BaseAgent(task, verbose=False)
        
        values = {'text': 'short'}
        
        assert agent._is_valid(values) is False

    def test_is_row_filled(self):
        """Test _is_row_filled method."""
        task = MockTaskConfig(output_columns=['text'], min_length=5)
        agent = BaseAgent(task, verbose=False)
        
        # Filled row
        row1 = {'text': 'filled'}
        assert agent._is_row_filled(row1) is True
        
        # Empty row
        row2 = {'text': ''}
        assert agent._is_row_filled(row2) is False
        
        # Missing column
        row3 = {}
        assert agent._is_row_filled(row3) is False

    def test_find_gaps(self):
        """Test _find_gaps method."""
        task = MockTaskConfig(output_columns=['text'], min_length=5)
        agent = BaseAgent(task, verbose=False)
        
        result = [
            {'text': 'filled'},
            {'text': ''},
            {'text': 'also filled'},
        ]
        
        gaps = agent._find_gaps(result)
        
        assert gaps == [1]

    def test_count_filled(self):
        """Test _count_filled method."""
        task = MockTaskConfig(output_columns=['text'], min_length=5)
        agent = BaseAgent(task, verbose=False)
        
        result = [
            {'text': 'filled'},
            {'text': ''},
            {'text': 'also filled'},
        ]
        
        count = agent._count_filled(result)
        
        assert count == 2


class TestBaseAgentStats:
    """Test BaseAgent statistics."""

    def test_get_stats(self):
        """Test get_stats returns correct structure."""
        task = MockTaskConfig(name='test')
        agent = BaseAgent(task, verbose=False)
        
        stats = agent.get_stats()
        
        assert 'task' in stats
        assert 'api_calls' in stats
        assert 'unique_values' in stats

    def test_load_existing_values(self):
        """Test loading existing values for deduplication."""
        task = MockTaskConfig(output_columns=['text'], deduplicate=True)
        agent = BaseAgent(task, verbose=False)
        
        values = ['existing1', 'existing2', 'short']
        agent.load_existing_values(values)
        
        assert 'existing1' in agent._used_values
        assert 'existing2' in agent._used_values


class TestBaseAgentDeduplication:
    """Test BaseAgent deduplication behavior."""

    def test_dedup_tracks_used_values(self):
        """Test that dedup tracks used values."""
        task = MockTaskConfig(output_columns=['text'], deduplicate=True)
        agent = BaseAgent(task, verbose=False)
        
        row = {'id': 1}
        values = {'text': 'tracked_value'}
        
        agent._apply_values(row, values)
        
        assert 'tracked_value' in agent._used_values

    def test_dedup_disabled(self):
        """Test behavior when deduplication is disabled."""
        task = MockTaskConfig(output_columns=['text'], deduplicate=False)
        agent = BaseAgent(task, verbose=False)
        
        row = {'id': 1}
        values = {'text': 'any_value'}
        
        # Should not raise error
        agent._apply_values(row, values)
        
        assert row['text'] == 'any_value'
