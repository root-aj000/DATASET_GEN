# tests/conftest.py
"""
Pytest configuration and fixtures for DATASET_GEN tests.
"""

import os
import sys
import pytest
import pandas as pd
from unittest.mock import Mock, patch, MagicMock

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Mock config to avoid API key issues
TEST_CONFIG = {
    'OUTPUT_DIR': 'test_output',
    'TOTAL_ROWS': 90,  # Small number for testing
    'MODEL_NAME': 'test/model',
    'ACTIVE_PROFILE': 'test',
    'TEXT_BATCH_SIZE': 5,
    'DELAY_BETWEEN_BATCHES': 0,
    'MAX_RETRIES': 2,
    'RETRY_DELAY': 0.1,
    'LOG_RESPONSES': False,
    'LOG_DIR': 'test_logs',
}


@pytest.fixture(scope='session')
def test_config():
    """Return test configuration."""
    return TEST_CONFIG


@pytest.fixture
def sample_skeleton_data():
    """Create sample skeleton data for testing."""
    data = {
        'image_path': [f'sample_{i:04d}.jpg' for i in range(1, 10)],
        'text': [''] * 9,
        'theme': ['Food'] * 3 + ['Fashion'] * 3 + ['Tech'] * 3,
        'theme_num': [0] * 9,
        'sentiment': ['Positive', 'Negative', 'Neutral'] * 3,
        'sentiment_num': [0, 1, 2] * 3,
        'emotion': ['Joy', 'Anger', 'Trust'] * 3,
        'emotion_num': [0, 1, 2] * 3,
        'dominant_colour': ['Red', 'Black', 'Blue'] * 3,
        'dominant_colour_num': [0, 1, 2] * 3,
        'attention_score': ['High', 'Medium', 'Low'] * 3,
        'attention_score_num': [0, 1, 2] * 3,
        'trust_safety': ['Safe', 'Unsafe', 'Questionable'] * 3,
        'trust_safety_num': [0, 1, 2] * 3,
        'target_audience': ['General'] * 9,
        'target_audience_num': [0] * 9,
        'predicted_ctr': ['High', 'Medium', 'Low'] * 3,
        'predicted_ctr_num': [0, 1, 2] * 3,
        'likelihood_shares': ['High', 'Medium', 'Low'] * 3,
        'likelihood_shares_num': [0, 1, 2] * 3,
        'keywords': [''] * 9,
        'monetary_mention': ['None'] * 9,
        'call_to_action': ['None'] * 9,
        'object_detected': ['Pizza', 'Burger', 'Coffee', 'Bag', 'Watch', 'Shoes', 'Phone', 'Laptop', 'Headphones'],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_filled_data(sample_skeleton_data):
    """Create sample filled data for testing."""
    df = sample_skeleton_data.copy()
    df['text'] = [
        'A delicious pizza with fresh ingredients',
        'A tasty burger with cheese',
        'Fresh coffee brewed daily',
        'A stylish bag for fashion',
        'An elegant watch for all occasions',
        'Comfortable shoes for walking',
        'Latest smartphone technology',
        'Powerful laptop for work',
        'High quality headphones'
    ]
    df['keywords'] = [
        'pizza, food, delicious',
        'burger, cheese, tasty',
        'coffee, fresh, brewed',
        'bag, fashion, style',
        'watch, elegant, time',
        'shoes, comfortable, walk',
        'phone, technology, smart',
        'laptop, work, powerful',
        'headphones, music, quality'
    ]
    return df


@pytest.fixture
def mock_api_response():
    """Mock API response for testing."""
    return Mock(
        choices=[Mock(message=Mock(content='Test response'))],
        usage=Mock(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    )


@pytest.fixture
def temp_output_dir(tmp_path):
    """Create temporary output directory."""
    output_dir = tmp_path / 'test_output'
    output_dir.mkdir()
    return str(output_dir)


@pytest.fixture
def mock_task_registry():
    """Mock task registry for testing."""
    mock_registry = Mock()
    mock_registry.get = Mock(return_value=None)
    mock_registry.list_tasks = Mock(return_value=[])
    return mock_registry


@pytest.fixture(autouse=True)
def reset_config():
    """Reset config state between tests."""
    yield
    # Cleanup any test artifacts
    if os.path.exists('test_output'):
        for f in os.listdir('test_output'):
            try:
                os.remove(os.path.join('test_output', f))
            except:
                pass


# Helper fixtures for different test modules

@pytest.fixture
def json_test_cases():
    """Test cases for JSON parsing."""
    return {
        'valid_array': '[{"text": "Hello"}, {"text": "World"}]',
        'valid_object': '{"text": "Hello", "keywords": "test"}',
        'markdown_json': '```json\n[{"text": "Test"}]\n```',
        'malformed': '[{"text": "Hello", "keywords": "test",}]',
        'with_markdown': 'Here is the result:\n```json\n[{"text": "Result"}]\n```',
    }


@pytest.fixture
def skeleton_test_params():
    """Parameters for skeleton tests."""
    return {
        'seed': 42,
        'expected_columns': [
            'image_path', 'text', 'theme', 'theme_num',
            'sentiment', 'sentiment_num', 'emotion', 'emotion_num',
            'dominant_colour', 'dominant_colour_num',
            'attention_score', 'attention_score_num',
            'trust_safety', 'trust_safety_num',
            'target_audience', 'target_audience_num',
            'predicted_ctr', 'predicted_ctr_num',
            'likelihood_shares', 'likelihood_shares_num',
            'keywords', 'monetary_mention',
            'call_to_action', 'object_detected',
        ],
    }


@pytest.fixture
def validator_test_data():
    """Test data for validator tests."""
    return {
        'required_columns': [
            'image_path', 'text', 'theme', 'theme_num',
            'sentiment', 'sentiment_num', 'emotion', 'emotion_num',
            'dominant_colour', 'dominant_colour_num',
            'attention_score', 'attention_score_num',
            'trust_safety', 'trust_safety_num',
            'target_audience', 'target_audience_num',
            'predicted_ctr', 'predicted_ctr_num',
            'likelihood_shares', 'likelihood_shares_num',
            'keywords', 'monetary_mention',
            'call_to_action', 'object_detected',
        ],
    }
