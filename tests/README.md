# DATASET_GEN Test Suite

This directory contains the comprehensive test suite for the DATASET_GEN project.

## Structure

```
tests/
├── __init__.py           # Package marker
├── conftest.py           # Pytest configuration and fixtures
├── run_tests.py          # Test runner script
├── README.md             # This file
│
├── test_client.py        # Tests for core/client.py
├── test_parser.py        # Tests for core/parser.py
├── test_skeleton.py      # Tests for core/skeleton.py
├── test_validator.py     # Tests for core/validator.py
│
├── test_base_agent.py    # Tests for agents/base_agent.py
├── test_task_config.py   # Tests for agents/task_config.py
│
├── test_progress.py      # Tests for pipeline/progress.py
├── test_orchestrator.py  # Tests for pipeline/orchestrator.py
│
└── test_integration.py   # Integration tests
```

## Running Tests

### Basic Usage

```bash
# Run all tests
python -m pytest tests/

# Run with verbose output
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_skeleton.py

# Run specific test class
python -m pytest tests/test_skeleton.py::TestBuildSkeleton

# Run specific test function
python -m pytest tests/test_skeleton.py::TestBuildSkeleton::test_skeleton_shape
```

### Using the Test Runner

```bash
# Run all tests
python tests/run_tests.py

# Quick run (skip slow integration tests)
python tests/run_tests.py --quick

# Core tests only
python tests/run_tests.py --core-only

# With coverage
python tests/run_tests.py --coverage

# Specific test file
python tests/run_tests.py test_skeleton.py
```

### Advanced Options

```bash
# Stop on first failure
python -m pytest tests/ -x

# Show local variables on failure
python -m pytest tests/ -l

# Run tests matching a pattern
python -m pytest tests/ -k "skeleton"

# Run with coverage
python -m pytest tests/ --cov=. --cov-report=html

# Run only failed tests (with pytest-cache)
python -m pytest tests/ --lf

# Run tests in parallel (requires pytest-xdist)
python -m pytest tests/ -n auto
```

## Test Categories

### Unit Tests
- **test_client.py**: APIClient functionality, API calls, streaming, logging
- **test_parser.py**: JSON parsing strategies, text cleaning, edge cases
- **test_skeleton.py**: Skeleton building, distribution verification, grouping
- **test_validator.py**: Dataset validation, distribution checks, error detection
- **test_base_agent.py**: Agent phases, fill helpers, deduplication
- **test_task_config.py**: Task configuration, registry, validation
- **test_progress.py**: Progress tracking, save/load, cleanup
- **test_orchestrator.py**: Pipeline execution, task completion detection

### Integration Tests
- **test_integration.py**: Cross-module interactions, end-to-end workflows

## Fixtures

The following fixtures are available in `conftest.py`:

- `test_config`: Test configuration values
- `sample_skeleton_data`: Sample skeleton DataFrame
- `sample_filled_data`: Sample filled DataFrame
- `mock_api_response`: Mock API response object
- `temp_output_dir`: Temporary output directory
- `json_test_cases`: JSON parsing test cases
- `skeleton_test_params`: Skeleton test parameters
- `validator_test_data`: Validator test data

## Coverage

To generate a coverage report:

```bash
# Generate HTML coverage report
python -m pytest tests/ --cov=. --cov-report=html

# View in browser
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
```

## Test Configuration

Pytest configuration is in `pytest.ini` (project root) or `pyproject.toml`.

Key settings:
- Test discovery: `test_*.py` and `*_test.py`
- Test functions: `test_*`
- Markers: `slow`, `integration`, `requires_api`

## Markers

Tests may be marked with:

- `@pytest.mark.slow`: Slow-running tests
- `@pytest.mark.integration`: Integration tests
- `@pytest.mark.requires_api`: Tests requiring API access

To skip slow tests:
```bash
python -m pytest tests/ -m "not slow"
```

## Troubleshooting

### Import Errors
Ensure you're running from the project root:
```bash
cd /path/to/DATASET_GEN
python -m pytest tests/
```

### Test Fixtures Not Found
Fixtures are in `conftest.py`. Make sure the file exists and is properly formatted.

### Coverage Issues
Some modules may not be covered if tests are skipped. Run the full suite for complete coverage.

## Adding New Tests

1. Create a new test file `test_<module>.py` or add to existing file
2. Use descriptive test names: `test_<function>_<scenario>`
3. Use fixtures for common setup
4. Add docstrings explaining what each test verifies
5. Mark slow tests with `@pytest.mark.slow`

Example:
```python
def test_function_with_valid_input():
    """Test function handles valid input correctly."""
    result = my_function("valid_input")
    assert result == "expected_output"
```

## CI/CD

For continuous integration, run:
```bash
python -m pytest tests/ -v --tb=short
```
