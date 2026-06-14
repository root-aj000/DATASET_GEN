# Testing Documentation

This document describes the testing strategy, test organization, fixtures, and testing patterns used in the codebase.

---

## Table of Contents

1. [Test Organization](#test-organization)
2. [Test Framework](#test-framework)
3. [Fixtures](#fixtures)
4. [Test Mapping](#test-mapping)
5. [Test Patterns](#test-patterns)
6. [Running Tests](#running-tests)

---

## Test Organization

### Test Directory Structure

```
tests/
├── __init__.py
├── conftest.py              # Shared fixtures
├── run_tests.py             # Test runner script
├── README.md                # Test documentation
├── test_base_agent.py       # 410 lines - BaseAgent tests
├── test_client.py           # 257 lines - APIClient tests
├── test_integration.py      # 260 lines - Integration tests
├── test_orchestrator.py     # 383 lines - Pipeline tests
├── test_parser.py           # 304 lines - JSONParser tests
├── test_progress.py         # 364 lines - ProgressManager tests
├── test_skeleton.py         # 339 lines - Skeleton tests
├── test_task_config.py      # 384 lines - TaskConfig tests
└── test_validator.py        # 348 lines - Validator tests
```

**Total**: 12 test files, ~2,949 lines of test code

---

## Test Framework

### Framework: pytest

**Configuration** (from [`pyproject.toml`](pyproject.toml:90)):
```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
python_classes = ["Test*"]
python_functions = ["test_*"]
addopts = "-v --tb=short"
```

### Test Discovery Patterns

| Pattern | Example | Purpose |
|---------|---------|---------|
| `test_*.py` | `test_client.py` | Test files |
| `Test*` | `class TestAPIClientInit:` | Test classes |
| `test_*` | `def test_init_basic(self):` | Test methods |

---

## Fixtures

### Session-Scoped Fixtures

**File**: [`tests/conftest.py`](tests/conftest.py:30)

```python
@pytest.fixture(scope='session')
def project_root() -> Path:
    """Returns the project root directory."""
```

### Function-Scoped Fixtures

**File**: [`tests/conftest.py`](tests/conftest.py:36)

```python
@pytest.fixture
def sample_skeleton_data() -> pd.DataFrame:
    """Returns a sample skeleton DataFrame with test data."""
    # Returns DataFrame with columns:
    # text, theme, sentiment, emotion, trust_safety, object,
    # object_block, audience, theme_code, sentiment_code, 
    # emotion_code, object_code
```

**File**: [`tests/conftest.py`](tests/conftest.py:68)

```python
@pytest.fixture
def sample_filled_data(sample_skeleton_data) -> pd.DataFrame:
    """Returns a skeleton DataFrame with some filled values."""
    # Extends sample_skeleton_data with filled text, cta, img_desc, audience
```

**File**: [`tests/conftest.py`](tests/conftest.py:97)

```python
@pytest.fixture
def mock_api_response() -> Dict[str, Any]:
    """Returns a mock API response for testing."""
    # Returns: {"choices": [{"message": {"content": "..."}}]}
```

**File**: [`tests/conftest.py`](tests/conftest.py:107)

```python
@pytest.fixture
def temp_output_dir(tmp_path) -> Path:
    """Returns a temporary output directory."""
```

**File**: [`tests/conftest.py`](tests/conftest.py:115)

```python
@pytest.fixture
def mock_task_registry() -> Mock:
    """Returns a mock TaskRegistry."""
```

**File**: [`tests/conftest.py`](tests/conftest.py:138)

```python
@pytest.fixture
def json_test_cases() -> List[Dict]:
    """Returns test cases for JSON parsing tests."""
    # Returns list of test cases with input/expected pairs
```

**File**: [`tests/conftest.py`](tests/conftest.py:150)

```python
@pytest.fixture
def skeleton_test_params() -> Dict[str, Any]:
    """Returns test parameters for skeleton tests."""
```

**File**: [`tests/conftest.py`](tests/conftest.py:170)

```python
@pytest.fixture
def validator_test_data() -> pd.DataFrame:
    """Returns test data for validator tests."""
```

### Auto-Use Fixture

**File**: [`tests/conftest.py`](tests/conftest.py:124)

```python
@pytest.fixture(autouse=True)
def reset_config():
    """Automatically resets config before each test."""
    try:
        # Reset verbose state
    finally:
        pass
```

---

## Test Mapping

### TestBaseAgent Tests

**File**: [`tests/test_base_agent.py`](tests/test_base_agent.py)

| Class | Tests | Description |
|-------|-------|-------------|
| `TestBaseAgentInit` | 5 tests | Initialization tests |
| `TestBaseAgentGenerate` | 4 tests | Generation flow tests |
| `TestBaseAgentPhases` | 6 tests | Phase execution tests |
| `TestBaseAgentFillHelpers` | 5 tests | Fill helper method tests |
| `TestBaseAgentValidation` | 5 tests | Validation method tests |
| `TestBaseAgentStats` | 3 tests | Statistics tests |
| `TestBaseAgentDeduplication` | 3 tests | Deduplication tests |

**Key Test Cases**:
- `test_init_basic`: Verifies client and parser creation
- `test_generate_empty_input`: Handles empty input gracefully
- `test_generate_executes_phases`: All phases called in order
- `test_phase_full_calls_batch`: Phase 1 calls batch API
- `test_phase_retry_finds_gaps`: Phase 2 retries gaps
- `test_phase_micro_batches`: Phase 3 creates micro-batches
- `test_phase_single_generation`: Phase 4 generates individually
- `test_phase_fallback`: Phase 5 applies rule-based fallback
- `test_dedup_tracks_used_values`: Deduplication tracking works

---

### TestClient Tests

**File**: [`tests/test_client.py`](tests/test_client.py)

| Class | Tests | Description |
|-------|-------|-------------|
| `TestAPIClientInit` | 5 tests | Initialization tests |
| `TestAPIClientCall` | 5 tests | Main call method tests |
| `TestAPIClientChatAPI` | 3 tests | Chat API specific tests |
| `TestAPIClientResponsesAPI` | 2 tests | Responses API tests |
| `TestAPIClientLogging` | 3 tests | Usage logging tests |
| `TestAPIClientConvenienceMethods` | 3 tests | Helper method tests |
| `TestAPIClientEdgeCases` | 3 tests | Error handling tests |

**Key Test Cases**:
- `test_init_creates_session`: Session created on init
- `test_api_mode_property`: Mode detection works
- `test_call_increments_api_calls`: Call counter increments
- `test_call_routes_to_responses_api`: Routes to correct API
- `test_call_handles_none_response`: Handles null responses
- `test_call_fallback_on_failure`: Falls back on errors

---

### TestIntegration Tests

**File**: [`tests/test_integration.py`](tests/test_integration.py)

| Class | Tests | Description |
|-------|-------|-------------|
| `TestSkeletonValidation` | 3 tests | Skeleton validation tests |
| `TestDistributionIntegrity` | 3 tests | Distribution consistency |
| `TestTaskConfigWithSkeleton` | 2 tests | Task-skeleton integration |
| `TestDataFrameIntegrity` | 3 tests | DataFrame operations |
| `TestConfigConsistency` | 2 tests | Config consistency |
| `TestModuleImports` | 3 tests | Import compatibility |
| `TestEndToEndSkeleton` | 2 tests | Full skeleton workflow |
| `TestEdgeCaseIntegrations` | 2 tests | Edge case integration |

**Key Test Cases**:
- `test_skeleton_passes_own_verification`: Skeleton validates itself
- `test_theme_distribution_across_cycles`: Distribution maintained
- `test_full_skeleton_workflow`: End-to-end skeleton generation
- `test_import_all_core_modules`: All modules importable together

---

### TestOrchestrator Tests

**File**: [`tests/test_orchestrator.py`](tests/test_orchestrator.py)

| Class | Tests | Description |
|-------|-------|-------------|
| `TestDatasetPipelineInit` | 3 tests | Pipeline initialization |
| `TestDatasetPipelineCompletion` | 5 tests | Completion detection |
| `TestDatasetPipelineRunTask` | 4 tests | Single task execution |
| `TestDatasetPipelineRunTasks` | 3 tests | Multiple task execution |
| `TestDatasetPipelineFreshTask` | 2 tests | Fresh task start |
| `TestDatasetPipelineResumeTask` | 2 tests | Task resume |
| `TestDatasetPipelineBatched` | 2 tests | Batched execution |
| `TestDatasetPipelineSave` | 1 test | Save functionality |
| `TestDatasetPipelineEdgeCases` | 2 tests | Edge cases |

**Key Test Cases**:
- `test_init_creates_display`: DisplayManager created
- `test_init_creates_output_dir`: Output directory created
- `test_is_task_complete_true`: Completion detected
- `test_run_task_unknown_task`: Unknown task handled
- `test_run_task_fresh_start`: Fresh start works
- `test_run_tasks_skips_complete`: Complete tasks skipped

---

### TestParser Tests

**File**: [`tests/test_parser.py`](tests/test_parser.py)

| Class | Tests | Description |
|-------|-------|-------------|
| `TestJSONParserInit` | 2 tests | Initialization tests |
| `TestJSONParserParseBatch` | 7 tests | Batch parsing tests |
| `TestJSONParserParseSingle` | 6 tests | Single parsing tests |
| `TestJSONParserStrategies` | 5 tests | Strategy tests |
| `TestJSONParserCleanText` | 5 tests | Text cleaning tests |
| `TestJSONParserEdgeCases` | 4 tests | Edge case tests |

**Key Test Cases**:
- `test_parse_batch_direct_json`: Direct JSON parsing
- `test_parse_batch_markdown_json`: Markdown JSON extraction
- `test_parse_batch_invalid_json`: Invalid JSON handling
- `test_strategy_direct_parse`: Strategy 1
- `test_strategy_clean_parse`: Strategy 2
- `test_strategy_fix_parse`: Strategy 3
- `test_strategy_line_parse`: Strategy 4
- `test_strategy_regex_parse`: Strategy 5

---

### TestProgress Tests

**File**: [`tests/test_progress.py`](tests/test_progress.py)

| Class | Tests | Description |
|-------|-------|-------------|
| `TestProgressManagerInit` | 3 tests | Initialization tests |
| `TestProgressManagerSave` | 4 tests | Save functionality tests |
| `TestProgressManagerLoad` | 4 tests | Load functionality tests |
| `TestProgressManagerLoadDataframe` | 2 tests | DataFrame loading |
| `TestProgressManagerCleanup` | 2 tests | Cleanup tests |
| `TestProgressManagerDisplay` | 1 test | Display tests |
| `TestProgressManagerEdgeCases` | 2 tests | Edge case tests |

**Key Test Cases**:
- `test_init_creates_paths`: Paths created on init
- `test_init_creates_directory`: Directory created
- `test_save_creates_files`: JSON and CSV created
- `test_save_json_content`: JSON content correct
- `test_save_csv_content`: CSV content correct
- `test_load_nonexistent`: Handles missing files
- `test_load_existing`: Loads existing progress

---

### TestSkeleton Tests

**File**: [`tests/test_skeleton.py`](tests/test_skeleton.py)

| Class | Tests | Description |
|-------|-------|-------------|
| `TestObjectBlockTemplate` | 3 tests | Template building |
| `TestBuildCoreRows` | 3 tests | Core row building |
| `TestBuildSkeleton` | 5 tests | Skeleton building |
| `TestVerifySkeleton` | 3 tests | Skeleton verification |
| `TestAuxiliaryPools` | 4 tests | Pool building |
| `TestVerifyGrouping` | 2 tests | Grouping verification |
| `TestSkeletonEdgeCases` | 4 tests | Edge case tests |
| `TestDistributionChecks` | 3 tests | Distribution tests |

**Key Test Cases**:
- `test_template_length`: Template has correct length
- `test_template_content`: Template content correct
- `test_template_sorted`: Template is sorted
- `test_core_rows_count`: Core rows count correct
- `test_core_rows_structure`: Structure correct
- `test_skeleton_shape`: Shape matches expected
- `test_skeleton_reproducibility`: Same seed = same result
- `test_verify_perfect_skeleton`: Perfect skeleton passes

---

### TestTaskConfig Tests

**File**: [`tests/test_task_config.py`](tests/test_task_config.py)

| Class | Tests | Description |
|-------|-------|-------------|
| `TestTaskConfigInit` | 6 tests | Initialization tests |
| `TestTaskConfigValidation` | 4 tests | Validation tests |
| `TestTaskConfigPrompts` | 5 tests | Prompt builder tests |
| `TestTaskConfigTemperature` | 3 tests | Temperature tests |
| `TestTaskRegistry` | 7 tests | Registry tests |
| `TestTaskConfigEdgeCases` | 4 tests | Edge case tests |
| `TestTaskConfigDataclassFields` | 1 test | Field existence tests |

**Key Test Cases**:
- `test_init_basic`: Basic initialization
- `test_init_sets_primary_column`: Primary column set
- `test_validation_requires_output_columns`: Validation works
- `test_batch_prompt_builder`: Batch prompt building
- `test_temperature_none_by_default`: Default temperature
- `test_register_task`: Task registration
- `test_get_registered_task`: Task retrieval

---

### TestValidator Tests

**File**: [`tests/test_validator.py`](tests/test_validator.py)

| Class | Tests | Description |
|-------|-------|-------------|
| `TestValidateColumns` | 3 tests | Column validation |
| `TestValidateColumnFilled` | 5 tests | Fill validation |
| `TestValidateDataset` | 3 tests | Dataset validation |
| `TestValidateDatasetDistributions` | 2 tests | Distribution validation |
| `TestValidateBrandNames` | 2 tests | Brand name detection |
| `TestValidateTextQuality` | 2 tests | Text quality checks |
| `TestValidateCrossTabs` | 2 tests | Cross-tabulation |
| `TestPrintFullReport` | 1 test | Report printing |
| `TestValidatorEdgeCases` | 4 tests | Edge cases |
| `TestValidatorForbiddenCombos` | 1 test | Forbidden combos |

**Key Test Cases**:
- `test_validate_columns_exist_success`: Columns exist
- `test_validate_column_filled_all`: All filled
- `test_validate_column_filled_partial`: Partial fill
- `test_validate_dataset`: Full validation
- `test_validate_theme_distribution`: Theme dist check
- `test_validate_detects_brand_names`: Brand detection
- `test_validate_duplicate_texts`: Duplicate detection

---

## Test Patterns

### Pattern 1: Mock-Based Testing

```python
@patch('core.client.USE_OPENAI_SDK', False)
def test_call_increments_api_calls(self):
    """Test that call method increments counter."""
    client = APIClient(verbose=False)
    # Mock the API call
    with patch.object(client, '_call_chat_api', return_value="test"):
        client.call("test prompt")
    assert client._api_calls == 1
```

### Pattern 2: Fixture-Based Testing

```python
def test_validate_theme_distribution(self, sample_filled_data):
    """Test distribution validation with fixture data."""
    df = sample_filled_data
    is_valid, errors = validate_dataset(df)
    assert is_valid
```

### Pattern 3: Parameterized Testing

```python
@pytest.mark.parametrize("input_str,expected", [
    ("{}", {}),
    ('{"key": "value"}', {"key": "value"}),
])
def test_parse_json(input_str, expected):
    """Test JSON parsing with various inputs."""
    result = parse_json(input_str)
    assert result == expected
```

### Pattern 4: Temporary Path Testing

```python
def test_save_creates_files(self, tmp_path):
    """Test that save creates correct files."""
    progress_mgr = ProgressManager("test_task")
    progress_mgr.save_path = tmp_path / "progress.json"
    # Test save...
```

### Pattern 5: Exception Testing

```python
def test_validation_requires_output_columns(self):
    """Test that validation raises error for missing columns."""
    with pytest.raises(ValueError):
        TaskConfig(name="test", output_columns=[])
```

---

## Running Tests

### Using Test Runner Script

**File**: [`tests/run_tests.py`](tests/run_tests.py)

```bash
# Run all tests
python tests/run_tests.py

# Run quick tests (unit tests only)
python tests/run_tests.py --quick

# Run core tests only
python tests/run_tests.py --core

# Run with coverage
python tests/run_tests.py --coverage

# Run specific test file
python tests/run_tests.py tests/test_client.py

# Run specific test class
python tests/run_tests.py tests/test_client.py::TestAPIClientInit

# Run specific test
python tests/run_tests.py tests/test_client.py::TestAPIClientInit::test_init_basic
```

### Using pytest Directly

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific file
pytest tests/test_client.py

# Run tests matching pattern
pytest -k "test_init"

# Run with coverage
pytest --cov=. --cov-report=html

# Run in parallel
pytest -n auto
```

### Test Runner Functions

**File**: [`tests/run_tests.py`](tests/run_tests.py:29)

```python
def run_pytest(args=None) -> int:
    """Run pytest with given arguments."""
```

**File**: [`tests/run_tests.py`](tests/run_tests.py:57)

```python
def run_quick_tests() -> int:
    """Run quick unit tests only."""
    # Excludes integration tests
```

**File**: [`tests/run_tests.py`](tests/run_tests.py:72)

```python
def run_core_tests() -> int:
    """Run core module tests."""
    # Runs tests for core/, agents/, pipeline/
```

**File**: [`tests/run_tests.py`](tests/run_tests.py:87)

```python
def run_with_coverage() -> int:
    """Run tests with coverage report."""
```

**File**: [`tests/run_tests.py`](tests/run_tests.py:104)

```python
def run_specific_test(test_file: str) -> int:
    """Run tests in specific file."""
```

---

## Test Coverage Summary

| Module | Files | Lines | Coverage Target |
|--------|-------|-------|-----------------|
| `core/` | 4 | ~1,757 | 90%+ |
| `agents/` | 3 | ~1,024 | 85%+ |
| `pipeline/` | 5 | ~2,428 | 80%+ |
| `tests/` | 12 | ~2,949 | N/A |

---

## Mock Strategy

### External API Mocking

```python
@patch('core.client.requests.Session')
def test_api_call(mock_session):
    mock_session.return_value.post.return_value.json.return_value = {...}
    # Test API interaction...
```

### Config Mocking

```python
@patch('config.DEFAULT_MODEL', 'gpt-4o')
def test_with_custom_model():
    # Test with mocked config...
```

### File System Mocking

```python
def test_with_temp_files(tmp_path):
    progress_path = tmp_path / "progress.json"
    # Test file operations...
```

---

## Integration Test Strategy

Integration tests verify that modules work together correctly:

1. **Skeleton Validation** ([`tests/test_integration.py:22`](tests/test_integration.py:22))
   - Verifies skeleton passes its own verification
   - Checks row count consistency

2. **Distribution Integrity** ([`tests/test_integration.py:52`](tests/test_integration.py:52))
   - Verifies distributions maintained across modules
   - Tests cross-module data consistency

3. **Task-Skeleton Integration** ([`tests/test_integration.py:91`](tests/test_integration.py:91))
   - Verifies TaskConfig works with skeleton data
   - Tests multiple tasks on same skeleton

4. **DataFrame Integrity** ([`tests/test_integration.py:122`](tests/test_integration.py:122))
   - Verifies row identifiers preserved
   - Tests numeric code-label consistency

5. **Module Imports** ([`tests/test_integration.py:183`](tests/test_integration.py:183))
   - Verifies all modules importable together
   - Tests import compatibility