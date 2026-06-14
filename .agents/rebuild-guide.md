# Rebuild Guide — Step by Step

This guide provides detailed instructions for recreating the entire codebase from scratch using the `.agents/` documentation files.

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Project Setup](#project-setup)
3. [File Creation Order](#file-creation-order)
4. [Step-by-Step Implementation](#step-by-step-implementation)
5. [Critical Implementation Details](#critical-implementation-details)
6. [Verification Checklist](#verification-checklist)

---

## Prerequisites

### Required Tools

- Python 3.10+
- pip or poetry
- Git (optional)

### Reference Documentation

Before starting, read these files in order:
1. [`.agents/README.md`](.agents/README.md) — Project overview
2. [`.agents/architecture.md`](.agents/architecture.md) — System design
3. [`.agents/file-descriptions.md`](.agents/file-descriptions.md) — File purposes
4. [`.agents/conventions.md`](.agents/conventions.md) — Coding standards
5. [`.agents/config-and-deps.md`](.agents/config-and-deps.md) — Dependencies
6. [`.agents/functions.md`](.agents/functions.md) — **ALL function definitions**
7. [`.agents/classes.md`](.agents/classes.md) — **ALL class definitions**
8. [`.agents/data-models.md`](.agents/data-models.md) — Data structures
9. [`.agents/call-graph.md`](.agents/call-graph.md) — Function relationships

---

## Project Setup

### Step 1: Create Project Structure

Create the directory structure:
```
DATASET_GEN/
├── agents/
│   └── tasks/
├── core/
├── pipeline/
├── tests/
├── generated_datasets/
├── .agents/
├── .vscode/
└── aj000.egg-info/
```

### Step 2: Create pyproject.toml

**Reference**: [`.agents/config-and-deps.md`](.agents/config-and-deps.md:1)

Create [`pyproject.toml`](pyproject.toml) with:
- Project metadata (name: `aj000`, version: `0.1.0`)
- Dependencies: `pandas`, `requests`, `openai`, `rich`
- Optional dev dependencies: `pytest`, `pytest-cov`, `ruff`, `black`, `mypy`
- Scripts entry point: `aj000 = main:main`
- Build system: `setuptools`

### Step 3: Create config.py

**Reference**: [`.agents/config-and-deps.md`](.agents/config-and-deps.md:342), [`.agents/data-models.md`](.agents/data-models.md:365)

Create [`config.py`](config.py) containing:
- Distribution constants (`THEME_DISTRIBUTION`, `SENTIMENT_DISTRIBUTION`, etc.)
- `OBJECT_BLOCKS` list of tuples
- `AUDIENCE_POOLS` dictionary
- API settings (`DEFAULT_MODEL`, `DEFAULT_TEMPERATURE`, etc.)
- Rate limiting settings
- Batch processing settings
- Path constants (`OUTPUT_DIR`, `PROGRESS_DIR`)

---

## File Creation Order

### Phase 1: Utility Modules (No Internal Dependencies)

Create these files first — they have no dependencies on other project modules:

| Order | File | Reference |
|-------|------|-----------|
| 1 | [`utils.py`](utils.py) | [`functions.md`](.agents/functions.md#utils) |
| 2 | [`utils_verbose.py`](utils_verbose.py) | [`functions.md`](.agents/functions.md#utils_verbose) |
| 3 | [`config.py`](config.py) | [`config-and-deps.md`](.agents/config-and-deps.md:342) |

### Phase 2: Core Data Models

| Order | File | Reference |
|-------|------|-----------|
| 4 | [`core/__init__.py`](core/__init__.py) | Empty init |
| 5 | [`core/skeleton.py`](core/skeleton.py) | [`functions.md`](.agents/functions.md#core-skeleton) |
| 6 | [`core/validator.py`](core/validator.py) | [`functions.md`](.agents/functions.md#core-validator) |

### Phase 3: Core Logic

| Order | File | Reference |
|-------|------|-----------|
| 7 | [`core/parser.py`](core/parser.py) | [`functions.md`](.agents/functions.md#core-parser) |
| 8 | [`core/client.py`](core/client.py) | [`functions.md`](.agents/functions.md#core-client) |

### Phase 4: Agent System

| Order | File | Reference |
|-------|------|-----------|
| 9 | [`agents/__init__.py`](agents/__init__.py) | Empty init |
| 10 | [`agents/task_config.py`](agents/task_config.py) | [`functions.md`](.agents/functions.md#agents-task_config) |
| 11 | [`agents/base_agent.py`](agents/base_agent.py) | [`functions.md`](.agents/functions.md#agents-base_agent) |
| 12 | [`agents/tasks/__init__.py`](agents/tasks/__init__.py) | Empty init |
| 13 | [`agents/tasks/text_task.py`](agents/tasks/text_task.py) | [`functions.md`](.agents/functions.md#agents-tasks-text_task) |
| 14 | [`agents/tasks/img_desc_task.py`](agents/tasks/img_desc_task.py) | [`functions.md`](.agents/functions.md#agents-tasks-img_desc_task) |
| 15 | [`agents/tasks/cta_task.py`](agents/tasks/cta_task.py) | [`functions.md`](.agents/functions.md#agents-tasks-cta_task) |
| 16 | [`agents/tasks/audience_task.py`](agents/tasks/audience_task.py) | [`functions.md`](.agents/functions.md#agents-tasks-audience_task) |
| 17 | [`agents/tasks/prompt_gen.py`](agents/tasks/prompt_gen.py) | [`functions.md`](.agents/functions.md#agents-tasks-prompt_gen) |

### Phase 5: Pipeline

| Order | File | Reference |
|-------|------|-----------|
| 18 | [`pipeline/__init__.py`](pipeline/__init__.py) | Empty init |
| 19 | [`pipeline/progress.py`](pipeline/progress.py) | [`functions.md`](.agents/functions.md#pipeline-progress) |
| 20 | [`pipeline/thread_safe_progress.py`](pipeline/thread_safe_progress.py) | [`functions.md`](.agents/functions.md#pipeline-thread_safe_progress) |
| 21 | [`pipeline/threading.py`](pipeline/threading.py) | [`functions.md`](.agents/functions.md#pipeline-threading) |
| 22 | [`pipeline/display.py`](pipeline/display.py) | [`functions.md`](.agents/functions.md#pipeline-display) |
| 23 | [`pipeline/orchestrator.py`](pipeline/orchestrator.py) | [`functions.md`](.agents/functions.md#pipeline-orchestrator) |

### Phase 6: Entry Points

| Order | File | Reference |
|-------|------|-----------|
| 24 | [`main.py`](main.py) | [`functions.md`](.agents/functions.md#main) |

### Phase 7: Tests

| Order | File | Reference |
|-------|------|-----------|
| 25 | [`tests/__init__.py`](tests/__init__.py) | Empty init |
| 26 | [`tests/conftest.py`](tests/conftest.py) | [`testing.md`](.agents/testing.md#fixtures) |
| 27 | [`tests/run_tests.py`](tests/run_tests.py) | [`functions.md`](.agents/functions.md#tests-run_tests) |
| 28-39 | [`tests/test_*.py`](tests/) | [`testing.md`](.agents/testing.md#test-mapping) |

---

## Step-by-Step Implementation

### Step 1: Create config.py

**Reference**: [`config.py`](config.py), [`config-and-deps.md`](.agents/config-and-deps.md:342)

Define all constants:
```python
# Distribution settings (must sum to 1.0)
THEME_DISTRIBUTION = {...}  # 5 themes, 20% each
SENTIMENT_DISTRIBUTION = {...}  # 3 sentiments
EMOTION_DISTRIBUTION = {...}  # 8 emotions
OBJECT_DISTRIBUTION = {...}  # 10 objects

# Object blocks for perfect grouping
OBJECT_BLOCKS = [
    ("shoes", "block_a"), ("shoes", "block_b"), ...  # 10 blocks of 10 objects
]

# Audience pools
AUDIENCE_POOLS = {...}

# API settings
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.7
MAX_RETRIES = 3
RETRY_DELAY = 1.0

# Rate limiting
RATE_LIMIT_CALLS = 500
RATE_LIMIT_WINDOW = 60.0

# Batch processing
DEFAULT_BATCH_SIZE = 10
DEFAULT_MICRO_BATCH_SIZE = 3
MAX_WORKERS = 4

# Paths
OUTPUT_DIR = "generated_datasets"
PROGRESS_DIR = ".progress"
```

### Step 2: Create core/skeleton.py

**Reference**: [`core/skeleton.py`](core/skeleton.py), [`functions.md`](.agents/functions.md#core-skeleton)

**Critical Implementation**: Perfect grouping algorithm

The skeleton module implements mathematically guaranteed distributions:

1. **`_build_object_block_template()`** — Creates 100 (object, block) pairs
2. **`_build_all_core_rows()`** — Creates 1000 rows with perfect distributions
3. **`_build_pool(items)`** — Helper to build item pools
4. **`_build_triple_pool()`** — Combines theme/sentiment/emotion pools
5. **`_build_audience_pool()`** — Builds audience assignments
6. **`build_skeleton(seed)`** — Main function with reproducible seeding
7. **`verify_skeleton(df)`** — Validates distribution requirements

**Key Algorithm**:
```python
def build_skeleton(seed: int = 42) -> pd.DataFrame:
    # 1. Create object blocks (10 blocks × 10 objects = 100)
    object_template = _build_object_block_template()
    
    # 2. Create 1000 core rows (100 objects × 10 rows each)
    core_rows = _build_all_core_rows()
    
    # 3. Cycle through themes/sentiments/emotions
    # 4. Assign audiences based on theme
    # 5. Add numeric codes for all categories
    
    return df
```

### Step 3: Create core/validator.py

**Reference**: [`core/validator.py`](core/validator.py), [`functions.md`](.agents/functions.md#core-validator)

Implement validation functions:
- `validate_dataset(df)` — Main validation entry point
- `validate_columns_exist(df, columns)` — Check required columns
- `validate_column_filled(df, column, min_length)` — Check fill rate
- `print_full_report(df)` — Display validation results

### Step 4: Create core/parser.py

**Reference**: [`core/parser.py`](core/parser.py), [`functions.md`](.agents/functions.md#core-parser)

**Critical Implementation**: 5-level fallback parsing

```python
class JSONParser:
    def parse_batch(self, raw: str, primary_key: str, all_keys: List[str]) -> List[Dict]:
        # Strategy 1: Direct parse
        # Strategy 2: Clean markdown
        # Strategy 3: Fix JSON errors
        # Strategy 4: Line-by-line
        # Strategy 5: Regex extraction
```

### Step 5: Create core/client.py

**Reference**: [`core/client.py`](core/client.py), [`functions.md`](.agents/functions.md#core-client)

**Critical Implementation**: Dual API support

```python
class APIClient:
    def call(self, prompt: str, system_prompt: str = None, temperature: float = None) -> str:
        # Routes to Chat API or Responses API based on USE_OPENAI_SDK
        
    def _call_chat_api(self, ...) -> str:
        # Chat Completions API
        
    def _call_responses_api(self, ...) -> str:
        # Responses API
```

### Step 6: Create agents/task_config.py

**Reference**: [`agents/task_config.py`](agents/task_config.py), [`functions.md`](.agents/functions.md#agents-task_config)

```python
@dataclass
class TaskConfig:
    name: str
    output_columns: List[str]
    primary_column: str
    # ... other fields

class TaskRegistry:
    _tasks: Dict[str, TaskConfig] = {}
    
    @classmethod
    def register(cls, config: TaskConfig): ...
    @classmethod
    def get(cls, name: str) -> TaskConfig: ...
    @classmethod
    def list_tasks(cls) -> List[str]: ...
```

### Step 7: Create agents/base_agent.py

**Reference**: [`agents/base_agent.py`](agents/base_agent.py), [`functions.md`](.agents/functions.md#agents-base_agent)

**Critical Implementation**: 5-Phase Generation Strategy

```python
class BaseAgent:
    def generate(self, skel: List[Dict]) -> List[Dict]:
        # Phase 1: Full batch (batch_size items)
        # Phase 2: Retry gaps (batch_size items)
        # Phase 3: Micro-batches (micro_batch_size items)
        # Phase 4: Single generation
        # Phase 5: Rule-based fallback
```

### Step 8: Create agents/tasks/*.py

**Reference**: [`agents/tasks/`](agents/tasks/), [`functions.md`](.agents/functions.md#agents-tasks)

Create 5 task files with prompt builders:
- `text_task.py` — Text generation
- `img_desc_task.py` — Image description
- `cta_task.py` — Call-to-action
- `audience_task.py` — Audience segments
- `prompt_gen.py` — Prompt generation

Each file implements:
- `build_batch_prompt(rows)` — Batch prompt for multiple rows
- `build_single_prompt(row)` — Single row prompt
- `build_fallback(row)` — Fallback values

### Step 9: Create pipeline/progress.py

**Reference**: [`pipeline/progress.py`](pipeline/progress.py), [`functions.md`](.agents/functions.md#pipeline-progress)

```python
class ProgressManager:
    def __init__(self, task_name: str): ...
    def save(self, df, filled_count): ...
    def load(self) -> Optional[Dict]: ...
    def load_dataframe(self) -> Optional[pd.DataFrame]: ...
    def cleanup(self): ...
    def display_progress(self, progress): ...
```

### Step 10: Create pipeline/thread_safe_progress.py

**Reference**: [`pipeline/thread_safe_progress.py`](pipeline/thread_safe_progress.py), [`functions.md`](.agents/functions.md#pipeline-thread_safe_progress)

```python
class ThreadSafeProgressManager:
    def __init__(self, progress_mgr, task_name): ...
    def save_async(self, data): ...
    def shutdown(self, timeout=5.0): ...
    def wait_for_queue(self, timeout=None): ...
```

### Step 11: Create pipeline/threading.py

**Reference**: [`pipeline/threading.py`](pipeline/threading.py), [`functions.md`](.agents/functions.md#pipeline-threading)

**Critical Implementation**: Thread-safe batch processing

```python
@dataclass(frozen=True)
class Batch:
    idx: int
    rows: List[Dict]
    size: int
    primary_column: str

@dataclass
class BatchResult:
    batch_idx: int
    rows: List[Dict]
    success_count: int
    failed_indices: List[int]
    error: Optional[Exception]
    api_calls: int
    duration: float

class SharedDeduplicationSet:
    def try_add(self, value: str) -> bool: ...  # Thread-safe

class RateLimiter:
    def wait_if_needed(self): ...  # Blocks for rate limiting

class ResultCollector:
    def add_result(self, result: BatchResult): ...
    def get_ordered_results(self) -> List[BatchResult]: ...

class ThreadPoolBatchProcessor:
    def process_all(self, all_rows, batch_size, progress_callback): ...
```

### Step 12: Create pipeline/display.py

**Reference**: [`pipeline/display.py`](pipeline/display.py), [`functions.md`](.agents/functions.md#pipeline-display)

```python
class SpeedColumn(ProgressColumn):
    def render(self, task) -> Text: ...  # Custom rows/sec column

class DisplayManager:
    def __init__(self, verbose=True): ...
    def banner(self, text): ...
    def header(self, text, style): ...
    def success(self, message): ...
    def error(self, message): ...
    def create_progress(self) -> Progress: ...
    def table(self, data, columns): ...
    def task_banner(self, task): ...
    def task_complete(self, task_name, duration): ...
    def resume_prompt(self, progress) -> str: ...
    # ... many more display methods
```

### Step 13: Create pipeline/orchestrator.py

**Reference**: [`pipeline/orchestrator.py`](pipeline/orchestrator.py), [`functions.md`](.agents/functions.md#pipeline-orchestrator)

**Critical Implementation**: Main pipeline orchestration

```python
class DatasetPipeline:
    def __init__(self, verbose=True): ...
    
    def run_task(self, task_name, input_csv=None, force_restart=False, seed=None):
        # 1. Check if task complete
        # 2. If not complete:
        #    - Resume from progress OR
        #    - Start fresh with skeleton/input
        # 3. Run batched generation
        # 4. Save final output
    
    def run_tasks(self, task_names, input_csv=None, force_restart=False, seed=None):
        # Run multiple tasks sequentially
    
    def _fresh_task(self, task, input_csv, seed): ...
    def _resume_task(self, task, progress): ...
    def _run_batched(self, task, df): ...
    def _save_final(self, df, task_name) -> str: ...
```

### Step 14: Create main.py

**Reference**: [`main.py`](main.py), [`functions.md`](.agents/functions.md#main)

**Critical Implementation**: CLI entry point

```python
def find_csv(csv_input=None) -> Optional[str]: ...
def get_available_csvs() -> List[dict]: ...
def select_csv_interactive() -> Optional[str]: ...
def main(): ...
def cmd_run(args): ...
def cmd_generate(args): ...
def cmd_skeleton(args): ...
def cmd_validate(args): ...
def cmd_status(args): ...
def cmd_clean(args): ...
def cmd_tasks(args): ...
def show_help(args=None): ...
```

### Step 15: Create tests

**Reference**: [`testing.md`](.agents/testing.md)

Create test files in this order:
1. `conftest.py` — Shared fixtures
2. `run_tests.py` — Test runner
3. `test_skeleton.py` — Skeleton tests
4. `test_validator.py` — Validator tests
5. `test_parser.py` — Parser tests
6. `test_client.py` — Client tests
7. `test_task_config.py` — TaskConfig tests
8. `test_base_agent.py` — BaseAgent tests
9. `test_progress.py` — Progress tests
10. `test_orchestrator.py` — Orchestrator tests
11. `test_integration.py` — Integration tests

---

## Critical Implementation Details

### THING 1: Skeleton Reproducibility

**File**: [`core/skeleton.py`](core/skeleton.py:141)

The `build_skeleton()` function MUST be reproducible:
```python
def build_skeleton(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)  # Use numpy random generator
    # ... use rng throughout for reproducible results
```

**Verification**:
```python
df1 = build_skeleton(42)
df2 = build_skeleton(42)
assert df1.equals(df2)  # Must be True
```

### THING 2: Perfect Grouping Algorithm

**File**: [`core/skeleton.py`](core/skeleton.py:38)

Object blocks must be perfectly distributed:
```python
OBJECT_BLOCKS = [
    ("shoes", "block_a"), ("phone", "block_a"), ...,  # 10 objects per block
    ("shoes", "block_b"), ("phone", "block_b"), ...,  # 10 blocks total
]
```

### THING 3: 5-Phase Generation

**File**: [`agents/base_agent.py`](agents/base_agent.py:466)

The generation MUST follow this exact order:
1. `_phase_full` — Full batch (batch_size)
2. `_phase_retry` — Retry gaps (batch_size)
3. `_phase_micro` — Micro-batches (micro_batch_size)
4. `_phase_single` — Single items
5. `_phase_fallback` — Rule-based values

### THING 4: JSON Parser Fallback Chain

**File**: [`core/parser.py`](core/parser.py:29)

Parser MUST try strategies in order:
1. `_p1_direct` — Try `json.loads()` directly
2. `_p2_clean` — Strip markdown code blocks
3. `_p3_fix` — Fix trailing commas, missing quotes
4. `_p4_line` — Parse line by line
5. `_p5_regex` — Extract with regex

### THING 5: Thread-Safe Deduplication

**File**: [`pipeline/threading.py`](pipeline/threading.py:50)

`SharedDeduplicationSet.try_add()` MUST be thread-safe:
```python
def try_add(self, value: str) -> bool:
    with self._lock:  # MUST use lock
        if value in self._set:
            return False
        self._set.add(value)
        return True
```

### THING 6: Rate Limiting

**File**: [`pipeline/threading.py`](pipeline/threading.py:99)

Rate limiter MUST block correctly:
```python
def wait_if_needed(self):
    with self.lock:
        # Check if we need to wait
        # Sleep if necessary
```

### THING 7: Progress Save/Resume

**File**: [`pipeline/progress.py`](pipeline/progress.py:15)

Progress MUST save both JSON metadata and CSV data:
- `{task}_progress.json` — Metadata (task_name, total_rows, filled_count)
- `{task}_progress.csv` — Data (DataFrame snapshot)

### THING 8: API Client Dual Mode

**File**: [`core/client.py`](core/client.py:50)

Client MUST support both APIs:
- Chat Completions API (when `USE_OPENAI_SDK=False`)
- Responses API (when `USE_OPENAI_SDK=True`)

### THING 9: Task Registry Pattern

**File**: [`agents/task_config.py`](agents/task_config.py:81)

Tasks MUST be registered at module load:
```python
# At end of each task file:
TaskRegistry.register(TaskConfig(...))
```

### THING 10: Display Manager Verbose Control

**File**: [`pipeline/display.py`](pipeline/display.py:47)

Display methods MUST check `self.verbose`:
```python
def info(self, message: str):
    if self.verbose:
        self.console.print(message, style="cyan")
```

---

## Verification Checklist

After implementing all files, verify:

### Module Imports
```bash
python -c "from config import *; from core import *; from agents import *; from pipeline import *"
```

### Skeleton Tests
```bash
python -m pytest tests/test_skeleton.py -v
```

### Validator Tests
```bash
python -m pytest tests/test_validator.py -v
```

### Parser Tests
```bash
python -m pytest tests/test_parser.py -v
```

### Client Tests
```bash
python -m pytest tests/test_client.py -v
```

### Task Config Tests
```bash
python -m pytest tests/test_task_config.py -v
```

### Base Agent Tests
```bash
python -m pytest tests/test_base_agent.py -v
```

### Progress Tests
```bash
python -m pytest tests/test_progress.py -v
```

### Orchestrator Tests
```bash
python -m pytest tests/test_orchestrator.py -v
```

### Integration Tests
```bash
python -m pytest tests/test_integration.py -v
```

### All Tests
```bash
python tests/run_tests.py
```

### CLI Help
```bash
python main.py --help
```

### Skeleton Generation
```bash
python main.py skeleton --rows 100
```

### Task List
```bash
python main.py tasks
```

---

## Common Mistakes to Avoid

1. **Forgetting to register tasks** — Tasks won't appear without registration
2. **Not using numpy random generator** — Skeleton won't be reproducible
3. **Skipping JSON parser fallback strategies** — Parsing will fail on malformed JSON
4. **Not thread-safe deduplication** — Race conditions in parallel processing
5. **Missing rate limiting** — API rate limits will be hit
6. **Not checking verbose flag** — Output will be too verbose
7. **Wrong distribution math** — Distributions won't match expected values
8. **Forgetting numeric codes** — Skeleton verification will fail
9. **Not handling missing progress files** — Resume will crash
10. **Wrong API routing** — Wrong API will be called based on flag