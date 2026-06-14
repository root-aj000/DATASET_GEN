# Data Models Documentation

This document describes all data structures, schemas, and formats used throughout the codebase.

---

## Table of Contents

1. [Core DataFrame Schemas](#core-dataframe-schemas)
2. [CSV File Formats](#csv-file-formats)
3. [Internal State Structures](#internal-state-structures)
4. [API Request/Response Formats](#api-requestresponse-formats)
5. [Configuration Data Structures](#configuration-data-structures)

---

## Core DataFrame Schemas

### Skeleton DataFrame

The skeleton DataFrame is the foundation structure that defines the dataset layout with guaranteed distributions.

**File**: [`core/skeleton.py`](core/skeleton.py)

```
build_skeleton() -> pd.DataFrame
```

**Schema**:
| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `text` | str | Primary text content | "Amazing product!" |
| `theme` | str | Content theme category | "sports", "tech", "fashion" |
| `sentiment` | str | Overall sentiment | "positive", "negative", "neutral" |
| `emotion` | str | Specific emotion | "joy", "anger", "fear" |
| `trust_safety` | str | Trust/safety indicator | "trustworthy", "caution" |
| `object` | str | Object category | "shoes", "phone", "car" |
| `object_block` | str | Object block for grouping | "block_a", "block_b" |
| `audience` | str | Target audience | "young_adults", "professionals" |
| `cta` | str | Call-to-action text | "Buy now!" |
| `img_desc` | str | Image description | "A red sports car" |
| `img_path` | str | Image file path | "images/car_001.jpg" |
| `keywords` | str | SEO keywords | "running,shoes,sport" |
| `theme_code` | int | Numeric theme code (1-5) | 1, 2, 3, 4, 5 |
| `sentiment_code` | int | Numeric sentiment code | 1, 2, 3 |
| `emotion_code` | int | Numeric emotion code | 1-8 |
| `object_code` | int | Numeric object code | 1-10 |

**Distribution Requirements**:
- Theme: 5 categories, 20% each
- Sentiment: 3 categories, ~33% each
- Emotion: 8 categories, ~12.5% each
- Object: 10 categories, 10% each
- Object blocks: 10 blocks of 10 objects each

---

### Filled DataFrame

DataFrame with AI-generated content added to skeleton columns.

**Schema** (extends skeleton with filled columns):
| Column | Type | Description |
|--------|------|-------------|
| All skeleton columns | - | Unchanged from skeleton |
| `text` | str | AI-generated or original text |
| `cta` | str | AI-generated call-to-action |
| `img_desc` | str | AI-generated image description |
| `audience` | str | AI-generated audience segment |

---

## CSV File Formats

### Input CSV Format

User-provided CSV files should contain at minimum:
| Column | Type | Required | Description |
|--------|------|----------|-------------|
| `text` | str | Yes | Primary text content |
| `theme` | str | Yes | Content theme |
| `sentiment` | str | Yes | Sentiment value |
| `emotion` | str | Yes | Emotion value |
| `object` | str | Yes | Object category |
| `audience` | str | No | Target audience |
| `cta` | str | No | Call-to-action |
| `img_desc` | str | No | Image description |

### Output CSV Format

Generated dataset with all columns filled:
```
text,theme,sentiment,emotion,trust_safety,object,object_block,audience,cta,img_desc,img_path,keywords,theme_code,sentiment_code,emotion_code,object_code
```

---

## Internal State Structures

### Progress Dictionary

**File**: [`pipeline/progress.py`](pipeline/progress.py:15)

```python
class ProgressManager:
    def __init__(self, task_name: str): ...
    def save(self, df: pd.DataFrame, filled_count: int): ...
    def load(self) -> Optional[Dict]: ...
```

**Saved JSON structure** (`{task_name}_progress.json`):
```json
{
    "task_name": "text",
    "total_rows": 1000,
    "filled_count": 750,
    "timestamp": "2024-01-15T10:30:00",
    "columns": ["text", "theme", "sentiment", ...],
    "last_saved_batch": 15
}
```

**Saved CSV structure** (`{task_name}_progress.csv`):
- Same schema as main DataFrame
- Contains all rows with filled values where completed

---

### Batch Structure

**File**: [`pipeline/threading.py`](pipeline/threading.py:27)

```python
@dataclass(frozen=True)
class Batch:
    idx: int                           # Batch index
    rows: List[Dict]                   # Rows to process
    size: int                          # Number of rows
    primary_column: str                # Target column name
```

**BatchResult Structure**:
```python
@dataclass
class BatchResult:
    batch_idx: int                     # Batch index
    rows: List[Dict]                   # Processed rows with results
    success_count: int                 # Number of successful generations
    failed_indices: List[int]          # Indices of failed rows
    error: Optional[Exception]         # Error if batch failed entirely
    api_calls: int                     # Number of API calls made
    duration: float                    # Time taken in seconds
```

---

### Task Configuration

**File**: [`agents/task_config.py`](agents/task_config.py:10)

```python
@dataclass
class TaskConfig:
    name: str                                    # Task identifier
    output_columns: List[str]                    # Columns to generate
    primary_column: str                          # Main output column
    min_length: int = 10                         # Minimum text length
    batch_prompt_builder: Optional[Callable]     # Batch prompt generator
    single_prompt_builder: Optional[Callable]    # Single prompt generator
    fallback_builder: Optional[Callable]         # Fallback value generator
    system_prompt: Optional[str] = None          # System prompt override
    temperature: Optional[float] = None          # Temperature override
    max_retries: int = 3                         # Retry count
    retry_delay: float = 1.0                     # Delay between retries
    deduplicate: bool = True                     # Enable deduplication
```

---

### Shared Deduplication Set

**File**: [`pipeline/threading.py`](pipeline/threading.py:50)

```python
class SharedDeduplicationSet:
    def __init__(self): ...
    def try_add(self, value: str) -> bool: ...   # Returns True if added (unique)
    def contains(self, value: str) -> bool: ...
    def size(self) -> int: ...
```

Thread-safe set for tracking used values across batches.

---

### Rate Limiter

**File**: [`pipeline/threading.py`](pipeline/threading.py:91)

```python
class RateLimiter:
    def __init__(self, max_calls: int, time_window: float): ...
    def wait_if_needed(self): ...  # Blocks until rate limit allows
```

**Parameters**:
- `max_calls`: Maximum API calls allowed
- `time_window`: Time window in seconds (typically 60 for RPM)

---

### Result Collector

**File**: [`pipeline/threading.py`](pipeline/threading.py:140)

```python
class ResultCollector:
    def __init__(self): ...
    def add_result(self, result: BatchResult): ...
    def add_error(self, batch_idx: int, error: Exception): ...
    def get_result(self, batch_idx: int) -> Optional[BatchResult]: ...
    def get_ordered_results(self) -> List[BatchResult]: ...
    def get_merged_rows(self) -> List[Dict]: ...
    def get_failed_batch_indices(self) -> List[int]: ...
    def get_success_count(self) -> int: ...
```

---

### Thread Pool Batch Processor

**File**: [`pipeline/threading.py`](pipeline/threading.py:218)

```python
class ThreadPoolBatchProcessor:
    def __init__(
        self,
        client: APIClient,
        parser: JSONParser,
        task: TaskConfig,
        dedup_set: Optional[SharedDeduplicationSet] = None,
        max_workers: int = 4,
        rate_limiter: Optional[RateLimiter] = None,
        verbose: bool = False
    ): ...
    
    def process_all(
        self,
        all_rows: List[Dict],
        batch_size: int,
        progress_callback: Optional[Callable] = None
    ) -> List[Dict]: ...
```

---

### API Client State

**File**: [`core/client.py`](core/client.py:50)

```python
class APIClient:
    def __init__(self, verbose: bool = False): ...
    
    # Internal state:
    self.verbose: bool
    self.session: requests.Session
    self._api_calls: int = 0
    self._total_tokens: int = 0
    self._prompt_tokens: int = 0
    self._completion_tokens: int = 0
```

---

### JSON Parser State

**File**: [`core/parser.py`](core/parser.py:12)

```python
class JSONParser:
    def __init__(self, verbose: bool = False): ...
    
    # Parsing strategies (tried in order):
    # 1. _p1_direct: Direct JSON parse
    # 2. _p2_clean: Clean markdown then parse
    # 3. _p3_fix: Fix common JSON errors
    # 4. _p4_line: Line-by-line parsing
    # 5. _p5_regex: Regex extraction
```

---

### Base Agent State

**File**: [`agents/base_agent.py`](agents/base_agent.py:391)

```python
class BaseAgent:
    def __init__(self, task: TaskConfig, verbose: bool = False): ...
    
    # Internal state:
    self.task: TaskConfig
    self.client: APIClient
    self.parser: JSONParser
    self._dedup_set: Set[str] = set()
    self._phase_methods: List[str] = [
        '_phase_full', '_phase_retry', '_phase_micro', 
        '_phase_single', '_phase_fallback'
    ]
```

**Generation Phases**:
1. `_phase_full`: Full batch generation
2. `_phase_retry`: Retry failed items in batches
3. `_phase_micro`: Smaller batches for remaining items
4. `_phase_single`: Individual generation for stragglers
5. `_phase_fallback`: Rule-based fallback values

---

### Display Manager State

**File**: [`pipeline/display.py`](pipeline/display.py:47)

```python
class DisplayManager:
    def __init__(self, verbose: bool = True): ...
    
    # Internal state:
    self.verbose: bool
    self.console: Console
    self._spinners: Dict[str, Spinner] = {}
```

---

## API Request/Response Formats

### Chat Completions Request

```python
{
    "model": "gpt-4o-mini",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Generate content..."}
    ],
    "temperature": 0.7,
    "max_tokens": 4000,
    "stream": True
}
```

### Responses API Request

```python
{
    "model": "gpt-4o-mini",
    "input": "Generate content...",
    "temperature": 0.7,
    "max_output_tokens": 4000,
    "stream": True
}
```

### Expected Response Format (JSON)

```json
[
    {
        "text": "Generated text content",
        "additional_field": "Additional value"
    },
    {
        "text": "Another generated text",
        "additional_field": "Another value"
    }
]
```

---

## Configuration Data Structures

### Config Module

**File**: [`config.py`](config.py)

**Key Constants**:
```python
# Distribution settings
THEME_DISTRIBUTION: Dict[str, float] = {...}
SENTIMENT_DISTRIBUTION: Dict[str, float] = {...}
EMOTION_DISTRIBUTION: Dict[str, float] = {...}
OBJECT_DISTRIBUTION: Dict[str, float] = {...}

# Object blocks for perfect grouping
OBJECT_BLOCKS: List[Tuple[str, str]] = [...]

# Audience pools
AUDIENCE_POOLS: Dict[str, List[str]] = {...}

# API settings
DEFAULT_MODEL: str = "gpt-4o-mini"
DEFAULT_TEMPERATURE: float = 0.7
MAX_RETRIES: int = 3
RETRY_DELAY: float = 1.0

# Rate limiting
RATE_LIMIT_CALLS: int = 500
RATE_LIMIT_WINDOW: float = 60.0

# Batch processing
DEFAULT_BATCH_SIZE: int = 10
DEFAULT_MICRO_BATCH_SIZE: int = 3
MAX_WORKERS: int = 4

# Paths
OUTPUT_DIR: str = "generated_datasets"
PROGRESS_DIR: str = ".progress"
```

---

### Validation Rules

**File**: [`core/validator.py`](core/validator.py:44)

```python
def validate_dataset(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Returns: (is_valid, list_of_errors)
    """
```

**Validation Checks**:
- Column existence
- Column fill rates
- Distribution matching
- Brand name detection
- Text quality (duplicates, empty)
- Cross-tabulation integrity
- Forbidden combinations

---

## Task Registry

**File**: [`agents/task_config.py`](agents/task_config.py:81)

```python
class TaskRegistry:
    _tasks: Dict[str, TaskConfig] = {}
    
    @classmethod
    def register(cls, config: TaskConfig) -> None: ...
    
    @classmethod
    def get(cls, name: str) -> TaskConfig: ...
    
    @classmethod
    def list_tasks(cls) -> List[str]: ...
    
    @classmethod
    def all(cls) -> Dict[str, TaskConfig]: ...
```

---

## Data Flow Summary

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT PHASE                              │
├─────────────────────────────────────────────────────────────────┤
│  User CSV or Skeleton Generation                                │
│         │                                                      │
│         ▼                                                      │
│  ┌─────────────────┐                                           │
│  │ Skeleton DF     │ ── verify_skeleton() ──► Validation       │
│  │ (base columns)  │                                           │
│  └─────────────────┘                                           │
└─────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    GENERATION PHASE                             │
├─────────────────────────────────────────────────────────────────┤
│  BaseAgent.generate()                                           │
│         │                                                      │
│         ├─► Phase 1: _phase_full()     [batch_size rows]       │
│         │         │                                            │
│         │         ├─► _call_batch()                            │
│         │         │         │                                  │
│         │         │         ▼                                  │
│         │         │    APIClient.call()                        │
│         │         │         │                                  │
│         │         │         ▼                                  │
│         │         │    JSONParser.parse_batch()                │
│         │         │         │                                  │
│         │         │         ▼                                  │
│         │         │    List[Dict] results                      │
│         │         │                                            │
│         │         └─► _fill() ──► result List[Dict]            │
│         │                                                      │
│         ├─► Phase 2: _phase_retry()    [gaps only]             │
│         ├─► Phase 3: _phase_micro()    [micro-batches]         │
│         ├─► Phase 4: _phase_single()   [individual]            │
│         └─► Phase 5: _phase_fallback() [rule-based]            │
└─────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                     OUTPUT PHASE                                │
├─────────────────────────────────────────────────────────────────┤
│  ThreadPoolBatchProcessor.process_all()                         │
│         │                                                      │
│         ├─► ProgressManager.save()                             │
│         │         │                                            │
│         │         ├──► {task}_progress.json                    │
│         │         └──► {task}_progress.csv                     │
│         │                                                      │
│         └─► Final CSV output                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Type Hints Summary

| Type | Description |
|------|-------------|
| `pd.DataFrame` | Pandas DataFrame |
| `List[Dict]` | List of row dictionaries |
| `Dict[str, Any]` | Generic string-keyed dict |
| `Optional[T]` | T or None |
| `Callable` | Function/callable |
| `Tuple[T1, T2]` | Fixed-size tuple |
| `Set[str]` | Set of strings |
| `Dict[str, float]` | String to float mapping |