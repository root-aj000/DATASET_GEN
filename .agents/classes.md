# Complete Class Registry

**Total classes across codebase: 88 (including test classes)**

---

## Core Classes (Non-Test)

### File: `core/client.py`

---

## `APIClient`

- **Line number:** 50
- **Purpose:** Unified API client supporting Chat Completions and Responses APIs with streaming and thinking modes
- **Design Pattern:** Facade / Strategy
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.verbose` (bool): Enable verbose logging
- `self._api_calls` (int): Counter for API calls made
- `self._reasoning_chars` (int): Counter for reasoning content characters
- `self.client`: OpenAI client instance (if USE_OPENAI_SDK) or None
- `self._mode` (str): "OpenAI SDK" or "Raw requests"
- `self.session`: Retry-enabled requests session
- `self.headers` (dict): HTTP headers for raw requests mode

**Class Variables:** None

**All Methods:**
1. `__init__(self, verbose: bool = False)` → see functions.md
2. `_log(self, msg: str)` → see functions.md
3. `call(self, prompt, system, temperature, log_label, extra_body, api_type)` → see functions.md
4. `_call_chat_api(self, prompt, system, temp, extra_body)` → see functions.md
5. `_call_responses_api(self, prompt, system, temp, extra_body)` → see functions.md
6. `_call_chat_sdk(self, prompt, system, temp, extra_body)` → see functions.md
7. `_handle_chat_stream_sdk(self, completion)` → see functions.md
8. `_log_usage(self, completion)` → see functions.md
9. `_log_reasoning(self, reasoning_chunks)` → see functions.md
10. `_log_usage_obj(self, usage)` → see functions.md
11. `_call_chat_raw(self, prompt, system, temp, extra_body)` → see functions.md
12. `_call_responses_sdk(self, prompt, system, temp, extra_body)` → see functions.md
13. `_call_responses_raw(self, prompt, system, temp, extra_body)` → see functions.md
14. `_handle_responses_stream_sdk(self, completion)` → see functions.md

**Properties:**
- `api_calls` (int): Returns `_api_calls` counter
- `reasoning_chars` (int): Returns `_reasoning_chars` counter

**Usage Pattern:**
```python
from core.client import APIClient
client = APIClient(verbose=True)
response = client.call(prompt, system="You are helpful", temperature=0.7)
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Composed with: None (uses external session)
- Used by: `BaseAgent` in `agents/base_agent.py`

**Invariants:**
- `_api_calls` always >= 0
- `_mode` is either "OpenAI SDK" or "Raw requests"

---

## File: `core/parser.py`

---

## `JSONParser`

- **Line number:** 12
- **Purpose:** Parses LLM JSON output using 5 fallback strategies
- **Design Pattern:** Strategy / Chain of Responsibility
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.verbose` (bool): Enable verbose logging

**Class Variables:** None

**All Methods:**
1. `__init__(self, verbose: bool = False)` → see functions.md
2. `_log(self, msg: str)` → see functions.md
3. `parse_batch(self, raw, primary_key, all_keys)` → see functions.md
4. `_p1_direct(self, raw, primary_key)` → see functions.md
5. `_p2_clean(self, raw, primary_key)` → see functions.md
6. `_p3_fix(self, raw, primary_key, all_keys)` → see functions.md
7. `_p4_line(self, raw, primary_key, all_keys)` → see functions.md
8. `_p5_regex(self, raw, primary_key, all_keys)` → see functions.md
9. `parse_single(self, raw, keys, min_length)` → see functions.md
10. `_extract_from_text(self, raw, keys)` → see functions.md
11. `_fix_colons(self, text)` → see functions.md
12. `clean_text(self, text)` → see functions.md

**Usage Pattern:**
```python
from core.parser import JSONParser
parser = JSONParser(verbose=True)
items = parser.parse_batch(raw_response, 'text', ['text', 'keywords'])
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Used by: `BaseAgent` in `agents/base_agent.py`

**Invariants:**
- `parse_batch` always returns list (may be empty)
- `parse_single` always returns dict (may be empty)

---

## File: `agents/task_config.py`

---

## `TaskConfig`

- **Line number:** 11
- **Purpose:** Configuration dataclass for a single generation task
- **Design Pattern:** Dataclass / Strategy
- **Metaclass:** None
- **Decorators:** `@dataclass`

**Instance Attributes (dataclass fields):**
- `self.name` (str): Task identifier (e.g., "text", "img_desc")
- `self.output_columns` (List[str]): Column names to fill (e.g., ["text", "keywords"])
- `self.primary_column` (str): Primary column for validation (auto-set to first output_column)
- `self.min_length` (int): Minimum length for "filled" check. Default: 10
- `self.system_prompt` (str): System prompt for batch generation
- `self.system_prompt_single` (str): System prompt override for single generation
- `self.batch_prompt_builder` (Optional[Callable]): fn(rows) -> str
- `self.single_prompt_builder` (Optional[Callable]): fn(row, variation) -> str
- `self.fallback_builder` (Optional[Callable]): fn(row) -> dict
- `self.deduplicate` (bool): Track used values to avoid duplicates. Default: True
- `self.temperature` (Optional[float]): Override config temperature
- `self.max_retries` (Optional[int]): Override max retries
- `self.retry_delay` (Optional[float]): Override retry delay

**Class Variables:** None

**All Methods:**
1. `__post_init__(self)` → see functions.md — validates and sets defaults
2. `get_system_prompt_single(self)` → see functions.md

**Usage Pattern:**
```python
from agents.task_config import TaskConfig
task = TaskConfig(
    name="text",
    output_columns=["text", "keywords"],
    primary_column="text",
    min_length=8,
    system_prompt="You are an expert ad-copy writer.",
    batch_prompt_builder=build_batch_prompt,
    single_prompt_builder=build_single_prompt,
    fallback_builder=build_fallback,
)
```

**Relationships:**
- Inherits from: `dataclass`
- Inherited by: None
- Used by: `BaseAgent`, `TaskRegistry`, `DatasetPipeline`

**Invariants:**
- `output_columns` must have at least one element
- `primary_column` must be in `output_columns`

---

## `TaskRegistry`

- **Line number:** 81
- **Purpose:** Registry of all available tasks (singleton pattern)
- **Design Pattern:** Singleton / Registry
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:** None (uses class-level `_tasks`)

**Class Variables:**
- `_tasks` (Dict[str, TaskConfig]): Registry of task_name -> TaskConfig

**All Methods:**
1. `register(cls, task: TaskConfig)` → see functions.md
2. `get(cls, name: str) -> Optional[TaskConfig]` → see functions.md
3. `list_tasks(cls) -> List[str]` → see functions.md
4. `all(cls) -> Dict[str, TaskConfig]` → see functions.md

**Usage Pattern:**
```python
from agents.task_config import TaskRegistry
TaskRegistry.register(my_task)
task = TaskRegistry.get("text")
tasks = TaskRegistry.list_tasks()
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Used by: `main.py`, `pipeline/orchestrator.py`

**Invariants:**
- `_tasks` keys are task names, values are TaskConfig instances
- Each task name is unique

---

## File: `agents/base_agent.py`

---

## `BaseAgent`

- **Line number:** 391
- **Purpose:** Generic 5-phase generation engine that works with ANY TaskConfig
- **Design Pattern:** Strategy / Template Method
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.task` (TaskConfig): Task configuration
- `self.verbose` (bool): Enable verbose logging
- `self.client` (APIClient): API client instance
- `self.parser` (JSONParser): JSON parser instance
- `self._used_values` (Set[str]): Deduplication tracking set
- `self._api_calls` (int): Counter for API calls

**Class Variables:** None

**All Methods (5-Phase Generation):**
1. `__init__(self, task: TaskConfig, verbose: bool = False)` → see functions.md
2. `generate(self, rows: List[Dict], batch_label: str = "")` → see functions.md — main entry point
3. `_phase_full(self, skel, result, label, total)` → see functions.md — Phase 1
4. `_phase_retry(self, skel, result, label, total)` → see functions.md — Phase 2
5. `_phase_micro(self, skel, result, label, total)` → see functions.md — Phase 3
6. `_phase_single(self, skel, result, label, total)` → see functions.md — Phase 4
7. `_phase_fallback(self, skel, result, label, total)` → see functions.md — Phase 5

**Helper Methods:**
8. `_call_batch(self, rows, label)` → see functions.md
9. `_single_generate(self, row, label)` → see functions.md
10. `_find_gaps(self, result)` → see functions.md
11. `_fill(self, result, items, indices)` → see functions.md
12. `_is_valid(self, values)` → see functions.md
13. `_apply_values(self, row, values)` → see functions.md
14. `_count_filled(self, result)` → see functions.md
15. `_log(self, msg)` → see functions.md
16. `load_existing_values(self, existing)` → see functions.md

**Usage Pattern:**
```python
from agents.base_agent import BaseAgent
from agents.task_config import TaskRegistry

task = TaskRegistry.get("text")
agent = BaseAgent(task, verbose=True)
result = agent.generate(rows, batch_label="batch001")
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Composed with: `APIClient`, `JSONParser`
- Used by: `DatasetPipeline`, `ThreadPoolBatchProcessor`

**Invariants:**
- `generate` always returns list of same length as input
- All rows in result have output_columns initialized

---

## File: `pipeline/progress.py`

---

## `ProgressManager`

- **Line number:** 15
- **Purpose:** Manages progress save/load/resume for any task
- **Design Pattern:** Memento / Persistence
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.task_name` (str): Name of the task
- `self.progress_file` (str): Path to JSON progress file
- `self.progress_csv` (str): Path to CSV progress file

**Class Variables:** None

**All Methods:**
1. `__init__(self, task_name: str)` → see functions.md
2. `save(self, df, completed_batches, total_batches, primary_column, min_length)` → see functions.md
3. `load(self) -> Optional[Dict]` → see functions.md
4. `load_dataframe(self) -> Optional[pd.DataFrame]` → see functions.md
5. `cleanup(self)` → see functions.md
6. `display_progress(self, progress: Dict)` → see functions.md

**Usage Pattern:**
```python
from pipeline.progress import ProgressManager

progress_mgr = ProgressManager("text")
progress_mgr.save(df, completed_batches=5, total_batches=10, primary_column="text")
progress = progress_mgr.load()
progress_mgr.cleanup()
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Used by: `DatasetPipeline`

**Invariants:**
- progress_file and progress_csv are in OUTPUT_DIR with task name in filename

---

## File: `pipeline/thread_safe_progress.py`

---

## `ThreadSafeProgressManager`

- **Line number:** 18
- **Purpose:** Thread-safe wrapper around ProgressManager using background writer thread
- **Design Pattern:** Proxy / Thread-Safe Wrapper
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self._progress_mgr` (ProgressManager): Underlying progress manager
- `self._task_name` (str): Task name
- `self._queue` (queue.Queue): Queue for save operations
- `self._lock` (threading.Lock): Lock for state
- `self._stop_event` (threading.Event): Event to stop writer thread
- `self._writer_thread` (threading.Thread): Background writer thread

**Class Variables:** None

**All Methods:**
1. `__init__(self, progress_mgr: ProgressManager, task_name: str)` → see functions.md
2. `save_async(self, df, completed_batches, total_batches, primary_column, min_length)` → see functions.md
3. `_writer_loop(self)` → see functions.md
4. `_do_save(self, data)` → see functions.md
5. `stop(self)` → see functions.md

**Usage Pattern:**
```python
from pipeline.thread_safe_progress import ThreadSafeProgressManager

safe_mgr = ThreadSafeProgressManager(progress_mgr, "text")
safe_mgr.save_async(df, 5, 10, "text", 8)
# Later...
safe_mgr.stop()
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Wraps: `ProgressManager`
- Used by: `ThreadPoolBatchProcessor`

**Invariants:**
- Writer thread runs until `stop()` is called
- All saves go through queue to prevent corruption

---

## File: `pipeline/threading.py`

---

## `Batch`

- **Line number:** 28
- **Purpose:** Immutable batch container for thread-safe batch processing
- **Design Pattern:** Value Object / Dataclass
- **Metaclass:** None
- **Decorators:** `@dataclass(frozen=True)`

**Instance Attributes (frozen dataclass):**
- `self.batch_idx` (int): Batch index
- `self.start_idx` (int): Start row index
- `self.end_idx` (int): End row index
- `self.rows` (List[Dict]): List of row dicts

**Class Variables:** None

**All Methods:** None (frozen dataclass - data only)

**Usage Pattern:**
```python
from pipeline.threading import Batch
batch = Batch(batch_idx=0, start_idx=0, end_idx=30, rows=rows)
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Used by: `ThreadPoolBatchProcessor`

**Invariants:** (frozen=True means immutable after creation)

---

## `BatchResult`

- **Line number:** 42
- **Purpose:** Result of processing a single batch
- **Design Pattern:** Dataclass
- **Metaclass:** None
- **Decorators:** `@dataclass`

**Instance Attributes:**
- `self.batch_idx` (int): Batch index
- `self.rows` (List[Dict]): Processed rows
- `self.error` (Optional[Exception]): Error if any
- `self.retry_count` (int): Number of retries attempted

**Class Variables:** None

**All Methods:** None (dataclass - data only)

**Usage Pattern:**
```python
from pipeline.threading import BatchResult
result = BatchResult(batch_idx=0, rows=processed_rows)
```

**Relationships:**
- Inherits from: None
- Inherited by: `ResultCollector`
- Used by: `ThreadPoolBatchProcessor`

---

## `SharedDeduplicationSet`

- **Line number:** 50
- **Purpose:** Thread-safe set for tracking used values across all agents
- **Design Pattern:** Thread-Safe Container
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self._used` (Set[str]): Set of used values
- `self._lock` (threading.Lock): Lock for thread safety

**Class Variables:** None

**All Methods:**
1. `__init__(self)` → see functions.md
2. `try_add(self, value: str) -> bool` → see functions.md
3. `contains(self, value: str) -> bool` → see functions.md
4. `size(self) -> int` → see functions.md

**Usage Pattern:**
```python
from pipeline.threading import SharedDeduplicationSet
dedup = SharedDeduplicationSet()
if dedup.try_add("unique_value"):
    # Value was new
else:
    # Value was duplicate
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Used by: `ThreadPoolBatchProcessor`

**Invariants:**
- `_used` always contains unique values
- All operations are thread-safe via lock

---

## `RateLimiter`

- **Line number:** 91
- **Purpose:** Token bucket rate limiter for API calls
- **Design Pattern:** Rate Limiting
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.max_calls` (int): Maximum calls per window
- `self.time_window` (float): Time window in seconds
- `self._tokens` (float): Current token count
- `self._last_update` (float): Last update timestamp
- `self._lock` (threading.Lock): Lock for thread safety

**Class Variables:** None

**All Methods:**
1. `__init__(self, max_calls: int, time_window: float)` → see functions.md
2. `acquire(self)` → see functions.md

**Usage Pattern:**
```python
from pipeline.threading import RateLimiter
limiter = RateLimiter(max_calls=35, time_window=60.0)
limiter.acquire()  # Blocks until token available
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Used by: `ThreadPoolBatchProcessor`

**Invariants:**
- Token count never exceeds max_calls
- Tokens refill over time

---

## `ResultCollector`

- **Line number:** 140
- **Purpose:** Collects results from worker threads
- **Design Pattern:** Collector / Gatherer
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self._results` (List[BatchResult]): List of results
- `self._lock` (threading.Lock): Lock for thread safety
- `self._total_batches` (int): Total batches expected

**Class Variables:** None

**All Methods:**
1. `__init__(self, total_batches: int)` → see functions.md
2. `add_result(self, result: BatchResult)` → see functions.md
3. `get_results(self) -> List[BatchResult]` → see functions.md
4. `get_errors(self) -> List[Exception]` → see functions.md

**Usage Pattern:**
```python
from pipeline.threading import ResultCollector
collector = ResultCollector(total_batches=10)
collector.add_result(result)
all_results = collector.get_results()
errors = collector.get_errors()
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Used by: `ThreadPoolBatchProcessor`

**Invariants:**
- `_results` length <= `_total_batches`

---

## `ThreadPoolBatchProcessor`

- **Line number:** 218
- **Purpose:** Thread pool executor for parallel batch processing
- **Design Pattern:** Executor / Worker Pool
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.task` (TaskConfig): Task configuration
- `self.verbose` (bool): Enable verbose logging
- `self.max_workers` (int): Maximum worker threads
- `self.rate_limiter` (RateLimiter): Rate limiter instance
- `self.dedup` (SharedDeduplicationSet): Shared deduplication
- `self.executor` (ThreadPoolExecutor): Thread pool executor

**Class Variables:** None

**All Methods:**
1. `__init__(self, task, verbose, max_workers, rate_limiter, dedup)` → see functions.md
2. `process_batches(self, batches, progress_callback)` → see functions.md
3. `_process_single(self, batch)` → see functions.md
4. `_worker(self, batch, collector, progress_callback)` → see functions.md

**Usage Pattern:**
```python
from pipeline.threading import ThreadPoolBatchProcessor

processor = ThreadPoolBatchProcessor(
    task=task,
    verbose=True,
    max_workers=12,
    rate_limiter=limiter,
    dedup=dedup
)
results = processor.process_batches(batches, progress_callback)
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Composed with: `RateLimiter`, `SharedDeduplicationSet`
- Used by: `DatasetPipeline`

**Invariants:**
- All batches are processed exactly once
- Results order matches batch order

---

## File: `pipeline/display.py`

---

## `SpeedColumn`

- **Line number:** 37
- **Purpose:** Custom Rich progress column showing rows/sec
- **Design Pattern:** Custom Component
- **Metaclass:** None
- **Decorators:** None (inherits from `ProgressColumn`)

**Instance Attributes:** Inherited from ProgressColumn

**Class Variables:** None

**All Methods:**
1. `render(self, task)` → see functions.md

**Usage Pattern:**
```python
from pipeline.display import SpeedColumn
column = SpeedColumn()
```

**Relationships:**
- Inherits from: `ProgressColumn` (from rich)
- Inherited by: None
- Used by: `DisplayManager`

---

## `DisplayManager`

- **Line number:** 47
- **Purpose:** Rich display manager for beautiful terminal output with fallback
- **Design Pattern:** Facade
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.verbose` (bool): Enable verbose output
- `self.console` (Console): Rich Console instance (or None)
- `self._start_time` (float): Start time for timing
- `self._batch_times` (List[float]): List of batch times

**Class Variables:** None

**All Methods (40+ methods):**
1. `__init__(self, verbose: bool = True)` → see functions.md
2. `banner(self, title, subtitle, data, style)` → see functions.md
3. `progress(self, current, total, description)` → see functions.md
4. `table(self, title, columns, rows)` → see functions.md
5. `info(self, message)` → see functions.md
6. `success(self, message)` → see functions.md
7. `warning(self, message)` → see functions.md
8. `error(self, message)` → see functions.md
9. `update_progress(self, task_id, completed, total)` → see functions.md
10. `start_group(self, title)` → see functions.md
11. `end_group(self)` → see functions.md
12. `clear(self)` → see functions.md
13. `rule(self, title, style)` → see functions.md
14. And 25+ more display methods...

**Usage Pattern:**
```python
from pipeline.display import DisplayManager
display = DisplayManager(verbose=True)
display.banner("Pipeline", "Starting generation")
display.info("Processing batch 1/10")
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Used by: `DatasetPipeline`

**Invariants:**
- Falls back to basic print if Rich not available

---

## File: `pipeline/orchestrator.py`

---

## `DatasetPipeline`

- **Line number:** 359
- **Purpose:** Unified pipeline orchestrating skeleton building, task execution, and saving
- **Design Pattern:** Facade / Orchestrator
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.verbose` (bool): Enable verbose output
- `self.display` (DisplayManager): Display manager instance
- `self._progress_managers` (Dict): Cache of progress managers

**Class Variables:** None

**All Methods:**
1. `__init__(self, verbose: bool = True)` → see functions.md
2. `run_task(self, task_name, input_csv, seed, force_restart)` → see functions.md
3. `run_tasks(self, task_names, seed, force_restart)` → see functions.md
4. `_fresh_task(self, task, progress_mgr, input_csv, seed)` → see functions.md
5. `_resume_task(self, task, progress_mgr, progress)` → see functions.md
6. `_run_batched(self, task, df, progress_mgr, start_batch)` → see functions.md
7. `_save_final(self, df, task_name)` → see functions.md
8. `_is_task_complete(self, df, task)` → see functions.md
9. `_count_filled(self, df, task)` → see functions.md
10. `_is_row_filled(self, row, primary_column, min_length)` → see functions.md
11. `_banner(self, task)` → see functions.md

**Usage Pattern:**
```python
from pipeline.orchestrator import DatasetPipeline

pipeline = DatasetPipeline(verbose=True)
df = pipeline.run_task("text", seed=42)
df = pipeline.run_tasks(["text", "img_desc", "cta", "audience"])
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Composed with: `DisplayManager`, `ProgressManager`, `BaseAgent`
- Used by: `main.py`

**Invariants:**
- `run_task` always returns DataFrame (may be empty on error)
- Progress is saved after each batch

---

## File: `utils_verbose.py`

---

## `DebugTimer`

- **Line number:** 176
- **Purpose:** Context manager for timing code blocks
- **Design Pattern:** Context Manager
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.label` (str): Label for the timed block
- `self.depth` (int): Stack depth for caller info
- `self.start_time` (float): Start time (set in __enter__)

**Class Variables:** None

**All Methods:**
1. `__init__(self, label: str, depth: int)` → see functions.md
2. `__enter__(self)` → see functions.md
3. `__exit__(self, exc_type, exc_val, exc_tb)` → see functions.md

**Usage Pattern:**
```python
from utils_verbose import DebugTimer
with DebugTimer("operation"):
    do_work()
```

**Relationships:**
- Inherits from: None
- Inherited by: None
- Used by: `debug_timing()` function

---

## `VerboseContext`

- **Line number:** 216
- **Purpose:** Context manager for verbose block
- **Design Pattern:** Context Manager
- **Metaclass:** None
- **Decorators:** None

**Instance Attributes:**
- `self.enabled` (bool): Whether verbose should be enabled in block

**Class Variables:** None

**All Methods:**
1. `__init__(self, enabled: bool)` → see functions.md
2. `__enter__(self)` → see functions.md
3. `__exit__(self, exc_type, exc_val, exc_tb)` → see functions.md

**Usage Pattern:**
```python
from utils_verbose import VerboseContext
with VerboseContext(True):
    # Verbose enabled in this block
    debug("message")
```

**Relationships:**
- Inherits from: None
- Inherited by: None

---

## Test Classes Summary

The following test classes exist in test files (88 - 13 core = 75 test classes):

| File | Test Classes |
|------|--------------|
| `tests/test_base_agent.py` | TestBaseAgentInit, TestBaseAgentGenerate, TestBaseAgentPhases, TestBaseAgentFillHelpers, TestBaseAgentValidation, TestBaseAgentStats, TestBaseAgentDeduplication |
| `tests/test_client.py` | TestAPIClientInit, TestAPIClientCall, TestAPIClientChatAPI, TestAPIClientResponsesAPI, TestAPIClientLogging, TestAPIClientConvenienceMethods, TestAPIClientEdgeCases |
| `tests/test_integration.py` | TestSkeletonValidation, TestDistributionIntegrity, TestTaskConfigWithSkeleton, TestDataFrameIntegrity, TestConfigConsistency, TestModuleImports, TestEndToEndSkeleton, TestEdgeCaseIntegrations |
| `tests/test_orchestrator.py` | TestDatasetPipelineInit, TestDatasetPipelineCompletion, TestDatasetPipelineRunTask, TestDatasetPipelineRunTasks, TestDatasetPipelineFreshTask, TestDatasetPipelineResumeTask, TestDatasetPipelineBatched, TestDatasetPipelineSave, TestDatasetPipelineEdgeCases |
| `tests/test_parser.py` | TestJSONParserInit, TestJSONParserParseBatch, TestJSONParserParseSingle, TestJSONParserStrategies, TestJSONParserCleanText, TestJSONParserEdgeCases |
| `tests/test_progress.py` | TestProgressManagerInit, TestProgressManagerSave, TestProgressManagerLoad, TestProgressManagerLoadDataframe, TestProgressManagerCleanup, TestProgressManagerDisplay, TestProgressManagerEdgeCases |
| `tests/test_skeleton.py` | TestObjectBlockTemplate, TestBuildCoreRows, TestBuildSkeleton, TestVerifySkeleton, TestAuxiliaryPools, TestVerifyGrouping, TestSkeletonEdgeCases, TestDistributionChecks |
| `tests/test_task_config.py` | TestTaskConfigInit, TestTaskConfigValidation, TestTaskConfigPrompts, TestTaskConfigTemperature, TestTaskRegistry, TestTaskConfigEdgeCases, TestTaskConfigDataclassFields |
| `tests/test_validator.py` | TestValidateColumns, TestValidateColumnFilled, TestValidateDataset, TestValidateDatasetDistributions, TestValidateBrandNames, TestValidateTextQuality, TestValidateCrossTabs, TestPrintFullReport, TestValidatorEdgeCases, TestValidatorForbiddenCombos |

---

## Verification Checklist

- **Total classes found: 88**
- **Core classes (non-test): 13**
  - `APIClient` ✓
  - `JSONParser` ✓
  - `TaskConfig` ✓
  - `TaskRegistry` ✓
  - `BaseAgent` ✓
  - `ProgressManager` ✓
  - `ThreadSafeProgressManager` ✓
  - `Batch` ✓
  - `BatchResult` ✓
  - `SharedDeduplicationSet` ✓
  - `RateLimiter` ✓
  - `ResultCollector` ✓
  - `ThreadPoolBatchProcessor` ✓
  - `SpeedColumn` ✓
  - `DisplayManager` ✓
  - `DatasetPipeline` ✓
  - `DebugTimer` ✓
  - `VerboseContext` ✓

- **Test classes: 75+** (documented in summary above)