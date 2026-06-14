# Coding Conventions & Patterns

## Naming Conventions

### Functions
- **Pattern:** `snake_case`
- **Prefixes observed:**
  - `get_` — Getters (e.g., `get_retry_session()`, `get_task_list()`)
  - `build_` — Builders (e.g., `build_skeleton()`, `build_batch_prompt()`)
  - `is_` — Boolean checks (e.g., `is_verbose()`, `is_task_complete()`)
  - `validate_` — Validation functions (e.g., `validate_dataset()`)
  - `print_` — Output functions (e.g., `print_full_report()`)
  - `_` (leading underscore) — Private/module-level (e.g., `_build_pool()`, `_phase_full()`)
- **Examples:**
  ```python
  def get_retry_session(): ...
  def build_skeleton(seed: int = 42) -> pd.DataFrame: ...
  def is_verbose() -> bool: ...
  def _find_gaps(self, result): ...
  ```

### Classes
- **Pattern:** `PascalCase`
- **Suffixes observed:**
  - `Agent` — Agent classes (e.g., `BaseAgent`)
  - `Config` — Configuration dataclasses (e.g., `TaskConfig`)
  - `Registry` — Registry pattern (e.g., `TaskRegistry`)
  - `Manager` — Manager classes (e.g., `ProgressManager`, `DisplayManager`)
  - `Parser` — Parser classes (e.g., `JSONParser`)
  - `Processor` — Processor classes (e.g., `ThreadPoolBatchProcessor`)
  - `Column` — UI components (e.g., `SpeedColumn`)
- **Examples:**
  ```python
  class BaseAgent: ...
  class TaskConfig: ...
  class ProgressManager: ...
  ```

### Variables
- **Pattern:** `snake_case`
- **Examples:**
  ```python
  batch_size = 30
  primary_column = "text"
  api_calls = 0
  ```
- **Instance variables:** Prefixed with `self.` (e.g., `self.task`, `self.verbose`)
- **Private variables:** Leading underscore (e.g., `_used_values`, `_api_calls`)

### Constants
- **Pattern:** `UPPER_SNAKE_CASE`
- **Location:** Defined in `config.py`
- **Examples:**
  ```python
  NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
  TOTAL_ROWS = 3240
  BASE_UNIT = 180
  TEXT_BATCH_SIZE = 30
  ```

### Files
- **Pattern:** `snake_case.py`
- **Examples:**
  - `main.py`, `config.py`, `utils.py`, `utils_verbose.py`
  - `base_agent.py`, `task_config.py`, `skeleton.py`, `validator.py`
  - `orchestrator.py`, `progress.py`, `threading.py`, `display.py`

### Private/Internal
- **Single underscore prefix:** `_private_function()`, `_used_values`
- **Double underscore prefix:** Rarely used
- **Dunder (double underscore):** Standard Python (e.g., `__init__`, `__enter__`, `__exit__`)

### Test Functions
- **Pattern:** `test_` prefix
- **Class pattern:** `Test` prefix (e.g., `class TestBaseAgentInit:`)
- **Examples:**
  ```python
  def test_init_basic(self): ...
  def test_generate_empty_input(self): ...
  class TestBaseAgentInit: ...
  ```

---

## Code Patterns Used

### Error Handling Pattern
- **Style:** Try/except with specific exception types
- **Examples:**
  ```python
  # Pattern 1: Catch and return None/default
  try:
      d = json.loads(raw)
      return d
  except json.JSONDecodeError:
      return []
  
  # Pattern 2: Catch, log, and re-raise
  try:
      completion = self.client.chat.completions.create(**kwargs)
  except Exception as e:
      self._log(f" ✗ Chat API: {e}")
      return None
  
  # Pattern 3: Validation with early return
  if not self.output_columns:
      raise ValueError(f"Task '{self.name}' must have at least one output_column")
  ```

### Logging Pattern
- **Style:** Conditional logging based on verbose flag
- **Examples:**
  ```python
  # In classes
  def _log(self, msg: str):
      if self.verbose:
          print(msg)
  
  # Module-level
  def debug(msg: str, *, depth: int = 2):
      if is_verbose():
          print(f"[{timestamp}] {msg}")
  ```

### Configuration Pattern
- **Style:** Central config.py with module-level imports
- **Examples:**
  ```python
  # config.py
  NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
  MODEL_PROFILES = { ... }
  
  # In other files
  from config import NVIDIA_API_KEY, MODEL_NAME, TEMPERATURE
  ```

### Input Validation Pattern
- **Style:** Early returns and explicit checks
- **Examples:**
  ```python
  # Early return guard clause
  if not rows:
      return []
  
  # Assert for invariants
  assert len(rows) == TOTAL_ROWS, f"Built {len(rows)} rows, expected {TOTAL_ROWS}"
  
  # Raise on invalid state
  if progress.get("completed_batches", 0) >= progress.get("total_batches", 0):
      return None
  ```

### Output Formatting Pattern
- **Style:** Rich library for CLI, JSON for data
- **Examples:**
  ```python
  # Rich table output
  table = Table(show_header=True)
  table.add_column("Key", style="cyan")
  table.add_column("Value", style="green")
  
  # JSON output
  return f'''[{{"id":1,"text":"value"}}]'''
  ```

### Resource Management
- **Style:** Context managers where appropriate
- **Examples:**
  ```python
  # Thread-safe with lock
  with self._lock:
      self._used.add(value)
  
  # Timing context manager
  with DebugTimer("operation"):
      do_work()
  ```

---

## `def` Style Patterns

### Type Hints
- **Usage:** Consistently used
- **Examples:**
  ```python
  def get_retry_session() -> requests.Session: ...
  def build_skeleton(seed: int = 42) -> pd.DataFrame: ...
  def call(self, prompt: str, system: str = None, temperature: Optional[float] = None) -> Optional[str]: ...
  ```

### Docstring Format
- **Style:** Google-style docstrings
- **Examples:**
  ```python
  def generate(self, rows: List[Dict], batch_label: str = "") -> List[Dict]:
      """
      Generate values for all output columns.

      Args:
          rows: Input rows (skeleton data)
          batch_label: Label for logging

      Returns:
          Rows with output columns filled
      """
  ```

### Default Parameter Patterns
- **Style:** Immutable defaults (None, not mutable)
- **Examples:**
  ```python
  def __init__(self, task: TaskConfig, verbose: bool = False): ...
  def call(self, prompt: str, system: str = None, temperature: Optional[float] = None): ...
  ```

### `*args`/`**kwargs` Usage
- **Usage:** Rare, only when necessary
- **Examples:**
  ```python
  def debug(msg: str, *, depth: int = 2) -> None: ...  # keyword-only
  ```

### Return Style
- **Pattern:** Early return preferred, single return at end
- **Examples:**
  ```python
  def find_gaps(self, result):
      if not result:
          return []
      gaps = []
      for i, row in enumerate(result):
          if not self._is_row_filled(row):
              gaps.append(i)
      return gaps
  ```

### Guard Clauses
- **Usage:** Common at top of functions
- **Examples:**
  ```python
  def parse_batch(self, raw, primary_key, all_keys):
      if not raw:
          return []
      # ... proceed with parsing
  ```

---

## File Organization Pattern

### Import Order
1. **Standard library** (os, sys, time, datetime, etc.)
2. **Third-party** (pandas, requests, openai, rich, pytest)
3. **Internal project** (config, core, agents, pipeline)
4. **Intra-package** (from . import module, from .tasks import ...)

**Example:**
```python
# Standard library
import os
import time
from datetime import datetime
from typing import List, Dict, Optional

# Third-party
import pandas as pd
from openai import OpenAI

# Internal (absolute)
from config import NVIDIA_API_KEY, MODEL_NAME
from core.client import APIClient
from agents.task_config import TaskConfig

# Internal (relative)
from .base_agent import BaseAgent
```

### `__all__` Usage
- **Usage:** In `__init__.py` files to define public API
- **Examples:**
  ```python
  # core/__init__.py
  __all__ = [
      "APIClient",
      "JSONParser", 
      "build_skeleton",
      "verify_skeleton",
      "validate_dataset",
  ]
  ```

### File Structure
- **Typical structure:**
  1. Module docstring
  2. Imports
  3. Constants (if module-level)
  4. Classes
  5. Functions
  6. `if __name__ == "__main__":` block (if applicable)

### `if __name__ == "__main__":` Blocks
- **Usage:** In `main.py` and utility scripts
- **Examples:**
  ```python
  # main.py
  if __name__ == "__main__":
      main()
  
  # fix_csv.py
  if __name__ == "__main__":
      # Script logic here
  ```

### Function Order Within File
- **Pattern:** Logical grouping, public before private
- **Typical order:**
  1. `__init__` (if class)
  2. Public methods
  3. Private methods (prefixed with `_`)
  4. Static/class methods
  5. Properties

---

## Common Idioms

### 1. Batch Processing with Progress
```python
total = len(rows)
n_batches = -(-total // TEXT_BATCH_SIZE)  # Ceiling division
for b in range(n_batches):
    batch_start = b * TEXT_BATCH_SIZE
    batch_end = min(batch_start + TEXT_BATCH_SIZE, total)
    batch_rows = all_rows[batch_start:batch_end]
    # Process batch
```

### 2. 5-Phase Generation Fallback
```python
phases = [
    (1, "Full batch", lambda: self._phase_full(...)),
    (2, "Retry gaps", lambda: self._phase_retry(...)),
    (3, "Micro-batches", lambda: self._phase_micro(...)),
    (4, "Single generation", lambda: self._phase_single(...)),
    (5, "Fallback", lambda: self._phase_fallback(...)),
]
for phase_num, phase_name, phase_fn in phases:
    phase_fn()
    if self._count_filled(result) == total:
        return result
```

### 3. Thread-Safe Singleton Pattern
```python
class TaskRegistry:
    _tasks: Dict[str, TaskConfig] = {}  # Class variable = shared state
    
    @classmethod
    def register(cls, task: TaskConfig):
        cls._tasks[task.name] = task
```

### 4. Retry with Exponential Backoff
```python
for attempt in range(1, max_retries + 1):
    try:
        result = api_call()
        return result
    except Exception as e:
        if attempt == max_retries:
            raise
        time.sleep(retry_delay * (2 ** attempt))
```

### 5. Dataclass with Validation
```python
@dataclass
class TaskConfig:
    name: str
    output_columns: List[str]
    primary_column: str = ""
    
    def __post_init__(self):
        if not self.primary_column and self.output_columns:
            self.primary_column = self.output_columns[0]
```

### 6. Context Manager for Timing
```python
class DebugTimer:
    def __init__(self, label: str):
        self.label = label
        
    def __enter__(self):
        self.start = time.time()
        return self
        
    def __exit__(self, *args):
        elapsed = time.time() - self.start
        debug(f"{self.label} took {elapsed:.2f}s")
```

### 7. Queue-Based Thread Communication
```python
def _writer_loop(self):
    while not self._stop_event.is_set():
        try:
            data = self._queue.get(timeout=1.0)
            self._do_save(data)
            self._queue.task_done()
        except queue.Empty:
            continue
```

---

## Documentation Style

### Docstring Format
- **Style:** Google-style
- **Sections:** Args, Returns, Raises, Example
- **Example:**
  ```python
  def generate(self, rows: List[Dict], batch_label: str = "") -> List[Dict]:
      """
      Generate values for all output columns.

      Args:
          rows: Input rows (skeleton data)
          batch_label: Label for logging

      Returns:
          Rows with output columns filled

      Raises:
          ValueError: If task configuration is invalid
      """
  ```

### Inline Comments
- **Style:** Descriptive, not redundant
- **Examples:**
  ```python
  # Ceiling division for batch count
  n_batches = -(-total // TEXT_BATCH_SIZE)
  
  # Initialize output columns
  for r in result:
      for col in self.task.output_columns:
          if col not in r:
              r[col] = ""
  ```

### Module Docstrings
- **Style:** Triple-quoted, first line is summary
- **Example:**
  ```python
  """
  Centralized verbose debugging utility.
  Provides consistent debug logging across all project modules.
  """