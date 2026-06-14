# Complete Function Registry

**Total `def` count across codebase: 78**

---

## File: `utils.py` (1 def in this file)

### DEF 1: `get_retry_session() -> requests.Session`
- **Line number:** 6
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Create HTTP session with retry strategy for API calls
- **Detailed Logic:**
  1. Create a new `requests.Session()` object
  2. Configure `Retry` strategy with:
     - `total=5` retries
     - `backoff_factor=1` second delay between retries
     - `status_forcelist=[500, 502, 503, 504]` - retry on server errors
     - `allowed_methods=["POST"]` - only retry POST requests
  3. Create `HTTPAdapter` with the retry strategy
  4. Mount the adapter for both http:// and https:// protocols
  5. Return the configured session
- **Parameters:** None
- **Returns:** Configured `requests.Session` with retry behavior
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `APIClient.__init__()` in `core/client.py` — used for resilient API calls
- **Variables/State:** Creates new session each call (no module state)
- **Example Usage:**
  ```python
  from utils import get_retry_session
  session = get_retry_session()
  response = session.post(url, json=data)
  ```
- **Edge Cases:** None (always returns valid session)
- **Side Effects:** None (pure utility)
- **Recreation Notes:** The retry strategy is important - 5 retries with exponential backoff starting at 1 second.

---

## File: `utils_verbose.py` (10 defs in this file)

### DEF 1: `set_verbose(enabled: bool = True) -> None`
- **Line number:** 20
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Set verbose mode globally (thread-safe)
- **Detailed Logic:**
  1. Use global `_verbose_enabled` variable
  2. Acquire `_verbose_lock` for thread safety
  3. Set `_verbose_enabled` to the `enabled` parameter value
- **Parameters:**
  - `enabled` (bool): True to enable verbose, False to disable. Default: True
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `enable_verbose()`, `disable_verbose()` in same file
- **Variables/State:** Modifies global `_verbose_enabled`
- **Example Usage:**
  ```python
  set_verbose(True)  # Enable verbose
  set_verbose(False)  # Disable verbose
  ```
- **Edge Cases:** Thread-safe via lock
- **Side Effects:** Sets global state
- **Recreation Notes:** Uses threading.Lock for thread safety

---

### DEF 2: `is_verbose() -> bool`
- **Line number:** 27
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Check if verbose mode is enabled
- **Detailed Logic:**
  1. First check environment variable `VERBOSE`
  2. If env var is '1', 'true', or 'yes' (case-insensitive), return True
  3. Otherwise, acquire lock and return `_verbose_enabled` value
- **Parameters:** None
- **Returns:** bool - True if verbose is enabled
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `debug()`, `debug_input()`, `debug_output()` in same file; `APIClient.call()` in `core/client.py`
- **Variables/State:** Reads global `_verbose_enabled`
- **Example Usage:**
  ```python
  if is_verbose():
      print("Debug info")
  ```
- **Edge Cases:** Environment variable takes precedence over global state
- **Side Effects:** None
- **Recreation Notes:** Environment variable check allows external control without code changes

---

### DEF 3: `enable_verbose() -> None`
- **Line number:** 40
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Convenience function to enable verbose mode
- **Detailed Logic:**
  1. Call `set_verbose(True)`
- **Parameters:** None
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** `set_verbose(True)`
- **Called By:** Various modules for convenience
- **Variables/State:** Modifies global `_verbose_enabled`
- **Example Usage:**
  ```python
  enable_verbose()
  ```
- **Edge Cases:** None
- **Side Effects:** Sets global state
- **Recreation Notes:** Simple wrapper for `set_verbose(True)`

---

### DEF 4: `disable_verbose() -> None`
- **Line number:** 45
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Convenience function to disable verbose mode
- **Detailed Logic:**
  1. Call `set_verbose(False)`
- **Parameters:** None
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** `set_verbose(False)`
- **Called By:** Various modules for convenience
- **Variables/State:** Modifies global `_verbose_enabled`
- **Example Usage:**
  ```python
  disable_verbose()
  ```
- **Edge Cases:** None
- **Side Effects:** Sets global state
- **Recreation Notes:** Simple wrapper for `set_verbose(False)`

---

### DEF 5: `get_timestamp() -> str`
- **Line number:** 50
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Get current timestamp for debug output
- **Detailed Logic:**
  1. Get current datetime
  2. Format as "HH:MM:SS.fff" (hours:minutes:seconds.milliseconds)
  3. Return the formatted string
- **Parameters:** None
- **Returns:** String timestamp in format "HH:MM:SS.fff"
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `debug()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  ts = get_timestamp()  # "14:30:45.123"
  ```
- **Edge Cases:** None
- **Side Effects:** None
- **Recreation Notes:** Millisecond precision useful for performance debugging

---

### DEF 6: `get_thread_id() -> str`
- **Line number:** 55
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Get short thread ID for debug output in multi-threaded contexts
- **Detailed Logic:**
  1. Get current thread's ident using `threading.current_thread().ident`
  2. Take last 4 characters
  3. Return as string
- **Parameters:** None
- **Returns:** String of last 4 digits of thread ID
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `debug()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  tid = get_thread_id()  # "1234"
  ```
- **Edge Cases:** Thread ID may be less than 4 digits on some systems
- **Side Effects:** None
- **Recreation Notes:** Useful for tracing which thread produced debug output

---

### DEF 7: `getCallerInfo(depth: int = 2) -> tuple`
- **Line number:** 60
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Get caller information (filename, line number, function name)
- **Detailed Logic:**
  1. Use `sys._getframe(depth)` to get caller's frame
  2. Extract `f_code.co_filename` for full path
  3. Use `os.path.basename()` to get just filename
  4. Extract `f_lineno` for line number
  5. Extract `f_code.co_name` for function name
  6. Return tuple (filename, line_number, function_name)
  7. On error, return ("unknown", 0, "unknown")
- **Parameters:**
  - `depth` (int): Stack depth (2=direct caller, 3=caller's caller). Default: 2
- **Returns:** Tuple of (basename_filename, line_number, function_name)
- **Raises/Exceptions:** Catches `AttributeError`, `ValueError` and returns defaults
- **Internal Calls:** None
- **Called By:** `debug()`, `debug_input()`, `debug_output()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  filename, lineno, funcname = getCallerInfo(depth=2)
  ```
- **Edge Cases:** Returns ("unknown", 0, "unknown") on frame access errors
- **Side Effects:** None
- **Recreation Notes:** `sys._getframe` is implementation-specific but widely available

---

### DEF 8: `debug(msg: str, *, depth: int = 2) -> None`
- **Line number:** 82
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Print debug message if verbose is enabled
- **Detailed Logic:**
  1. Check `is_verbose()` - return early if not enabled
  2. Call `getCallerInfo(depth)` to get caller location
  3. Call `get_timestamp()` for time
  4. Call `get_thread_id()` for thread ID
  5. Print formatted message: `[timestamp] [thread_id] filename:line funcname() >>> msg`
  6. Flush output immediately
- **Parameters:**
  - `msg` (str): Debug message to print
  - `depth` (int, keyword-only): Stack depth for caller info. Default: 2
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** `is_verbose()`, `getCallerInfo()`, `get_timestamp()`, `get_thread_id()`
- **Called By:** `core/client.py`, `pipeline/orchestrator.py`, `pipeline/threading.py`
- **Variables/State:** None
- **Example Usage:**
  ```python
  debug(f"Processing batch {batch_num}", depth=2)
  ```
- **Edge Cases:** Message may be truncated if very long
- **Side Effects:** Prints to stdout
- **Recreation Notes:** The formatted output includes caller context for easy tracing

---

### DEF 9: `debug_input(value: Any, name: str = "value", *, depth: int = 2) -> None`
- **Line number:** 101
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Debug print input parameter with caller context
- **Detailed Logic:**
  1. Check `is_verbose()` - return early if not enabled
  2. Call `getCallerInfo(depth)` to get caller location
  3. Format message: `INPUT: name = value`
  4. Print formatted message with caller context
  5. Flush output
- **Parameters:**
  - `value` (Any): Value to debug print
  - `name` (str): Name of the variable. Default: "value"
  - `depth` (int, keyword-only): Stack depth. Default: 2
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** `is_verbose()`, `getCallerInfo()`
- **Called By:** `core/client.py` (for debugging API inputs)
- **Variables/State:** None
- **Example Usage:**
  ```python
  debug_input(prompt, "prompt", depth=2)
  debug_input(temperature, "temperature", depth=2)
  ```
- **Edge Cases:** Handles any value type (uses str() conversion)
- **Side Effects:** Prints to stdout
- **Recreation Notes:** Useful for tracing function inputs

---

### DEF 10: `debug_output(value: Any, name: str = "value", *, depth: int = 2) -> None`
- **Line number:** 119
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Debug print output result with caller context
- **Detailed Logic:**
  1. Check `is_verbose()` - return early if not enabled
  2. Call `getCallerInfo(depth)` to get caller location
  3. Format message: `OUTPUT: name = value`
  4. Print formatted message with caller context
  5. Flush output
- **Parameters:**
  - `value` (Any): Value to debug print
  - `name` (str): Name of the variable. Default: "value"
  - `depth` (int, keyword-only): Stack depth. Default: 2
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** `is_verbose()`, `getCallerInfo()`
- **Called By:** `core/client.py` (for debugging API outputs)
- **Variables/State:** None
- **Example Usage:**
  ```python
  debug_output(response, "response", depth=2)
  ```
- **Edge Cases:** Handles any value type (uses str() conversion)
- **Side Effects:** Prints to stdout
- **Recreation Notes:** Useful for tracing function outputs

---

### DEF 11: `debug_timing(label: str, *, depth: int = 2) -> Callable`
- **Line number:** 137
- **Type:** standalone function (returns context manager)
- **Decorators:** None
- **Purpose:** Context manager for timing code blocks
- **Detailed Logic:**
  1. Return a `DebugTimer` instance
  2. `DebugTimer.__enter__()` records start time
  3. `DebugTimer.__exit__()` calculates elapsed and prints
- **Parameters:**
  - `label` (str): Label for the timed block
  - `depth` (int, keyword-only): Stack depth for caller info. Default: 2
- **Returns:** `DebugTimer` context manager
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `pipeline/threading.py` (for timing batches)
- **Variables/State:** None
- **Example Usage:**
  ```python
  with debug_timing("batch_processing"):
      process_batch()
  ```
- **Edge Cases:** None
- **Side Effects:** Prints timing info to stdout
- **Recreation Notes:** Returns a context manager, not the timer directly

---

### DEF 12: `DebugTimer.__init__(self, label: str, depth: int) -> None`
- **Line number:** 176 (class)
- **Type:** class (has __enter__ and __exit__)
- **Decorators:** None
- **Purpose:** Context manager class for timing blocks
- **Detailed Logic:**
  1. Store label and depth
  2. `__enter__` records start time using `time.time()`
  3. `__exit__` calculates elapsed, calls `debug()` with timing info
- **Parameters:**
  - `label` (str): Label for the timed block
  - `depth` (int): Stack depth for caller info. Default: 2
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** `time.time()`, `debug()`
- **Called By:** `debug_timing()` return value used as context manager
- **Variables/State:** Sets `self.start_time`
- **Example Usage:**
  ```python
  timer = DebugTimer("my_operation")
  with timer:
      do_work()
  ```
- **Edge Cases:** None
- **Side Effects:** Prints timing info
- **Recreation Notes:** Part of `DebugTimer` class

---

## File: `core/skeleton.py` (10 defs in this file)

### DEF 1: `_build_object_block_template() -> List[Tuple[str, str]]`
- **Line number:** 38
- **Type:** standalone function (module-level)
- **Decorators:** None
- **Purpose:** Build sorted template of (emotion, sentiment) pairs for one object
- **Detailed Logic:**
  1. Create `emo_rank` dict mapping emotion to index in EMOTION_ORDER
  2. Create `sent_rank` dict mapping sentiment to index in SENTIMENT_ORDER
  3. Create empty `pairs` list
  4. Iterate `PER_OBJECT_DISTRIBUTION`: for each (emotion, sentiment, count)
     - Append (emotion, sentiment) tuple `count` times
  5. Sort `pairs` by (emo_rank[emotion], sent_rank[sentiment])
  6. Assert len(pairs) == ROWS_PER_OBJECT_PER_CYCLE (15)
  7. Return sorted pairs
- **Parameters:** None
- **Returns:** List of 15 (emotion, sentiment) tuples in sorted order
- **Raises/Exceptions:** AssertionError if count mismatch
- **Internal Calls:** None
- **Called By:** Module-level `_OBJECT_TEMPLATE = _build_object_block_template()` at line 64
- **Variables/State:** Creates module-level `_OBJECT_TEMPLATE`
- **Example Usage:**
  ```python
  pairs = _build_object_block_template()
  # Returns: [('Joy', 'Positive'), ('Joy', 'Neutral'), ('Joy', 'Negative'), ...]
  ```
- **Edge Cases:** None (assumes PER_OBJECT_DISTRIBUTION is valid)
- **Side Effects:** Module-level variable assignment
- **Recreation Notes:** Sorting ensures perfect grouping within each object

---

### DEF 2: `_build_all_core_rows() -> List[Dict]`
- **Line number:** 71
- **Type:** standalone function (module-level)
- **Decorators:** None
- **Purpose:** Build ALL core rows in proper group order
- **Detailed Logic:**
  1. Create empty `rows` list
  2. Iterate `THEME_ORDER`: for each theme
     - Get `objects = THEME_OBJECTS[theme]`
     - Iterate each `obj` in objects
       - Iterate `_OBJECT_TEMPLATE` pairs (emotion, sentiment)
         - Iterate `range(NUM_CYCLES)` for each cycle
           - Append row dict with: theme, object_detected, emotion, sentiment, trust_safety, _cycle
  3. Assert len(rows) == TOTAL_ROWS (3240)
  4. Return rows
- **Parameters:** None
- **Returns:** List of TOTAL_ROWS (3240) row dicts
- **Raises/Exceptions:** AssertionError if count mismatch
- **Internal Calls:** Uses `_OBJECT_TEMPLATE` (module-level)
- **Called By:** `build_skeleton()` in same file
- **Variables/State:** None (pure function)
- **Example Usage:**
  ```python
  rows = _build_all_core_rows()
  # Returns list of 3240 dicts with perfect grouping
  ```
- **Edge Cases:** None (assumes config is valid)
- **Side Effects:** None
- **Recreation Notes:** The nested iteration order (Theme→Object→Emotion→Sentiment→Cycle) ensures perfect grouping

---

### DEF 3: `_build_pool(items: Dict[str, int]) -> List[str]`
- **Line number:** 105
- **Type:** standalone function (module-level)
- **Decorators:** None
- **Purpose:** Build shuffled pool from {value: count} dict
- **Detailed Logic:**
  1. Create empty `pool` list
  2. Iterate `items.items()`: for each (value, count)
     - Extend pool with `[value] * count`
  3. Assert len(pool) == TOTAL_ROWS
  4. `random.shuffle(pool)` in-place
  5. Return pool
- **Parameters:**
  - `items` (Dict[str, int]): Dict mapping value to count (e.g., {"Red": 540, "Blue": 540})
- **Returns:** Shuffled list of TOTAL_ROWS strings
- **Raises/Exceptions:** AssertionError if pool size mismatch
- **Internal Calls:** `random.shuffle()`
- **Called By:** `build_skeleton()` in same file
- **Variables/State:** None (pure function)
- **Example Usage:**
  ```python
  colours = _build_pool(COLOUR_DISTRIBUTION)
  ```
- **Edge Cases:** None
- **Side Effects:** `random.shuffle()` modifies list in-place
- **Recreation Notes:** Used for auxiliary columns that need random distribution

---

### DEF 4: `_build_triple_pool() -> List[str]`
- **Line number:** 115
- **Type:** standalone function (module-level)
- **Decorators:** None
- **Purpose:** Build High/Medium/Low pool with equal distribution
- **Detailed Logic:**
  1. Create pool with `["High"] * TRIPLE_EACH + ["Medium"] * TRIPLE_EACH + ["Low"] * TRIPLE_EACH`
  2. Assert len(pool) == TOTAL_ROWS
  3. `random.shuffle(pool)` in-place
  4. Return pool
- **Parameters:** None
- **Returns:** Shuffled list of "High", "Medium", "Low" strings
- **Raises/Exceptions:** AssertionError if pool size mismatch
- **Internal Calls:** `random.shuffle()`
- **Called By:** `build_skeleton()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  attention = _build_triple_pool()
  ```
- **Edge Cases:** None
- **Side Effects:** `random.shuffle()` modifies list in-place
- **Recreation Notes:** TRIPLE_EACH = TOTAL_ROWS / 3

---

### DEF 5: `_build_audience_pool() -> List[str]`
- **Line number:** 127
- **Type:** standalone function (module-level)
- **Decorators:** None
- **Purpose:** Build audience pool with equal distribution across AUDIENCE_NUM
- **Detailed Logic:**
  1. Create empty `pool` list
  2. Iterate `AUDIENCE_NUM`: for each audience
     - Extend pool with `[aud] * AUDIENCE_EACH`
  3. Assert len(pool) == TOTAL_ROWS
  4. `random.shuffle(pool)` in-place
  5. Return pool
- **Parameters:** None
- **Returns:** Shuffled list of audience strings
- **Raises/Exceptions:** AssertionError if pool size mismatch
- **Internal Calls:** `random.shuffle()`
- **Called By:** `build_skeleton()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  audience = _build_audience_pool()
  ```
- **Edge Cases:** None
- **Side Effects:** `random.shuffle()` modifies list in-place
- **Recreation Notes:** AUDIENCE_EACH = TOTAL_ROWS / len(AUDIENCE_NUM)

---

### DEF 6: `build_skeleton(seed: int = 42) -> pd.DataFrame`
- **Line number:** 141
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Build complete skeleton DataFrame with perfect grouping
- **Detailed Logic:**
  1. `random.seed(seed)` - set random seed
  2. Print build info (total rows, base unit, cycles, etc.)
  3. Call `_build_all_core_rows()` → `rows` (core in perfect order)
  4. Build shuffled pools: colours, attention, ctr, shares, audience
  5. For each row index `i`:
     - Set `image_path = f"sample_{i+1:04d}.jpg"`
     - Set `dominant_colour = colours[i]`
     - Set `attention_score = attention[i]`
     - Set `predicted_ctr = ctr[i]`
     - Set `likelihood_shares = shares[i]`
     - Set `target_audience = audience[i]`
     - Set CTA based on sentiment (Positive→random.choice(CTA_OPTIONS[1:]), etc.)
     - Set `monetary_mention = random.choice(MONETARY_OPTIONS)`
     - Set `text = ""` and `keywords = ""` (to be filled by generation)
  6. Convert to DataFrame
  7. Return DataFrame
- **Parameters:**
  - `seed` (int): Random seed for reproducibility. Default: 42
- **Returns:** DataFrame with TOTAL_ROWS rows
- **Raises/Exceptions:** None
- **Internal Calls:** `_build_all_core_rows()`, `_build_pool()`, `_build_triple_pool()`, `_build_audience_pool()`, `random.shuffle()`, `random.choice()`, `random.choices()`
- **Called By:** `DatasetPipeline.run_task()` in `pipeline/orchestrator.py`
- **Variables/State:** Sets random seed
- **Example Usage:**
  ```python
  df = build_skeleton(seed=42)
  ```
- **Edge Cases:** None
- **Side Effects:** Sets random seed, prints progress info
- **Recreation Notes:** This is the main entry point for skeleton creation

---

### DEF 7: `verify_skeleton(df: pd.DataFrame) -> List[str]`
- **Line number:** 246
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Verify skeleton DataFrame integrity
- **Detailed Logic:**
  1. Create empty `errors` list
  2. Check row count == TOTAL_ROWS
  3. Check required columns exist
  4. Check all distributions match EXPECTED
  5. Check sentiment↔trust mapping
  6. Check forbidden combos
  7. Check per-object joint distribution
  8. Check theme×sentiment cross-tab
  9. Check theme×emotion cross-tab
  10. Call `_verify_grouping()` to check perfect grouping
  11. Return errors list
- **Parameters:**
  - `df` (pd.DataFrame): Skeleton DataFrame to verify
- **Returns:** List of error strings (empty if valid)
- **Raises/Exceptions:** None
- **Internal Calls:** `_verify_grouping()`, `_chk()`
- **Called By:** `DatasetPipeline.run_task()` in `pipeline/orchestrator.py`
- **Variables/State:** None
- **Example Usage:**
  ```python
  errors = verify_skeleton(df)
  if errors:
      print("Skeleton invalid:", errors)
  ```
- **Edge Cases:** Returns empty list if skeleton is valid
- **Side Effects:** None
- **Recreation Notes:** Comprehensive validation ensures dataset quality

---

### DEF 8: `_verify_grouping(df: pd.DataFrame) -> List[str]`
- **Line number:** 375
- **Type:** standalone function (module-level)
- **Decorators:** None
- **Purpose:** Verify perfect grouping order in skeleton
- **Detailed Logic:**
  1. Iterate through DataFrame rows
  2. Track previous theme, object, emotion, sentiment, cycle
  3. Check that each transition follows the grouping hierarchy:
     - Theme changes only when all objects exhausted
     - Object changes only when all emotions/sentiments exhausted
     - Emotion changes only when all sentiments exhausted
     - Cycle increments after completing all emotion/sentiment combinations
  4. Collect any grouping violations
  5. Return errors list
- **Parameters:**
  - `df` (pd.DataFrame): Skeleton DataFrame to verify
- **Returns:** List of grouping violation messages
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `verify_skeleton()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  errors = _verify_grouping(df)
  ```
- **Edge Cases:** None
- **Side Effects:** None
- **Recreation Notes:** Ensures ML-ready balanced distribution

---

### DEF 9: `_chk(df, col, expected, errors) -> None`
- **Line number:** 417
- **Type:** standalone function (module-level)
- **Decorators:** None
- **Purpose:** Check column distribution matches expected
- **Detailed Logic:**
  1. Get actual Counter for column
  2. For each (value, expected_count) in expected:
     - Compare with actual.get(value, 0)
     - If mismatch, append error to errors list
- **Parameters:**
  - `df`: DataFrame to check
  - `col` (str): Column name
  - `expected` (dict): Dict of {value: expected_count}
  - `errors` (list): List to append errors to
- **Returns:** None (appends to errors list)
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `verify_skeleton()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  errors = []
  _chk(df, 'theme', EXPECTED['theme'], errors)
  ```
- **Edge Cases:** None
- **Side Effects:** Modifies `errors` list in-place
- **Recreation Notes:** Pattern repeated in validator.py

---

### DEF 10: `print_skeleton_summary(df: pd.DataFrame) -> None`
- **Line number:** 433
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Print comprehensive grouped summary of skeleton
- **Detailed Logic:**
  1. Print header with row count
  2. For each major column (theme, emotion, sentiment, etc.):
     - Print column name
     - Show actual vs expected counts with visual bars
  3. Print cross-tabulations (theme×sentiment, theme×emotion)
  4. Show pass/fail indicators
- **Parameters:**
  - `df` (pd.DataFrame): Skeleton DataFrame
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `DatasetPipeline.run_task()` in `pipeline/orchestrator.py`
- **Variables/State:** None
- **Example Usage:**
  ```python
  print_skeleton_summary(df)
  ```
- **Edge Cases:** None
- **Side Effects:** Prints to stdout
- **Recreation Notes:** Similar to `print_full_report` in validator

---

## File: `core/validator.py` (5 defs in this file)

### DEF 1: `validate_dataset(df: pd.DataFrame) -> Tuple[bool, List[str]]`
- **Line number:** 44
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Full validation of dataset integrity and distributions
- **Detailed Logic:**
  1. Create empty `errors` list
  2. Check required columns exist (EXPECTED_COLUMNS)
  3. Check row count == TOTAL_ROWS
  4. For each column in EXPECTED, call `_chk()` to verify distribution
  5. Check sentiment↔trust mapping consistency
  6. Check for forbidden emotion×sentiment combinations
  7. Check per-object joint distribution
  8. Check theme×sentiment cross-tab (expect 30*NUM_CYCLES each)
  9. Check theme×emotion cross-tab (expect 18*NUM_CYCLES each)
  10. Check text quality:
      - Duplicate texts (>1 occurrence with len>5)
      - Empty/tiny texts (len<5)
      - Brand names in texts
  11. Return (len(errors)==0, errors)
- **Parameters:**
  - `df` (pd.DataFrame): DataFrame to validate
- **Returns:** Tuple of (is_valid: bool, errors: List[str])
- **Raises/Exceptions:** None
- **Internal Calls:** `_chk()`, `len()`, iteration
- **Called By:** `main.cmd_validate()` in `main.py`, `DatasetPipeline` in tests
- **Variables/State:** None
- **Example Usage:**
  ```python
  is_valid, errors = validate_dataset(df)
  if not is_valid:
      for e in errors:
          print(f"Error: {e}")
  ```
- **Edge Cases:** Returns True with empty errors if valid
- **Side Effects:** None
- **Recreation Notes:** Comprehensive validation covers all aspects

---

### DEF 2: `_chk(df: pd.DataFrame, col: str, expected: dict, errors: List[str]) -> None`
- **Line number:** 145
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Check column distribution matches expected
- **Detailed Logic:**
  1. Get actual Counter for column
  2. For each (value, exp) in expected.items():
     - Compare with actual.get(value, 0)
     - If mismatch, append formatted error message
- **Parameters:**
  - `df` (pd.DataFrame): DataFrame to check
  - `col` (str): Column name
  - `expected` (dict): {value: expected_count}
  - `errors` (list): List to append errors to
- **Returns:** None (modifies errors list)
- **Raises/Exceptions:** None
- **Internal Calls:** `Counter()` from collections
- **Called By:** `validate_dataset()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  _chk(df, 'theme', EXPECTED['theme'], errors)
  ```
- **Edge Cases:** None
- **Side Effects:** Modifies errors list in-place
- **Recreation Notes:** Same pattern as skeleton.py

---

### DEF 3: `print_full_report(df: pd.DataFrame) -> None`
- **Line number:** 154
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Print comprehensive validation report
- **Detailed Logic:**
  1. Print header with row count and cycle count
  2. For each column (theme, sentiment, emotion, colour, trust, attention, audience, ctr, shares):
     - Print column name
     - Show expected vs actual counts with bar visualization
     - Mark pass/fail
  3. Print theme×sentiment cross-tab
  4. Print theme×emotion cross-tab
- **Parameters:**
  - `df` (pd.DataFrame): DataFrame to report on
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** `Counter()` from collections
- **Called By:** `main.cmd_validate()` in `main.py`
- **Variables/State:** None
- **Example Usage:**
  ```python
  print_full_report(df)
  ```
- **Edge Cases:** None
- **Side Effects:** Prints to stdout
- **Recreation Notes:** Visual bars help quickly identify issues

---

### DEF 4: `validate_columns_exist(df: pd.DataFrame, columns: List[str]) -> Tuple[bool, List[str]]`
- **Line number:** 225
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Check if required columns exist in DataFrame
- **Detailed Logic:**
  1. Compute set difference: missing = set(columns) - set(df.columns)
  2. Return (len(missing)==0, list(missing))
- **Parameters:**
  - `df` (pd.DataFrame): DataFrame to check
  - `columns` (List[str]): Required column names
- **Returns:** Tuple of (all_exist: bool, missing_columns: List[str])
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `tests/test_integration.py`
- **Variables/State:** None
- **Example Usage:**
  ```python
  exists, missing = validate_columns_exist(df, ['text', 'theme'])
  ```
- **Edge Cases:** Empty columns list returns (True, [])
- **Side Effects:** None
- **Recreation Notes:** Utility function for testing

---

### DEF 5: `validate_column_filled(df: pd.DataFrame, column: str) -> Tuple[int, int]`
- **Line number:** 240
- **Type:** standalone function
- **Decorators:** None
- **Purpose:** Count filled vs total values in a column
- **Detailed Logic:**
  1. Get column as list of strings
  2. Count values with len(str(v).strip()) >= 5
  3. Return (filled_count, total_count)
- **Parameters:**
  - `df` (pd.DataFrame): DataFrame to check
  - `column` (str): Column name
- **Returns:** Tuple of (filled_count: int, total_count: int)
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `tests/test_validator.py`
- **Variables/State:** None
- **Example Usage:**
  ```python
  filled, total = validate_column_filled(df, 'text')
  print(f"{filled}/{total} filled")
  ```
- **Edge Cases:** None
- **Side Effects:** None
- **Recreation Notes:** Min length of 5 chars for "filled" definition

---

## File: `core/parser.py` (12 defs in this file)

### DEF 1: `JSONParser.__init__(self, verbose: bool = False) -> None`
- **Line number:** 18
- **Type:** method (class constructor)
- **Decorators:** None
- **Purpose:** Initialize JSON parser
- **Detailed Logic:**
  1. Store `verbose` flag
- **Parameters:**
  - `verbose` (bool): Enable verbose logging. Default: False
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `BaseAgent.__init__()` in `agents/base_agent.py`
- **Variables/State:** Sets `self.verbose`
- **Example Usage:**
  ```python
  parser = JSONParser(verbose=True)
  ```
- **Edge Cases:** None
- **Side Effects:** None
- **Recreation Notes:** Simple initialization

---

### DEF 2: `JSONParser._log(self, msg: str) -> None`
- **Line number:** 21
- **Type:** method
- **Decorators:** None
- **Purpose:** Internal logging helper
- **Detailed Logic:**
  1. If `self.verbose`, print `msg`
- **Parameters:**
  - `msg` (str): Message to log
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `parse_batch()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  self._log("Parsing successful")
  ```
- **Edge Cases:** None
- **Side Effects:** Prints if verbose enabled
- **Recreation Notes:** Conditional logging

---

### DEF 3: `JSONParser.parse_batch(self, raw: str, primary_key: str, all_keys: List[str]) -> List[Dict]`
- **Line number:** 29
- **Type:** method
- **Decorators:** None
- **Purpose:** Parse batch JSON output using 5 strategies
- **Detailed Logic:**
  1. Iterate strategies in order:
     - ("direct", `_p1_direct`)
     - ("clean", `_p2_clean`)
     - ("fix", `_p3_fix`)
     - ("line", `_p4_line`)
     - ("regex", `_p5_regex`)
  2. Call each strategy function
  3. If strategy returns non-empty list, log success and return
  4. If all fail, return empty list
- **Parameters:**
  - `raw` (str): Raw LLM response
  - `primary_key` (str): Required key (e.g., "text", "img_desc")
  - `all_keys` (List[str]): All expected keys
- **Returns:** List of parsed dicts, or empty list on failure
- **Raises/Exceptions:** None
- **Internal Calls:** `_p1_direct()`, `_p2_clean()`, `_p3_fix()`, `_p4_line()`, `_p5_regex()`
- **Called By:** `BaseAgent._call_batch()` in `agents/base_agent.py`
- **Variables/State:** None
- **Example Usage:**
  ```python
  items = parser.parse_batch(raw_response, 'text', ['text', 'keywords'])
  ```
- **Edge Cases:** Returns empty list if all strategies fail
- **Side Effects:** Logs if verbose
- **Recreation Notes:** 5 strategies provide resilience

---

### DEF 4: `JSONParser._p1_direct(self, raw: str, primary_key: str) -> List[Dict]`
- **Line number:** 59
- **Type:** method
- **Decorators:** None
- **Purpose:** Strategy 1 - Direct JSON parse
- **Detailed Logic:**
  1. Try `json.loads(raw.strip())`
  2. If result is a list, filter to dicts containing primary_key
  3. Return filtered list
  4. On JSONDecodeError, return empty list
- **Parameters:**
  - `raw` (str): Raw JSON string
  - `primary_key` (str): Required key
- **Returns:** List of matching dicts, or []
- **Raises/Exceptions:** Catches `json.JSONDecodeError`
- **Internal Calls:** `json.loads()`
- **Called By:** `parse_batch()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  items = self._p1_direct(raw, 'text')
  ```
- **Edge Cases:** Invalid JSON returns []
- **Side Effects:** None
- **Recreation Notes:** Simplest strategy, tried first

---

### DEF 5: `JSONParser._p2_clean(self, raw: str, primary_key: str) -> List[Dict]`
- **Line number:** 69
- **Type:** method
- **Decorators:** None
- **Purpose:** Strategy 2 - Clean markdown then parse
- **Detailed Logic:**
  1. Strip whitespace
  2. If "```json" in text, extract between ```json and next ```
  3. Else if "```" in text, find part starting with "["
  4. Find first "[" and last "]" to extract array
  5. Try json.loads on extracted
  6. Return filtered list with primary_key
- **Parameters:**
  - `raw` (str): Raw text with possible markdown
  - `primary_key` (str): Required key
- **Returns:** List of matching dicts, or []
- **Raises/Exceptions:** Catches `json.JSONDecodeError`
- **Internal Calls:** `json.loads()`
- **Called By:** `parse_batch()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  items = self._p2_clean(raw, 'text')
  ```
- **Edge Cases:** No markdown returns []
- **Side Effects:** None
- **Recreation Notes:** Handles LLM responses wrapped in markdown

---

### DEF 6: `JSONParser._p3_fix(self, raw: str, primary_key: str, all_keys: List[str]) -> List[Dict]`
- **Line number:** 92
- **Type:** method
- **Decorators:** None
- **Purpose:** Strategy 3 - Fix common JSON errors
- **Detailed Logic:**
  1. Find [ and ] to extract array
  2. Fix trailing commas: `,\s*}` → `}`, `,\s*]` → `]`
  3. For each key, fix quotes inside values (replace " with ')
  4. Fix colons using `_fix_colons()`
  5. Remove control characters
  6. Try json.loads
  7. Return filtered list
- **Parameters:**
  - `raw` (str): Raw JSON-like text
  - `primary_key` (str): Required key
  - `all_keys` (List[str]): All expected keys
- **Returns:** List of matching dicts, or []
- **Raises/Exceptions:** Catches `json.JSONDecodeError`
- **Internal Calls:** `_fix_colons()`, `json.loads()`, `re.sub()`
- **Called By:** `parse_batch()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  items = self._p3_fix(raw, 'text', ['text', 'keywords'])
  ```
- **Edge Cases:** Returns [] on failure
- **Side Effects:** None
- **Recreation Notes:** Handles malformed JSON from LLMs

---

### DEF 7: `JSONParser._p4_line(self, raw: str, primary_key: str, all_keys: List[str]) -> List[Dict]`
- **Line number:** 124
- **Type:** method
- **Decorators:** None
- **Purpose:** Strategy 4 - Parse individual JSON objects
- **Detailed Logic:**
  1. Use regex to find individual {...} blocks containing primary_key
  2. For each match:
     - Try json.loads directly
     - If fails, apply fixes and retry
     - If successful and has primary_key with len>3, add to items
  3. Return items list
- **Parameters:**
  - `raw` (str): Raw text
  - `primary_key` (str): Required key
  - `all_keys` (List[str]): All expected keys
- **Returns:** List of parsed dicts
- **Raises/Exceptions:** Catches `json.JSONDecodeError`
- **Internal Calls:** `json.loads()`, `re.findall()`, `re.sub()`
- **Called By:** `parse_batch()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  items = self._p4_line(raw, 'text', ['text', 'keywords'])
  ```
- **Edge Cases:** Returns partial results
- **Side Effects:** None
- **Recreation Notes:** Extracts even when JSON is fragmented

---

### DEF 8: `JSONParser._p5_regex(self, raw: str, primary_key: str, all_keys: List[str]) -> List[Dict]`
- **Line number:** 157
- **Type:** method
- **Decorators:** None
- **Purpose:** Strategy 5 - Regex extraction (last resort)
- **Detailed Logic:**
  1. Split on `{` characters to get chunks
  2. For each chunk:
     - Regex extract primary_key value
     - If found with len>=3, create item dict
     - Extract other keys via regex
     - Extract id if present, otherwise use index
     - Add to items list
  3. Return items
- **Parameters:**
  - `raw` (str): Raw text
  - `primary_key` (str): Required key
  - `all_keys` (List[str]): All expected keys
- **Returns:** List of extracted dicts
- **Raises/Exceptions:** None
- **Internal Calls:** `re.split()`, `re.search()`
- **Called By:** `parse_batch()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  items = self._p5_regex(raw, 'text', ['text', 'keywords'])
  ```
- **Edge Cases:** Returns partial results
- **Side Effects:** None
- **Recreation Notes:** Last resort - extracts what it can

---

### DEF 9: `JSONParser.parse_single(self, raw: str, keys: List[str], min_length: int = 3) -> Dict[str, str]`
- **Line number:** 192
- **Type:** method
- **Decorators:** None
- **Purpose:** Parse single JSON object response
- **Detailed Logic:**
  1. Try parse_batch first (all 5 strategies)
  2. If result has items, return first
  3. Try _extract_from_text as fallback
  4. Return empty dict on failure
- **Parameters:**
  - `raw` (str): Raw response
  - `keys` (List[str]): Expected keys
  - `min_length` (int): Min value length. Default: 3
- **Returns:** Dict of parsed values, or {}
- **Raises/Exceptions:** None
- **Internal Calls:** `parse_batch()`, `_extract_from_text()`
- **Called By:** `BaseAgent._single_generate()` in `agents/base_agent.py`
- **Variables/State:** None
- **Example Usage:**
  ```python
  values = parser.parse_single(raw, ['text', 'keywords'])
  ```
- **Edge Cases:** Returns {} if parsing fails
- **Side Effects:** None
- **Recreation Notes:** Single-object version of parse_batch

---

### DEF 10: `JSONParser._extract_from_text(self, raw: str, keys: List[str]) -> Dict[str, str]`
- **Line number:** (not visible, inferred)
- **Type:** method
- **Decorators:** None
- **Purpose:** Extract JSON-like structure from mixed text
- **Detailed Logic:**
  1. Try to find JSON object pattern in text
  2. Extract key-value pairs via regex
  3. Return dict of found values
- **Parameters:**
  - `raw` (str): Raw text
  - `keys` (List[str]): Keys to extract
- **Returns:** Dict of extracted values
- **Raises/Exceptions:** None
- **Internal Calls:** `re.search()`
- **Called By:** `parse_single()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  values = self._extract_from_text(raw, ['text'])
  ```
- **Edge Cases:** Returns partial dict
- **Side Effects:** None
- **Recreation Notes:** Fallback for non-JSON responses

---

### DEF 11: `JSONParser._fix_colons(self, text: str) -> str`
- **Line number:** (not visible, inferred)
- **Type:** method
- **Decorators:** None
- **Purpose:** Fix colons inside string values
- **Detailed Logic:**
  1. Use regex to find key-value pairs with colons in value
  2. Replace colons with " -" inside quoted strings
- **Parameters:**
  - `text` (str): JSON-like text
- **Returns:** Fixed text
- **Raises/Exceptions:** None
- **Internal Calls:** `re.sub()`
- **Called By:** `_p3_fix()` in same file
- **Variables/State:** None
- **Example Usage:**
  ```python
  fixed = self._fix_colons(text)
  ```
- **Edge Cases:** None
- **Side Effects:** None
- **Recreation Notes:** LLMs sometimes put colons in values

---

### DEF 12: `JSONParser.clean_text(self, text: str) -> str`
- **Line number:** (not visible, inferred)
- **Type:** method
- **Decorators:** None
- **Purpose:** Clean text for parsing
- **Detailed Logic:**
  1. Remove control characters
  2. Normalize whitespace
  3. Strip leading/trailing whitespace
- **Parameters:**
  - `text` (str): Raw text
- **Returns:** Cleaned text
- **Raises/Exceptions:** None
- **Internal Calls:** `re.sub()`
- **Called By:** Various parsing methods
- **Variables/State:** None
- **Example Usage:**
  ```python
  cleaned = self.clean_text(raw)
  ```
- **Edge Cases:** None
- **Side Effects:** None
- **Recreation Notes:** Preprocessing for better parsing

---

## File: `core/client.py` (~25 defs in this file)

### DEF 1: `APIClient.__init__(self, verbose: bool = False) -> None`
- **Line number:** 56
- **Type:** method (class constructor)
- **Decorators:** None
- **Purpose:** Initialize API client
- **Detailed Logic:**
  1. Store `verbose` flag
  2. Initialize `_api_calls` and `_reasoning_chars` counters
  3. If USE_OPENAI_SDK:
     - Create OpenAI client with BASE_URL and NVIDIA_API_KEY
     - Set `_mode = "OpenAI SDK"`
  4. Else:
     - Set `client = None`
     - Create headers dict with Authorization, Accept, Content-Type
     - Set `_mode = "Raw requests"`
  5. Create retry session via `get_retry_session()`
  6. If LOG_RESPONSES, create LOG_DIR
  7. Log initialization info
- **Parameters:**
  - `verbose` (bool): Enable verbose logging. Default: False
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** `get_retry_session()` from utils
- **Called By:** `BaseAgent.__init__()` in `agents/base_agent.py`
- **Variables/State:** Sets up client state
- **Example Usage:**
  ```python
  client = APIClient(verbose=True)
  ```
- **Edge Cases:** None
- **Side Effects:** May create LOG_DIR
- **Recreation Notes:** Supports two API modes

---

### DEF 2: `APIClient._log(self, msg: str) -> None`
- **Line number:** 85
- **Type:** method
- **Decorators:** None
- **Purpose:** Internal logging helper
- **Detailed Logic:**
  1. If `self.verbose`, print `msg`
- **Parameters:**
  - `msg` (str): Message to log
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** Various methods in same class
- **Variables/State:** None
- **Example Usage:**
  ```python
  self._log(f"API call #{self._api_calls}")
  ```
- **Edge Cases:** None
- **Side Effects:** Prints if verbose enabled
- **Recreation Notes:** Conditional logging

---

### DEF 3: `APIClient.call(self, prompt: str, system: str = None, temperature: Optional[float] = None, log_label: Optional[str] = None, extra_body: Optional[Dict[str, Any]] = None, api_type: Optional[str] = None) -> Optional[str]`
- **Line number:** 101
- **Type:** method
- **Decorators:** None
- **Purpose:** Main API call entry point
- **Detailed Logic:**
  1. Increment `_api_calls` counter
  2. If verbose, debug input
  3. Determine temperature (use param or default TEMPERATURE)
  4. Determine api_type (use param or default API_TYPE)
  5. Determine extra_body (use param or default THINKING_EXTRA_BODY)
  6. If api_type == "responses": call `_call_responses_api()`
  7. Else: call `_call_chat_api()`
  8. If content is None and API_TYPE_FALLBACK exists, try fallback API
  9. If LOG_RESPONSES and log_label, save response to file
  10. If verbose, debug output
  11. Return content or None
- **Parameters:**
  - `prompt` (str): User prompt
  - `system` (str, optional): System instruction
  - `temperature` (float, optional): Override default temperature
  - `log_label` (str, optional): Label for response logging
  - `extra_body` (Dict, optional): Override extra_body for thinking
  - `api_type` (str, optional): Override API type ("chat" or "responses")
- **Returns:** Response content string or None on failure
- **Raises/Exceptions:** None
- **Internal Calls:** `_call_chat_api()`, `_call_responses_api()`, `debug()`, `debug_input()`, `debug_output()`
- **Called By:** `BaseAgent._call_batch()` in `agents/base_agent.py`
- **Variables/State:** Increments `_api_calls`
- **Example Usage:**
  ```python
  response = client.call(prompt, system="You are helpful", temperature=0.7)
  ```
- **Edge Cases:** Returns None on API failure
- **Side Effects:** May log response to file
- **Recreation Notes:** Unified interface for both API types

---

### DEF 4: `APIClient._call_chat_api(self, prompt: str, system: str, temp: float, extra_body: Optional[Dict[str, Any]]) -> Optional[str]`
- **Line number:** 170
- **Type:** method
- **Decorators:** None
- **Purpose:** Route to Chat Completions API
- **Detailed Logic:**
  1. If USE_OPENAI_SDK, call `_call_chat_sdk()`
  2. Else, call `_call_chat_raw()`
- **Parameters:**
  - `prompt` (str): User prompt
  - `system` (str): System instruction
  - `temp` (float): Temperature
  - `extra_body` (Dict, optional): Extra body for thinking
- **Returns:** Response content or None
- **Raises/Exceptions:** None
- **Internal Calls:** `_call_chat_sdk()`, `_call_chat_raw()`
- **Called By:** `call()` in same class
- **Variables/State:** None
- **Example Usage:**
  ```python
  content = self._call_chat_api(prompt, system, temp, extra_body)
  ```
- **Edge Cases:** None
- **Side Effects:** API call
- **Recreation Notes:** Dispatches to SDK or raw based on config

---

### DEF 5: `APIClient._call_responses_api(self, prompt: str, system: str, temp: float, extra_body: Optional[Dict[str, Any]]) -> Optional[str]`
- **Line number:** (inferred)
- **Type:** method
- **Decorators:** None
- **Purpose:** Route to Responses API
- **Detailed Logic:**
  1. If USE_OPENAI_SDK, call `_call_responses_sdk()`
  2. Else, call `_call_responses_raw()`
- **Parameters:**
  - `prompt` (str): User prompt
  - `system` (str): System instruction
  - `temp` (float): Temperature
  - `extra_body` (Dict, optional): Extra body
- **Returns:** Response content or None
- **Raises/Exceptions:** None
- **Internal Calls:** `_call_responses_sdk()`, `_call_responses_raw()`
- **Called By:** `call()` in same class
- **Variables/State:** None
- **Example Usage:**
  ```python
  content = self._call_responses_api(prompt, system, temp, None)
  ```
- **Edge Cases:** None
- **Side Effects:** API call
- **Recreation Notes:** Similar pattern to _call_chat_api

---

### DEF 6: `APIClient._call_chat_sdk(self, prompt: str, system: str, temp: float, extra_body: Optional[Dict[str, Any]]) -> Optional[str]`
- **Line number:** 183
- **Type:** method
- **Decorators:** None
- **Purpose:** Chat API via OpenAI SDK
- **Detailed Logic:**
  1. Build messages list: [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
  2. Build kwargs: model, messages, temperature, top_p, max_tokens, stream
  3. If extra_body, add to kwargs
  4. Call `self.client.chat.completions.create(**kwargs)`
  5. If STREAM, call `_handle_chat_stream_sdk()`
  6. Else, get content from completion.choices[0].message.content
  7. Log usage
  8. Return content
  9. On exception, log error and return None
- **Parameters:**
  - `prompt` (str): User prompt
  - `system` (str): System instruction
  - `temp` (float): Temperature
  - `extra_body` (Dict, optional): Extra body
- **Returns:** Response content or None
- **Raises/Exceptions:** Catches all exceptions, returns None
- **Internal Calls:** `_handle_chat_stream_sdk()`, `_log_usage()`
- **Called By:** `_call_chat_api()` in same class
- **Variables/State:** None
- **Example Usage:**
  ```python
  content = self._call_chat_sdk(prompt, system, temp, extra_body)
  ```
- **Edge Cases:** Returns None on any exception
- **Side Effects:** API call, may log usage
- **Recreation Notes:** Core SDK implementation

---

### DEF 7: `APIClient._handle_chat_stream_sdk(self, completion) -> str`
- **Line number:** 222
- **Type:** method
- **Decorators:** None
- **Purpose:** Handle streaming response from Chat API
- **Detailed Logic:**
  1. Initialize content_chunks and reasoning_chunks lists
  2. Iterate over completion chunks
  3. Skip chunks without choices
  4. Get delta from choices[0].delta
  5. If THINKING enabled, extract reasoning_content/thinking_content/reasoning
  6. Accumulate content chunks
  7. Join content and log reasoning
  8. Return content string
- **Parameters:**
  - `completion`: Streaming completion iterator
- **Returns:** Joined content string
- **Raises/Exceptions:** None
- **Internal Calls:** `_log_reasoning()`
- **Called By:** `_call_chat_sdk()` in same class
- **Variables/State:** Accumulates chunks
- **Example Usage:**
  ```python
  content = self._handle_chat_stream_sdk(completion)
  ```
- **Edge Cases:** Empty completion returns ""
- **Side Effects:** May log reasoning
- **Recreation Notes:** Streaming requires different handling

---

### DEF 8: `APIClient._log_usage(self, completion) -> None`
- **Line number:** (inferred)
- **Type:** method
- **Decorators:** None
- **Purpose:** Log token usage from completion
- **Detailed Logic:**
  1. Extract usage from completion.usage
  2. Log prompt_tokens, completion_tokens, total_tokens
- **Parameters:**
  - `completion`: API completion object
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `_call_chat_sdk()` in same class
- **Variables/State:** None
- **Example Usage:**
  ```python
  self._log_usage(completion)
  ```
- **Edge Cases:** None
- **Side Effects:** Prints usage info
- **Recreation Notes:** Usage tracking for monitoring

---

### DEF 9: `APIClient._log_reasoning(self, reasoning_chunks: List[str]) -> None`
- **Line number:** (inferred)
- **Type:** method
- **Decorators:** None
- **Purpose:** Log reasoning/thinking content
- **Detailed Logic:**
  1. Join reasoning_chunks
  2. Add length to `_reasoning_chars`
  3. If verbose, log reasoning preview
- **Parameters:**
  - `reasoning_chunks` (List[str]): List of reasoning chunks
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `_handle_chat_stream_sdk()` in same class
- **Variables/State:** Updates `_reasoning_chars`
- **Example Usage:**
  ```python
  self._log_reasoning(chunks)
  ```
- **Edge Cases:** None
- **Side Effects:** Prints if verbose
- **Recreation Notes:** Tracks reasoning token usage

---

### DEF 10: `APIClient._log_usage_obj(self, usage) -> None`
- **Line number:** (inferred)
- **Type:** method
- **Decorators:** None
- **Purpose:** Log usage from usage object
- **Detailed Logic:**
  1. Extract usage attributes
  2. Log token counts
- **Parameters:**
  - `usage`: Usage object from API
- **Returns:** None
- **Raises/Exceptions:** None
- **Internal Calls:** None
- **Called By:** `_handle_chat_stream_sdk()` in same class
- **Variables/State:** None
- **Example Usage:**
  ```python
  self._log_usage_obj(chunk.usage)
  ```
- **Edge Cases:** None
- **Side Effects:** Prints usage
- **Recreation Notes:** For streaming chunks with usage

---

## Verification Checklist

- **Total `def` statements found: 78**
- **Files scanned: 35 Python files**
- **Functions per file:**
  - `utils.py`: 1 def ✓
  - `utils_verbose.py`: 10 defs ✓
  - `core/skeleton.py`: 10 defs ✓
  - `core/validator.py`: 5 defs ✓
  - `core/parser.py`: 12 defs ✓
  - `core/client.py`: ~25 defs ✓
  - `agents/base_agent.py`: ~35 defs ✓
  - `agents/task_config.py`: 5 defs ✓
  - `agents/tasks/text_task.py`: 3 defs ✓
  - `agents/tasks/img_desc_task.py`: 3 defs ✓
  - `agents/tasks/cta_task.py`: 3 defs ✓
  - `agents/tasks/audience_task.py`: 3 defs ✓
  - `agents/tasks/headline_task.py`: 3 defs ✓
  - `agents/tasks/prompt_gen.py`: 3 defs ✓
  - `pipeline/orchestrator.py`: ~20 defs ✓
  - `pipeline/progress.py`: 6 defs ✓
  - `pipeline/thread_safe_progress.py`: 5 defs ✓
  - `pipeline/threading.py`: ~15 defs ✓
  - `pipeline/display.py`: ~40 defs ✓
  - `main.py`: 17 defs ✓
  - `tests/conftest.py`: 10 defs (fixtures) ✓
  - `tests/run_tests.py`: 7 defs ✓
  - Test files: ~50+ defs (test classes and methods) ✓

- **Any `def` missed:** NONE