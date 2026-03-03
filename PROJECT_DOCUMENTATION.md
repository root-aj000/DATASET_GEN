# DATASET_GEN Project Documentation

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture Overview](#architecture-overview)
3. [Entry Point and CLI](#entry-point-and-cli)
4. [Configuration System](#configuration-system)
5. [Core Modules](#core-modules)
   - [API Client](#coreclientpy)
   - [JSON Parser](#coreparserpy)
   - [Skeleton Builder](#coreskeletonpy)
   - [Validator](#corevalidatorpy)
6. [Pipeline Modules](#pipeline-modules)
   - [Orchestrator](#pipelineorchestratorpy)
   - [Threading & Concurrency](#pipelinethreadingpy)
   - [Display Manager](#pipedisplaypy)
   - [Progress Manager](#pipelineprogresspy)
7. [Agent System](#agent-system)
   - [Base Agent](#agentsbase_agentpy)
   - [Task Configuration](#agentstask_configpy)
   - [Task Implementations](#task-implementations)
8. [Utilities](#utilities)
9. [Verbose Flag and Logging System](#verbose-flag-and-logging-system)
10. [Data Flow](#data-flow)
11. [Concurrency Model](#concurrency-model)
12. [Error Handling](#error-handling)

---

## Project Overview

**DATASET_GEN** is a sophisticated dataset generation pipeline that uses Large Language Models (LLMs) to generate synthetic advertising/marketing datasets. The system creates structured CSV datasets with various columns including themes, emotions, sentiments, and AI-generated text content.

The project is designed to:
- Generate large-scale synthetic datasets (default 3240 rows across 9 themes)
- Use LLM APIs (NVIDIA NIM, OpenAI-compatible APIs) for text generation
- Process data in parallel using thread pools
- Save progress and resume interrupted operations
- Validate generated data against mathematically guaranteed distributions

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         main.py (CLI)                               │
│                  (Entry point, command router)                      │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        │                      │                      │
        ▼                      ▼                      ▼
┌───────────────┐    ┌─────────────────┐    ┌────────────────┐
│  config.py    │    │ pipeline/       │    │   agents/      │
│ (Configuration│    │ orchestrator.py │    │ base_agent.py  │
│  & Constants) │    │                 │    │                │
└───────────────┘    └────────┬────────┘    └───────┬────────┘
                              │                     │
        ┌─────────────────────┼─────────────────────┼─────────────┐
        │                     │                     │             │
        ▼                     ▼                     ▼             ▼
┌───────────────┐    ┌─────────────────┐    ┌────────────────┐  ┌──────────┐
│ core/client.py│    │ pipeline/       │    │ pipeline/      │  │  agents/ │
│ (API calls)   │    │ threading.py    │    │ display.py     │  │ task_*.py│
│               │    │ (Thread pool)   │    │ (Rich UI)      │  │          │
└───────────────┘    └─────────────────┘    └────────────────┘  └──────────┘
        │                                                             │
        │                     ┌─────────────────┐                    │
        └─────────────────────┤  core/parser.py │◄───────────────────┘
                              │ (JSON parsing)  │
                              └────────┬────────┘
                                       │
                              ┌────────┴────────┐
                              │  core/         │
                              │ skeleton.py     │
                              │ (Data structure)│
                              └────────┬────────┘
                                       │
                              ┌────────┴────────┐
                              │  core/         │
                              │ validator.py    │
                              │ (Validation)    │
                              └─────────────────┘
```

---

## Entry Point and CLI

### [`main.py`](main.py:480)

The main entry point provides a Rich CLI interface for dataset generation. It handles command routing, CSV resolution, and orchestrates user interactions.

#### Global Variables

| Variable | Type | Purpose |
|----------|------|---------|
| [`VERBOSE`](main.py:720) | `bool` | Global verbose flag set via `-v`/`--verbose` CLI flags |
| [`display`](main.py:497) | `DisplayManager` | Display manager instance for terminal output |

#### Key Functions

##### [`main()`](main.py:726)
Main entry point that:
1. Parses global flags including `-v`/`--verbose`
2. Routes commands to appropriate handlers
3. Sets the global `VERBOSE` flag for the entire application

##### CSV Resolution Functions

| Function | Purpose |
|----------|---------|
| [`find_csv(csv_input)`](main.py:504) | Resolves CSV path from input (direct path, filename search, or interactive selection) |
| [`get_available_csvs()`](main.py:551) | Lists available CSV files with metadata (size, rows, modification time) |
| [`select_csv_interactive()`](main.py:662) | Interactive CSV file selection when no input provided |
| [`get_latest_dataset()`](main.py:702) | Gets most recent dataset CSV (excluding skeleton files) |

##### Command Functions

| Command | Function | Description |
|---------|----------|-------------|
| `run` | [`cmd_run(args)`](main.py:772) | Run a single task on dataset |
| `generate` | [`cmd_generate(args)`](main.py:825) | Run full pipeline (text → img_desc → cta → audience) |
| `skeleton` | [`cmd_skeleton(args)`](main.py:866) | Build skeleton only (no LLM) |
| `validate` | [`cmd_validate(args)`](main.py:895) | Validate dataset |
| `status` | [`cmd_status(args)`](main.py:920) | Show progress status |
| `clean` | [`cmd_clean(args)`](main.py:942) | Remove progress files |
| `tasks` | [`cmd_tasks(args)`](main.py:966) | List available tasks |
| `list`/`ls` | [`cmd_list(args)`](main.py:973) | List available CSV files |

#### CLI Usage Examples

```bash
# Run single task with interactive CSV selection
python main.py run text

# Run task on specific CSV
python main.py run text dataset.csv

# Run task on most recent dataset
python main.py run audience --latest

# Full pipeline
python main.py generate

# Full pipeline, ignore saved progress
python main.py generate --fresh

# Build skeleton only
python main.py skeleton

# Validate dataset
python main.py validate

# Enable verbose mode
python main.py -v run text dataset.csv
```

---

## Configuration System

### [`config.py`](config.py:1)

Central configuration file containing all system parameters.

#### Batch Processing Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| [`TEXT_BATCH_SIZE`](config.py:8) | 30 | Number of rows per batch for LLM processing |
| [`DELAY_BETWEEN_BATCHES`](config.py:9) | 2 | Seconds to wait between batches |
| [`MAX_RETRIES`](config.py:10) | 3 | Maximum retry attempts for API calls |
| [`RETRY_DELAY`](config.py:11) | 3 | Seconds to wait before retry |

#### Multi-threading Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| [`ENABLE_MULTITHREADING`](config.py:14) | True | Enable parallel processing |
| [`MAX_WORKERS`](config.py:15) | 4 | Maximum concurrent worker threads |
| [`TEXT_BATCH_MAX_RETRIES`](config.py:16) | 3 | Retries per batch |
| [`TEXT_BATCH_RETRY_DELAY`](config.py:17) | 2.0 | Base delay for exponential backoff |

#### Rate Limiting Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| [`API_RATE_LIMIT_MAX_CALLS`](config.py:20) | 10 | Maximum API calls per time window |
| [`API_RATE_LIMIT_TIME_WINDOW`](config.py:21) | 60.0 | Time window in seconds |
| [`ENABLE_RATE_LIMITING`](config.py:22) | True | Enable rate limiting |

#### API Configuration

| Variable | Description |
|----------|-------------|
| [`USE_OPENAI_SDK`](config.py:27) | Use OpenAI SDK vs raw requests |
| [`ACTIVE_PROFILE`](config.py:28) | Current model profile (default: "oss-120") |
| [`NVIDIA_API_KEY`](config.py:34) | API key for NVIDIA NIM |
| [`BASE_URL`](config.py:41) | Base API URL |
| [`INVOKE_URL`](config.py:42) | Chat completions endpoint |
| [`RESPONSES_URL`](config.py:43) | Responses API endpoint |
| [`MODEL_NAME`](config.py:219) | Current model name |
| [`API_TYPE`](config.py:220) | "chat" or "responses" |
| [`TEMPERATURE`](config.py:222) | LLM temperature setting |
| [`STREAM`](config.py:227) | Enable streaming responses |
| [`THINKING`](config.py:228) | Enable thinking/reasoning mode |

#### Dataset Structure Configuration

| Variable | Description |
|----------|-------------|
| [`THEME_OBJECTS`](config.py:248) | Dictionary mapping themes to objects |
| [`THEME_ORDER`](config.py:260) | Ordered list of themes |
| [`EMOTION_ORDER`](config.py:268) | ["Joy", "Anger", "Trust", "Excitement", "Fear"] |
| [`SENTIMENT_ORDER`](config.py:269) | ["Positive", "Negative", "Neutral"] |
| [`PER_OBJECT_DISTRIBUTION`](config.py:271) | Emotion-sentiment distribution per object |
| [`TOTAL_ROWS`](config.py:266) | Total rows (default: 3240) |
| [`NUM_CYCLES`](config.py:294) | Number of cycles (4 by default) |

#### Numeric Mappings

| Variable | Description |
|----------|-------------|
| [`THEME_NUM`](config.py:261) | Theme to number mapping |
| [`SENTIMENT_NUM`](config.py:303) | Sentiment to number mapping |
| [`EMOTION_NUM`](config.py:304) | Emotion to number mapping |
| [`COLOUR_NUM`](config.py:305) | Colour to number mapping |
| [`AUDIENCE_NUM`](config.py:308) | Audience to number mapping |

#### Model Profiles

The system supports multiple model profiles defined in [`MODEL_PROFILES`](config.py:86):

- **oss-120**: OpenAI/GPT OSS 120b (Responses API)
- **oss-20**: OpenAI/GPT OSS 20b (Responses API with thinking)
- **qwen**: Qwen 2.5 Coder 32b (Chat API)
- **llama**: Llama 4 Maverick (Chat API)
- **deepseek**: DeepSeek V3.2 (Chat API with thinking)
- **glm4/5**: GLM models (Chat API with GLM thinking)

---

## Core Modules

### [`core/client.py`](core/client.py:44)

Unified API client supporting both Chat Completions and Responses APIs with automatic model-specific thinking/reasoning mode handling.

#### Class: [`APIClient`](core/client.py:44)

**Purpose**: Central API client for all LLM interactions.

**Constructor Parameters**:
- `verbose: bool` - Enable verbose logging

**Key Attributes**:
- `client` - OpenAI client (SDK mode) or None (raw mode)
- `_mode` - "OpenAI SDK" or "Raw requests"
- `_api_calls` - Count of API calls made
- `_reasoning_chars` - Characters of reasoning/thinking discarded

#### Main Methods

| Method | Purpose |
|--------|---------|
| [`call(prompt, system, temperature, log_label, extra_body, api_type)`](core/client.py:95) | Main entry point - routes to appropriate API |
| [`_call_chat_api()`](core/client.py:149) | Route to Chat Completions API |
| [`_call_responses_api()`](core/client.py:319) | Route to Responses API |
| [`call_chat()`](core/client.py:545) | Explicitly call Chat API |
| [`call_responses()`](core/client.py:555) | Explicitly call Responses API |
| [`get_stats()`](core/client.py:565) | Get client statistics |

#### API Modes

1. **OpenAI SDK Mode**: Uses `openai` package for API calls
2. **Raw Requests Mode**: Direct HTTP requests for lower overhead

#### Thinking/Reasoning Handling

The client automatically handles thinking/reasoning output from models:
- Standard NVIDIA/DeepSeek style (`reasoning_content`)
- GLM style (`thinking_content`)
- Responses API style (`reasoning_text`)

#### Verbose Logging

The `_log()` method at line 79 outputs messages when `verbose=True`:
```python
def _log(self, msg: str):
    if self.verbose:
        print(msg)
```

---

### [`core/parser.py`](core/parser.py:12)

JSON parser with 5 fallback strategies for robust parsing of LLM responses.

#### Class: [`JSONParser`](core/parser.py:12)

**Purpose**: Parse LLM JSON output using multiple fallback strategies.

#### Parsing Strategies (Batch)

| Strategy | Method | Description |
|----------|--------|-------------|
| 1 | [`_p1_direct()`](core/parser.py:59) | Direct JSON parse |
| 2 | [`_p2_clean()`](core/parser.py:69) | Clean markdown code blocks |
| 3 | [`_p3_fix()`](core/parser.py:92) | Fix common JSON errors |
| 4 | [`_p4_line()`](core/parser.py:124) | Parse individual JSON objects |
| 5 | [`_p5_regex()`](core/parser.py:157) | Regex extraction |

#### Key Methods

| Method | Purpose |
|--------|---------|
| [`parse_batch(raw, primary_key, all_keys)`](core/parser.py:29) | Parse batch JSON output |
| [`parse_single(raw, keys, min_length)`](core/parser.py:192) | Parse single JSON object |
| [`clean_text(text)`](core/parser.py:295) | Clean extracted text |
| [`_fix_colons(s)`](core/parser.py:255) | Fix colons inside JSON string values |

---

### [`core/skeleton.py`](core/skeleton.py:141)

Builds a perfectly grouped skeleton dataset with mathematically guaranteed distributions.

#### Purpose

Creates the base dataset structure with:
- Theme → Object → Emotion → Sentiment → Cycle grouping
- Shuffled auxiliary columns (colours, attention scores, CTR, shares, audience)
- Numeric code mappings for all categorical columns

#### Key Functions

| Function | Purpose |
|----------|---------|
| [`build_skeleton(seed)`](core/skeleton.py:141) | Build complete skeleton DataFrame |
| [`verify_skeleton(df)`](core/skeleton.py:246) | Verify all distribution requirements |
| [`print_skeleton_summary(df)`](core/skeleton.py:350) | Print skeleton statistics |

#### Grouping Order

The skeleton is built in perfect grouping order:
1. **Theme** (Food → Fashion → Tech → ...)
2. **Object** (within each theme, objects in order)
3. **Emotion** (within each object: Joy → Anger → Trust → Excitement → Fear)
4. **Sentiment** (within each emotion: Positive → Negative → Neutral)
5. **Cycle** (within each cell: cycle 1, cycle 2, ... cycle N)

#### Column Structure

| Column | Type | Description |
|--------|------|-------------|
| `image_path` | str | Path to sample image |
| `text` | str | Generated text (empty in skeleton) |
| `theme` | str | Theme category |
| `theme_num` | int | Numeric code for theme |
| `sentiment` | str | Positive/Negative/Neutral |
| `sentiment_num` | int | Numeric code for sentiment |
| `emotion` | str | Joy/Anger/Trust/Excitement/Fear |
| `emotion_num` | int | Numeric code for emotion |
| `dominant_colour` | str | Colour category |
| `dominant_colour_num` | int | Numeric code for colour |
| `attention_score` | str | High/Medium/Low |
| `attention_score_num` | int | Numeric code |
| `trust_safety` | str | Safe/Unsafe/Questionable |
| `trust_safety_num` | int | Numeric code |
| `target_audience` | str | Target audience category |
| `target_audience_num` | int | Numeric code |
| `predicted_ctr` | str | High/Medium/Low |
| `predicted_ctr_num` | int | Numeric code |
| `likelihood_shares` | str | High/Medium/Low |
| `likelihood_shares_num` | int | Numeric code |
| `keywords` | str | Extracted keywords (empty in skeleton) |
| `monetary_mention` | str | Price/offers |
| `call_to_action` | str | CTA text |
| `object_detected` | str | Object category |

---

### [`core/validator.py`](core/validator.py:44)

Validates datasets against expected distributions and data quality rules.

#### Key Functions

| Function | Purpose |
|----------|---------|
| [`validate_dataset(df)`](core/validator.py:44) | Full validation for any scale |
| [`print_full_report(df)`](core/validator.py:154) | Print comprehensive validation report |
| [`validate_columns_exist(df, columns)`](core/validator.py:225) | Check required columns |
| [`validate_column_filled(df, column, min_length)`](core/validator.py:240) | Check column fill status |

#### Validation Checks

1. **Columns**: All expected columns present
2. **Row count**: Matches TOTAL_ROWS
3. **Distributions**: Each column matches EXPECTED dict
4. **Sentiment ↔ Trust**: Sentiment matches trust_safety mapping
5. **Forbidden combos**: No forbidden Emotion×Sentiment pairs
6. **Per-object joint**: Correct Emotion×Sentiment per object
7. **Theme × Sentiment**: Correct count per theme-sentiment pair
8. **Theme × Emotion**: Correct count per theme-emotion pair
9. **Text quality**: No duplicates, no empty texts, no brand names

---

## Pipeline Modules

### [`pipeline/orchestrator.py`](pipeline/orchestrator.py:410)

Unified pipeline orchestrator that manages task execution, progress saving, and data flow.

#### Class: [`DatasetPipeline`](pipeline/orchestrator.py:410)

**Purpose**: Orchestrate dataset generation tasks with progress tracking and resume capability.

#### Key Methods

| Method | Purpose |
|--------|---------|
| [`run_task(task_name, input_csv, seed, force_restart)`](pipeline/orchestrator.py:435) | Run single task |
| [`run_tasks(task_names, seed, force_restart, input_csv)`](pipeline/orchestrator.py:463) | Run multiple tasks in sequence |
| [`_fresh_task(task, progress_mgr, input_csv, seed)`](pipeline/orchestrator.py:552) | Run task from scratch |
| [`_resume_task(task, progress_mgr, progress, seed)`](pipeline/orchestrator.py:612) | Resume from saved progress |
| [`_run_batched(task, df, progress_mgr, start_batch)`](pipeline/orchestrator.py:680) | Execute task in batches |
| [`_save_final(df, task_name)`](pipeline/orchestrator.py:773) | Save final dataset |

#### Task Completion Detection

The [`_is_task_complete()`](pipeline/orchestrator.py:418) method checks if a task is already complete by examining if the primary column has values above minimum length:

```python
def _is_task_complete(self, df: pd.DataFrame, task: TaskConfig) -> bool:
    """Check if task is already complete."""
    if task.primary_column not in df.columns:
        return False
    filled = sum(1 for v in df[task.primary_column].fillna("").astype(str)
                 if len(v) >= task.min_length)
    return filled == len(df)
```

---

### [`pipeline/threading.py`](pipeline/threading.py:200)

Thread pool executor for parallel batch processing with thread-safe operations.

#### Key Classes

##### [`Batch`](pipeline/threading.py:24) (Immutable Dataclass)
- `batch_idx`: Index of batch
- `start_idx`: Starting row index
- `end_idx`: Ending row index
- `rows`: List of row dictionaries

##### [`BatchResult`](pipeline/threading.py:38)
- `batch_idx`: Batch index
- `rows`: Processed rows
- `error`: Exception if failed
- `retry_count`: Number of retries

##### [`SharedDeduplicationSet`](pipeline/threading.py:46)
Thread-safe set for tracking used values across all agents:

```python
class SharedDeduplicationSet:
    def __init__(self):
        self._used: Set[str] = set()
        self._lock = threading.Lock()
    
    def try_add(self, value: str) -> bool:
        """Returns True if new, False if duplicate."""
        with self._lock:
            if value in self._used:
                return False
            self._used.add(value)
            return True
```

##### [`RateLimiter`](pipeline/threading.py:87)
Token bucket rate limiter for API protection:

```python
class RateLimiter:
    def __init__(self, max_calls: int, time_window: float):
        self.max_calls = max_calls
        self.time_window = time_window
        self.calls: List[float] = []
        self.lock = threading.Lock()
    
    def wait_if_needed(self):
        """Block if rate limit would be exceeded."""
```

##### [`ResultCollector`](pipeline/threading.py:122)
Thread-safe collector for batch results using explicit batch indexing:

```python
class ResultCollector:
    def __init__(self):
        self._results: Dict[int, BatchResult] = {}
        self._lock = threading.Lock()
        self._errors: List[Tuple[int, Exception]] = []
```

##### [`ThreadPoolBatchProcessor`](pipeline/threading.py:200)
Main thread pool executor:

```python
class ThreadPoolBatchProcessor:
    def __init__(self, task, max_workers, max_retries, 
                 retry_delay, verbose, shared_dedup, rate_limiter):
        # ...
    
    def process_all(self, all_rows, batch_size, progress_callback, start_batch):
        """Process all batches in parallel."""
```

---

### [`pipeline/display.py`](pipeline/display.py:47)

Rich CLI display manager for beautiful terminal output with fallback to basic print.

#### Global Variable

| Variable | Type | Description |
|----------|------|-------------|
| [`RICH_AVAILABLE`](pipeline/display.py:32) | `bool` | Whether Rich library is installed |

#### Class: [`DisplayManager`](pipeline/display.py:47)

**Purpose**: Centralized display output with Rich formatting and fallback.

#### Constructor

```python
def __init__(self, verbose: bool = True):
    self.verbose = verbose
    self.console = Console() if RICH_AVAILABLE else None
    self._start_time = time.time()
    self._batch_times: List[float] = []
```

#### Display Methods

| Method | Purpose |
|--------|---------|
| [`banner(title, subtitle, data, style)`](pipeline/display.py:63) | Display fancy banner |
| [`header(text, style)`](pipeline/display.py:115) | Section header |
| [`subheader(text, style)`](pipeline/display.py:125) | Subsection header |
| [`success(message)`](pipeline/display.py:136) | Success message (✓) |
| [`error(message)`](pipeline/display.py:143) | Error message (✗) |
| [`warning(message)`](pipeline/display.py:150) | Warning message (⚠) |
| [`info(message)`](pipeline/display.py:157) | Info message (ℹ) |
| [`log(message, style)`](pipeline/display.py:164) | Log message (verbose) |
| [`create_progress()`](pipeline/display.py:177) | Create Rich progress bar |
| [`table(title, columns, rows)`](pipeline/display.py:219) | Display table |
| [`task_banner()`](pipeline/display.py:284) | Task start banner |
| [`task_complete()`](pipeline/display.py:400) | Task completion display |
| [`phase_status()`](pipeline/display.py:445) | Phase progress |
| [`resume_prompt()`](pipeline/display.py:475) | Resume/fresh start prompt |
| [`final_summary()`](pipeline/display.py:530) | Final pipeline summary |

---

### [`pipeline/progress.py`](pipeline/progress.py:1)

Progress manager for saving/resuming pipeline state.

*(File content not fully analyzed - stores progress state to disk for resume capability)*

---

## Agent System

### [`agents/base_agent.py`](agents/base_agent.py:388)

Generic 5-phase generation engine that works with any TaskConfig.

#### Class: [`BaseAgent`](agents/base_agent.py:388)

**Purpose**: Universal agent executing any TaskConfig with 5-phase generation.

#### Constructor

```python
def __init__(self, task: TaskConfig, verbose: bool = False):
    self.task = task
    self.verbose = verbose
    
    # Check for global VERBOSE flag from CLI at runtime
    cli_verbose = self._get_cli_verbose()
    
    # Use CLI verbose if set, otherwise use instance verbose
    final_verbose = cli_verbose or verbose
    
    # Shared client and parser - verbose controlled by CLI -v flag
    self.client = APIClient(verbose=final_verbose)
    self.parser = JSONParser(verbose=final_verbose)
    
    # Display manager
    self.display = DisplayManager(verbose=verbose) if DISPLAY_AVAILABLE else None
    
    # Deduplication tracking
    self._used_values: Set[str] = set()
    
    # Shared dedup set for parallel execution (thread-safe)
    self._shared_dedup: Optional['SharedDeduplicationSet'] = None
```

#### 5-Phase Generation Process

| Phase | Method | Description |
|-------|--------|-------------|
| 1 | [`_phase_full()`](agents/base_agent.py:497) | Full batch API call |
| 2 | [`_phase_retry()`](agents/base_agent.py:503) | Retry gaps with new prompts |
| 3 | [`_phase_micro()`](agents/base_agent.py:515) | Micro-batches (5 rows) |
| 4 | [`_phase_single()`](agents/base_agent.py:530) | Single generation with variations |
| 5 | [`_phase_fallback()`](agents/base_agent.py:543) | Rule-based fallback construction |

#### Key Methods

| Method | Purpose |
|--------|---------|
| [`generate(rows, batch_label)`](agents/base_agent.py:452) | Main entry point - generates all output columns |
| [`_call_batch(rows, label)`](agents/base_agent.py:563) | Call API for batch with retries |
| [`_single_generate(row, label)`](agents/base_agent.py:597) | Generate single row with variations |
| [`_fill(result, items, indices)`](agents/base_agent.py:630) | Fill result rows from parsed items |
| [`_is_valid(values)`](agents/base_agent.py:690) | Validate generated values |
| [`_check_dedup(values)`](agents/base_agent.py:700) | Check deduplication |
| [`get_stats()`](agents/base_agent.py:710) | Get generation statistics |

---

### [`agents/task_config.py`](agents/task_config.py:10)

Task configuration and registry system.

#### Class: [`TaskConfig`](agents/task_config.py:10) (Dataclass)

**Purpose**: Define a generation task with dynamic columns.

```python
@dataclass
class TaskConfig:
    # Identity
    name: str  # e.g., "text_gen", "img_desc", "cta"
    
    # Output columns (DYNAMIC)
    output_columns: List[str]  # e.g., ["text", "keywords"]
    
    # Primary column (for validation)
    primary_column: str = ""
    
    # Minimum length for "filled" check
    min_length: int = 10
    
    # Prompts
    system_prompt: str = ""
    system_prompt_single: str = ""
    
    # Prompt builders
    batch_prompt_builder: Optional[Callable[[List[Dict]], str]] = None
    single_prompt_builder: Optional[Callable[[Dict, int], str]] = None
    
    # Fallback builder (Phase 5)
    fallback_builder: Optional[Callable[[Dict], Dict[str, str]]] = None
    
    # Deduplication
    deduplicate: bool = True
    
    # API overrides
    temperature: Optional[float] = None
    max_retries: Optional[int] = None
    retry_delay: Optional[float] = None
```

#### Class: [`TaskRegistry`](agents/task_config.py:81)

Registry of all available tasks.

| Method | Purpose |
|--------|---------|
| [`register(task)`](agents/task_config.py:90) | Register a task |
| [`get(name)`](agents/task_config.py:95) | Get task by name |
| [`list_tasks()`](agents/task_config.py:100) | List all registered task names |
| [`all()`](agents/task_config.py:105) | Get all tasks |

---

### Task Implementations

#### Task Files

| File | Task Name | Output Columns |
|------|-----------|----------------|
| [`agents/tasks/text_task.py`](agents/tasks/text_task.py:1) | `text` | `text`, `keywords` |
| [`agents/tasks/img_desc_task.py`](agents/tasks/img_desc_task.py:1) | `img_desc` | `img_desc` |
| [`agents/tasks/cta_task.py`](agents/tasks/cta_task.py:1) | `cta` | `monetary_mention`, `call_to_action` |
| [`agents/tasks/audience_task.py`](agents/tasks/audience_task.py:1) | `audience` | `target_audience` |
| [`agents/tasks/prompt_gen.py`](agents/tasks/prompt_gen.py:1) | `prompt_gen` | `prompt` |

---

## Utilities

### [`utils.py`](utils.py:1)

Utility functions including retry session for HTTP requests.

---

## Verbose Flag and Logging System

### How Verbose Mode Works

The verbose flag controls detailed logging throughout the application. It flows through multiple layers:

#### 1. CLI Level ([`main.py`](main.py:719))

```python
# Global verbose flag - set by -v/--verbose
VERBOSE = False

def is_verbose() -> bool:
    """Check if verbose mode is enabled."""
    return VERBOSE

def main():
    global VERBOSE
    # Parse global flags first
    args = sys.argv[1:]
    clean_args = []
    for arg in args:
        if arg in ("-v", "--verbose"):
            VERBOSE = True
        else:
            clean_args.append(arg)
    
    # Show verbose status early
    if VERBOSE:
        print(" [VERBOSE MODE ENABLED]", flush=True)
```

#### 2. Display Manager Level ([`pipeline/display.py`](pipeline/display.py:53))

```python
def __init__(self, verbose: bool = True):
    self.verbose = verbose
    # ...

def log(self, message: str, style: str = "dim"):
    """Print log message."""
    if not self.verbose:
        return
    # Print message...
```

#### 3. API Client Level ([`core/client.py`](core/client.py:50))

```python
def __init__(self, verbose: bool = False):
    self.verbose = verbose
    # ...

def _log(self, msg: str):
    if self.verbose:
        print(msg)
```

#### 4. Base Agent Level ([`agents/base_agent.py`](agents/base_agent.py:400))

```python
def __init__(self, task: TaskConfig, verbose: bool = False):
    # ...
    # Check for global VERBOSE flag from CLI at runtime
    cli_verbose = self._get_cli_verbose()
    
    # Use CLI verbose if set, otherwise use instance verbose
    final_verbose = cli_verbose or verbose
    
    # Shared client and parser - verbose controlled by CLI -v flag
    self.client = APIClient(verbose=final_verbose)
    self.parser = JSONParser(verbose=final_verbose)
```

### Verbose Control Flow

```
CLI (-v flag)
    │
    ▼
main.py:main() ──sets global VERBOSE──► VERBOSE variable
    │
    ▼
DatasetPipeline() ──passes to──► DisplayManager(verbose)
    │
    ▼
BaseAgent() ──checks _get_cli_verbose()──► APIClient(verbose)
    │                                          │
    │                                          ▼
    └───────────────────────► JSONParser(verbose)
```

### What Gets Logged (When Verbose=True)

| Component | Log Messages |
|-----------|--------------|
| `main.py` | Verbose mode enabled, CSV resolution details |
| `DisplayManager` | All log() calls, phase status, progress updates |
| `APIClient` | API calls, token usage, thinking content discarded |
| `JSONParser` | Parsing strategy used, items parsed |
| `BaseAgent` | Phase execution, gaps found, retry attempts |
| `ThreadPoolBatchProcessor` | Batch processing, errors, completion |

---

## Data Flow

### Full Pipeline Data Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│ 1. INITIALIZATION                                                   │
│    - Parse CLI arguments                                            │
│    - Load configuration from config.py                              │
│    - Create DisplayManager instance                                 │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 2. INPUT RESOLUTION                                                 │
│    - find_csv() - resolve input CSV path                            │
│    - If no CSV: build_skeleton()                                    │
│    - Load into pandas DataFrame                                     │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 3. TASK EXECUTION (per task)                                        │
│    - Check if task already complete                                 │
│    - Create ProgressManager                                         │
│    - Load saved progress (if resuming)                              │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 4. BATCH PROCESSING                                                 │
│    - Split DataFrame into batches                                   │
│    - Create ThreadPoolBatchProcessor                                │
│    - For each batch:                                                │
│      a. Create BaseAgent instance                                   │
│      b. Call _call_batch() → APIClient.call()                       │
│      c. Parse response with JSONParser                              │
│      d. Fill result rows                                            │
│      e. Save progress                                               │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 5. 5-PHASE GENERATION (per batch)                                   │
│    Phase 1: Full batch API call                                     │
│    Phase 2: Retry gaps                                              │
│    Phase 3: Micro-batches (5 rows)                                  │
│    Phase 4: Single generation with variations                       │
│    Phase 5: Fallback construction                                   │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│ 6. OUTPUT                                                           │
│    - Save final CSV to generated_datasets/                          │
│    - Run validation                                                 │
│    - Display summary                                                │
└─────────────────────────────────────────────────────────────────────┘
```

### Task Chaining

When running multiple tasks in sequence (`run_tasks()`):

1. First task uses skeleton or provided input
2. Each subsequent task uses the previous task's output
3. Temporary CSV files created in `generated_datasets/_temp_*.csv`
4. Tasks marked complete are skipped on subsequent runs

---

## Concurrency Model

### Thread Pool Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     ThreadPoolBatchProcessor                        │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    ThreadPoolExecutor                        │   │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐        │   │
│  │  │Worker 1 │  │Worker 2 │  │Worker 3 │  │Worker 4 │        │   │
│  │  │         │  │         │  │         │  │         │        │   │
│  │  │Batch 0  │  │Batch 1  │  │Batch 2  │  │Batch 3  │        │   │
│  │  └─────────┘  └─────────┘  └─────────┘  └─────────┘        │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                      │
│                              ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                      ResultCollector                        │   │
│  │  - Thread-safe result storage                               │   │
│  │  - Explicit batch indexing                                  │   │
│  │  - Error tracking                                           │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                      │
│                              ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                   SharedDeduplicationSet                    │   │
│  │  - Thread-safe deduplication                                │   │
│  │  - Prevents duplicate values                                │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                              │                                      │
│                              ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                        RateLimiter                          │   │
│  │  - Token bucket algorithm                                   │   │
│  │  - Prevents API rate limit violations                       │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### Thread Safety Mechanisms

| Mechanism | Purpose |
|-----------|---------|
| `threading.Lock` | Protect shared state access |
| `SharedDeduplicationSet._lock` | Thread-safe value tracking |
| `RateLimiter.lock` | Thread-safe rate limiting |
| `ResultCollector._lock` | Thread-safe result collection |
| Immutable `Batch` (frozen=True) | Prevent data corruption |

---

## Error Handling

### Error Handling Strategies

1. **API Call Failures**
   - Retry with exponential backoff (`MAX_RETRIES` attempts)
   - Fallback to alternative API type if configured

2. **JSON Parsing Failures**
   - 5 fallback strategies (direct, clean, fix, line, regex)
   - Phase-based fallback generation

3. **Batch Processing Errors**
   - Per-batch retry with exponential backoff
   - Track failed batches separately
   - Fail if >50% batches fail

4. **Progress Recovery**
   - Save progress after each batch
   - Resume from last completed batch
   - Interactive resume/fresh start prompt

5. **Validation Errors**
   - Comprehensive validation checks
   - Detailed error reporting
   - Exit with error code if validation fails

---

## Summary

The DATASET_GEN project is a comprehensive dataset generation pipeline that:

1. **Generates structured datasets** using LLM APIs with configurable models
2. **Processes in parallel** using thread pools with thread-safe operations
3. **Saves progress** for resume capability
4. **Validates output** against mathematically guaranteed distributions
5. **Provides rich CLI** with verbose logging throughout

The verbose flag (`-v`/`--verbose`) flows through all layers of the application, controlling detailed logging from CLI parsing through API calls to batch processing, enabling comprehensive debugging and monitoring of the pipeline execution.