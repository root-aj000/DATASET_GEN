# Architecture Blueprint

## High-Level Overview

**DATASET_GEN** is a **CLI tool** for generating synthetic advertising datasets using AI. It follows a **pipeline architecture** with modular components that can be combined flexibly.

### Architecture Pattern
- **Layered Architecture** with clear separation of concerns
- **Plugin-based Task System** via TaskRegistry
- **5-Phase Generation Strategy** with automatic fallback
- **Producer-Consumer Pattern** for batch processing

### System Type
- **Command-Line Tool** with multiple subcommands
- **Data Pipeline** processing rows through stages
- **API Client** interacting with NVIDIA's OpenAI-compatible API

---

## System Diagram

```mermaid
graph TB
    subgraph CLI["CLI Layer (main.py)"]
        CLI_main[main.py<br/>Command Router]
    end

    subgraph Pipeline["Pipeline Layer"]
        P_orch[orchestrator.py<br/>DatasetPipeline]
        P_disp[display.py<br/>DisplayManager]
        P_prog[progress.py<br/>ProgressManager]
        P_thread[threading.py<br/>ThreadPoolBatchProcessor]
    end

    subgraph Agents["Agent Layer"]
        A_base[base_agent.py<br/>BaseAgent<br/>5-Phase Engine]
        A_config[task_config.py<br/>TaskConfig<br/>TaskRegistry]
        A_tasks[tasks/<br/>TEXT_TASK<br/>IMG_DESC_TASK<br/>CTA_TASK<br/>AUDIENCE_TASK<br/>PROMPT_TASK]
    end

    subgraph Core["Core Layer"]
        C_client[client.py<br/>APIClient]
        C_parser[parser.py<br/>JSONParser]
        C_skel[skeleton.py<br/>build_skeleton]
        C_valid[validator.py<br/>validate_dataset]
    end

    subgraph Config["Configuration"]
        CFG[config.py<br/>NVIDIA_API_KEY<br/>MODEL_PROFILES<br/>THEME_ORDER<br/>etc.]
    end

    subgraph External["External Services"]
        EXT_API[NVIDIA API<br/>OpenAI-Compatible]
    end

    CLI_main --> P_orch
    P_orch --> P_disp
    P_orch --> P_prog
    P_orch --> P_thread
    P_orch --> A_base
    P_orch --> C_skel
    P_orch --> C_valid

    A_base --> A_config
    A_base --> C_client
    A_base --> C_parser
    A_base --> A_tasks

    P_thread --> A_base
    P_thread --> A_config

    C_client --> EXT_API
    C_client --> CFG
    C_skel --> CFG
    C_valid --> CFG

    P_prog -.->|"save/load<br/>progress"| P_orch
```

---

## Data Flow

### Full Pipeline Execution (`python main.py generate`)

```
1. User runs: python main.py generate
   └─> main.main() receives command

2. main() parses args, calls cmd_generate()
   └─> Creates DatasetPipeline(verbose=True)

3. DatasetPipeline.run_tasks(["text", "img_desc", "cta", "audience"])
   └─> For each task name in sequence:
       a. If first task: build skeleton
       b. Run task on skeleton/previous output
       c. Save intermediate CSV
       d. Use output as input for next task

4. For each task (e.g., "text"):
   a. TaskRegistry.get("text") → TEXT_TASK
   b. DisplayManager.banner() → show task info
   c. Check for saved progress → offer resume
   d. If fresh: build_skeleton(seed=42)
      └─> core/skeleton.py creates 3240 rows
          └─> Perfect grouping: Theme→Object→Emotion→Sentiment→Cycle
   e. _run_batched() processes in TEXT_BATCH_SIZE=30 batches
      └─> Creates BaseAgent(TEXT_TASK)
      └─> For each batch of 30 rows:
          i.  BaseAgent.generate(batch)
              ├─ Phase 1: _phase_full() — batch API call
              │   └─> APIClient.call() → NVIDIA API
              │   └─> JSONParser.parse_batch() → List[Dict]
              │   └─> Fill results
              ├─ Phase 2: _phase_retry() — retry gaps (if any)
              ├─ Phase 3: _phase_micro() — 5-row batches (if gaps remain)
              ├─ Phase 4: _phase_single() — row-by-row (if still gaps)
              └─ Phase 5: _phase_fallback() — rule-based (final fallback)
          ii. ProgressManager.save() — persist to disk
   f. _save_final() → output CSV

5. Final dataset saved to generated_datasets/
```

### Single Task Execution (`python main.py run text`)

```
1. main() → cmd_run(["text"])
2. DatasetPipeline.run_task("text")
   └─> Same flow as step 4 above, but single task only
```

### Validation (`python main.py validate dataset.csv`)

```
1. main() → cmd_validate(["dataset.csv"])
2. pd.read_csv("dataset.csv")
3. validate_dataset(df)
   ├─ Check columns exist
   ├─ Check row count == TOTAL_ROWS
   ├─ Check all distributions match EXPECTED
   ├─ Check sentiment↔trust mapping
   ├─ Check forbidden combos
   ├─ Check per-object joint distribution
   ├─ Check theme×sentiment cross-tab
   ├─ Check theme×emotion cross-tab
   └─ Check text quality (no brands, no dupes, no empty)
4. print_full_report(df) — display results
```

---

## Module Responsibilities

### `main.py` — CLI Entry Point
- Parse command-line arguments
- Route to appropriate handlers
- Display help and available commands
- **Single Responsibility:** User interface

### `config.py` — Configuration
- Store all constants and API credentials
- Define model profiles and thinking modes
- Define dataset structure (themes, objects, distributions)
- **Single Responsibility:** Configuration data

### `utils.py` — HTTP Utilities
- Create retry-enabled requests session
- **Single Responsibility:** HTTP connection resilience

### `utils_verbose.py` — Debugging Utilities
- Thread-safe verbose mode control
- Debug output formatting
- Timing utilities
- **Single Responsibility:** Debug logging infrastructure

### `core/client.py` — API Client
- Unified interface for Chat and Responses APIs
- Handle streaming responses
- Extract reasoning/thinking content
- Log token usage
- **Single Responsibility:** External API communication

### `core/parser.py` — JSON Parser
- 5 parsing strategies with fallbacks
- Handle malformed JSON, markdown code blocks
- Extract structured data from LLM responses
- **Single Responsibility:** Parse LLM output

### `core/skeleton.py` — Skeleton Builder
- Build perfectly grouped DataFrame
- Create shuffled auxiliary columns
- Verify skeleton integrity
- **Single Responsibility:** Generate base dataset structure

### `core/validator.py` — Validator
- Validate dataset integrity
- Check distributions match expected
- Detect brand names and duplicates
- **Single Responsibility:** Quality assurance

### `agents/base_agent.py` — Generation Engine
- 5-phase generation with fallback
- Deduplication tracking
- API call orchestration
- **Single Responsibility:** Content generation logic

### `agents/task_config.py` — Task Configuration
- TaskConfig dataclass definition
- TaskRegistry for plugin management
- **Single Responsibility:** Task definition and registration

### `agents/tasks/*.py` — Task Definitions
- Each task defines its prompts and fallback
- Register with TaskRegistry
- **Single Responsibility:** Task-specific prompt builders

### `pipeline/orchestrator.py` — Pipeline Orchestrator
- Coordinate skeleton building and task execution
- Handle progress saving/resuming
- Manage batch processing
- **Single Responsibility:** Pipeline coordination

### `pipeline/progress.py` — Progress Manager
- Save/load progress state
- Cleanup on completion
- **Single Responsibility:** Progress persistence

### `pipeline/thread_safe_progress.py` — Thread-Safe Progress
- Wrapper for thread-safe progress writes
- Background writer thread
- **Single Responsibility:** Thread-safe progress I/O

### `pipeline/threading.py` — Thread Pool
- Execute batches in parallel
- Rate limiting
- Shared deduplication across threads
- **Single Responsibility:** Parallel execution

### `pipeline/display.py` — Display Manager
- Rich terminal output
- Progress bars and tables
- Fallback to basic print
- **Single Responsibility:** User interface display

---

## Internal API Contracts

### Between Pipeline and Agents
```python
# pipeline/orchestrator.py → agents/base_agent.py
agent = BaseAgent(task: TaskConfig, verbose: bool)
result: List[Dict] = agent.generate(rows: List[Dict], batch_label: str)

# agents/base_agent.py → agents/task_config.py
task = TaskRegistry.get(name: str) → Optional[TaskConfig]
task.batch_prompt_builder(rows: List[Dict]) → str
task.single_prompt_builder(row: Dict, variation: int) → str
```

### Between Agents and Core
```python
# agents/base_agent.py → core/client.py
client = APIClient(verbose: bool)
raw_response: Optional[str] = client.call(
    prompt: str,
    system: str = None,
    temperature: float = None,
    log_label: str = None,
    extra_body: Dict = None,
    api_type: str = None
)

# agents/base_agent.py → core/parser.py
parser = JSONParser(verbose: bool)
items: List[Dict] = parser.parse_batch(
    raw: str,
    primary_key: str,
    all_keys: List[str]
)
```

### Between Pipeline and Core
```python
# pipeline/orchestrator.py → core/skeleton.py
df: pd.DataFrame = build_skeleton(seed: int) → pd.DataFrame

# pipeline/orchestrator.py → core/validator.py
is_valid: bool
errors: List[str] = validate_dataset(df: pd.DataFrame)

# pipeline/orchestrator.py → core/validator.py
print_full_report(df: pd.DataFrame)
```

### Between Pipeline and Pipeline
```python
# pipeline/orchestrator.py → pipeline/progress.py
progress_mgr = ProgressManager(task_name: str)
progress_mgr.save(df, completed_batches, total_batches, primary_column, min_length)
progress: Optional[Dict] = progress_mgr.load()
progress_mgr.cleanup()

# pipeline/orchestrator.py → pipeline/display.py
display = DisplayManager(verbose: bool)
display.banner(title, subtitle, data)
display.progress(current, total, description)
```

---

## External Dependencies Map

| Library | Version | Why Used | What For | Replacement? |
|---------|---------|----------|----------|--------------|
| `openai` | >=2.24.0 | API client SDK | NVIDIA OpenAI-compatible API calls | Could use raw `requests` |
| `pandas` | >=3.0.0 | Data manipulation | DataFrame operations for datasets | Could use `polars` or `numpy` |
| `rich` | >=14.3.0 | Terminal UI | Beautiful progress bars and tables | Could use `blessed` or basic `print` |
| `pytest` | >=9.0.0 | Testing | Unit and integration tests | Could use `unittest` or `hypothesis` |
| `requests` | >=2.32.0 | HTTP client | Retry session in utils.py | Could use `httpx` |
| `urllib3` | >=2.6.0 | HTTP utilities | Retry strategy configuration | Part of `requests` |
| `python-dotenv` | - | Env vars | Load NVIDIA_API_KEY from .env | Could use `os.environ` directly |

---

## Key Design Decisions

### 1. 5-Phase Generation Strategy
**Why:** LLM API calls are inherently unreliable. Batch processing at scale needs fallbacks.

**Trade-offs:**
- ✅ Resilience: Handles partial failures gracefully
- ✅ Efficiency: Starts with large batches, falls back to smaller
- ❌ Complexity: More code paths to maintain

### 2. Perfect Grouping in Skeleton
**Why:** Machine learning requires controlled distribution balance.

**Trade-offs:**
- ✅ ML Training: Balanced classes prevent bias
- ✅ Reproducibility: Seed-based generation is deterministic
- ❌ Flexibility: Cannot easily change distribution without regenerating

### 3. Progress Save/Resume
**Why:** Generating 3000+ rows takes hours. Users need to resume after interruption.

**Trade-offs:**
- ✅ Reliability: Survive crashes and restarts
- ✅ User Experience: No lost work
- ❌ Complexity: State management code

### 4. Thread-Safe Batch Processing
**Why:** API rate limits allow concurrent requests. Parallelization speeds up generation.

**Trade-offs:**
- ✅ Speed: 12x faster with 12 workers
- ✅ Efficiency: Better API utilization
- ❌ Complexity: Thread safety, rate limiting, deduplication coordination

### 5. Task Registry Pattern
**Why:** Easy to add new tasks without modifying core code.

**Trade-offs:**
- ✅ Extensibility: Add task by creating one file
- ✅ Decoupling: Tasks are independent
- ❌ Discovery: Harder to find where things are defined