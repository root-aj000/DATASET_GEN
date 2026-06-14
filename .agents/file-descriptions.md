# Complete File Descriptions

## Root Level Files

---

## `main.py`

**Purpose:** Main CLI entry point providing commands for skeleton building, task execution, validation, and pipeline orchestration.

**Role in Architecture:** Acts as the user-facing interface. Parses command-line arguments and delegates to appropriate handlers in `pipeline/orchestrator.py` and `core/` modules.

**Dependencies:**
- External: `sys`, `os`, `argparse`, `datetime`, `pathlib`
- Internal: `config`, `core.skeleton`, `core.validator`, `pipeline.orchestrator`, `agents.tasks`, `utils_verbose`

**Depended by:** CLI invocation only

**Total `def` count in this file:** 17

**Key Contents:**
- `find_csv(csv_input)` — Find CSV file by name or path
- `get_available_csvs()` — List available CSV files in output directory
- `show_available_csvs()` — Display available CSVs interactively
- `select_csv_interactive()` — Interactive CSV selection
- `get_latest_dataset()` — Get most recent dataset
- `is_verbose()` — Check verbose mode
- `main()` — Main entry point
- `cmd_run(args)` — Handle `run` command
- `cmd_generate(args)` — Handle `generate` command
- `cmd_skeleton(args)` — Handle `skeleton` command
- `cmd_validate(args)` — Handle `validate` command
- `cmd_status(args)` — Handle `status` command
- `cmd_clean(args)` — Handle `clean` command
- `cmd_tasks(args)` — Handle `tasks` command
- `cmd_list(args)` — Handle `list` command
- `show_help(args)` — Display help message

**Side Effects:** File I/O (reads CSVs, writes progress files), prints to stdout

**Error Handling:** Graceful exit with error messages, returns 1 on failure

---

## `config.py`

**Purpose:** Central configuration file containing API keys, endpoints, model profiles, and all constants for dataset generation.

**Role in Architecture:** Single source of truth for all configuration. Imported by virtually every module.

**Dependencies:**
- External: `os`, `dotenv`
- Internal: None (standalone config)

**Depended by:** All modules import from this

**Total `def` count in this file:** 0 (data-only module)

**Key Contents:**
- `NVIDIA_API_KEY` — API authentication key
- `BASE_URL`, `INVOKE_URL`, `RESPONSES_URL` — API endpoints
- `MODEL_PROFILES` — Dictionary of model configurations (temperature, max_tokens, etc.)
- `THINKING_CONFIGS` — Thinking/reasoning mode configurations
- `THEME_ORDER`, `EMOTION_ORDER`, `SENTIMENT_ORDER` — Ordering constants
- `THEME_OBJECTS` — Mapping of themes to objects
- `EXPECTED` — Expected distribution counts
- `PER_OBJECT_DISTRIBUTION` — Emotion/sentiment distribution per object
- `OUTPUT_DIR`, `TOTAL_ROWS`, `BASE_UNIT`, `NUM_CYCLES` — Dataset parameters

**Side Effects:** Reads environment variables, raises ValueError if NVIDIA_API_KEY missing

**Error Handling:** `ValueError` if required env vars not set

---

## `utils.py`

**Purpose:** HTTP utility providing retry-enabled session for API calls.

**Role in Architecture:** Helper module used by `core/client.py` for making resilient HTTP requests.

**Dependencies:**
- External: `requests`, `requests.adapters.HTTPAdapter`, `urllib3.util.retry`

**Depended by:** `core/client.py`

**Total `def` count in this file:** 1

**Key Contents:**
- `get_retry_session()` — Creates requests.Session with retry strategy

**Side Effects:** None (pure utility function)

**Error Handling:** Retry logic handles transient failures

---

## `utils_verbose.py`

**Purpose:** Centralized verbose debugging utilities with thread-safe global state.

**Role in Architecture:** Provides consistent debug logging across all project modules.

**Dependencies:**
- External: `os`, `sys`, `time`, `threading`, `datetime`, `functools`, `typing`

**Depended by:** `core/client.py`, `pipeline/orchestrator.py`, `pipeline/threading.py`

**Total `def` count in this file:** 10

**Key Contents:**
- `set_verbose(enabled)` — Set verbose mode globally (thread-safe)
- `is_verbose()` — Check if verbose is enabled (checks env var first)
- `enable_verbose()` — Enable verbose mode
- `disable_verbose()` — Disable verbose mode
- `get_timestamp()` — Get current timestamp string
- `get_thread_id()` — Get short thread ID
- `getCallerInfo(depth)` — Get caller info (filename, line, function)
- `debug(msg, depth)` — Print debug message with caller info
- `debug_input(value, name, depth)` — Debug print input parameter
- `debug_output(value, name, depth)` — Debug print output result
- `debug_timing(label, depth)` — Context manager for timing
- `DebugTimer` class — Context manager for timing blocks
- `VerboseContext` class — Context manager for verbose blocks

**Side Effects:** Prints to stdout when verbose enabled

**Error Handling:** Gracefully handles missing frame info

---

## `fix_csv.py`

**Purpose:** Utility script to fix CSV formatting issues.

**Role in Architecture:** Standalone utility, not part of main pipeline.

**Dependencies:**
- External: `pandas`, `re`

**Depended by:** None (standalone script)

**Total `def` count in this file:** 0 (script only)

**Side Effects:** Reads and writes CSV files

---

## `agents/__init__.py`

**Purpose:** Package init exporting main public API.

**Role in Architecture:** Provides clean import interface for agents package.

**Dependencies:**
- Internal: `agents.base_agent.BaseAgent`, `agents.task_config.TaskConfig`, `agents.task_config.TaskRegistry`, `agents.tasks`

**Depended by:** `pipeline/orchestrator.py`, `main.py`

**Total `def` count in this file:** 0

---

## `agents/base_agent.py`

**Purpose:** Generic 5-phase generation engine that works with ANY TaskConfig.

**Role in Architecture:** Core generation engine. Executes the 5-phase fallback strategy for any task.

**Dependencies:**
- External: `os`, `time`, `typing`
- Internal: `config`, `core.client.APIClient`, `core.parser.JSONParser`, `agents.task_config.TaskConfig`

**Depended by:** `pipeline/orchestrator.py`, `pipeline/threading.py`

**Total `def` count in this file:** ~35

**Key Contents:**
- `BaseAgent.__init__(task, verbose)` — Initialize with task config
- `BaseAgent.generate(rows, batch_label)` — Main entry point (5 phases)
- `BaseAgent._phase_full()` — Phase 1: Full batch API call
- `BaseAgent._phase_retry()` — Phase 2: Retry gaps
- `BaseAgent._phase_micro()` — Phase 3: Micro-batches (5 rows)
- `BaseAgent._phase_single()` — Phase 4: Single generation with variations
- `BaseAgent._phase_fallback()` — Phase 5: Rule-based fallback
- `BaseAgent._call_batch()` — Batch API call with retries
- `BaseAgent._single_generate()` — Single row generation
- `BaseAgent._find_gaps()` — Find unfilled rows
- `BaseAgent._fill()` — Fill results from parsed items
- `BaseAgent._is_valid()` — Validate generated values
- `BaseAgent._apply_values()` — Apply values to row
- `BaseAgent._count_filled()` — Count filled rows
- `BaseAgent._log()` — Logging helper
- `BaseAgent.load_existing_values()` — Load values for deduplication

**Side Effects:** API calls, file I/O (logging), state mutations

**Error Handling:** Retries with exponential backoff, phase fallback on failure

---

## `agents/task_config.py`

**Purpose:** TaskConfig dataclass and TaskRegistry for task management.

**Role in Architecture:** Defines what each generation task produces and how.

**Dependencies:**
- External: `dataclasses`, `typing`

**Depended by:** All task files, `pipeline/orchestrator.py`, `agents/base_agent.py`

**Total `def` count in this file:** 5

**Key Contents:**
- `TaskConfig` dataclass — Configuration for a single task
- `TaskConfig.__post_init__()` — Validate and set defaults
- `TaskConfig.get_system_prompt_single()` — Get single-phase system prompt
- `TaskRegistry` class — Registry of all tasks
- `TaskRegistry.register(task)` — Register a task
- `TaskRegistry.get(name)` — Get task by name
- `TaskRegistry.list_tasks()` — List all task names
- `TaskRegistry.all()` — Get all tasks

**Side Effects:** TaskRegistry maintains global state

---

## `agents/tasks/__init__.py`

**Purpose:** Import and register all task configurations.

**Role in Architecture:** Central task registration point.

**Dependencies:**
- Internal: All task modules, `TaskRegistry`

**Depended by:** `agents/__init__.py`

**Total `def` count in this file:** 0

---

## `agents/tasks/text_task.py`

**Purpose:** Text generation task — fills "text" and "keywords" columns.

**Role in Architecture:** One of the core generation tasks.

**Dependencies:**
- Internal: `agents.task_config.TaskConfig`

**Depended by:** `agents/tasks/__init__.py`

**Total `def` count in this file:** 3

**Key Contents:**
- `build_batch_prompt(rows)` — Build batch prompt for text generation
- `build_single_prompt(row, variation)` — Build single prompt with angle variation
- `build_fallback(row)` — Rule-based fallback using emotion/sentiment templates
- `TEXT_TASK` — TaskConfig instance

**Side Effects:** None (pure prompt builders)

---

## `agents/tasks/img_desc_task.py`

**Purpose:** Image description task — fills "img_desc1" column.

**Role in Architecture:** One of the core generation tasks.

**Dependencies:**
- Internal: `agents.task_config.TaskConfig`

**Depended by:** `agents/tasks/__init__.py`

**Total `def` count in this file:** 3

**Key Contents:**
- `build_batch_prompt(rows)` — Build batch prompt for image descriptions
- `build_single_prompt(row, variation)` — Build single prompt with angle variation
- `build_fallback(row)` — Fallback (pass-through)
- `IMG_DESC_TASK` — TaskConfig instance

**Side Effects:** None

---

## `agents/tasks/cta_task.py`

**Purpose:** CTA task — fills "monetary_mention" and "call_to_action" columns.

**Role in Architecture:** One of the core generation tasks.

**Dependencies:**
- Internal: `agents.task_config.TaskConfig`

**Depended by:** `agents/tasks/__init__.py`

**Total `def` count in this file:** 3

**Key Contents:**
- `build_batch_prompt(rows)` — Build batch prompt for CTA generation
- `build_single_prompt(row, variation)` — Build single prompt with angle variation
- `build_fallback(row)` — Fallback (pass-through)
- `CTA_TASK` — TaskConfig instance

**Side Effects:** None

---

## `agents/tasks/audience_task.py`

**Purpose:** Audience task — fills "target_audience" column.

**Role in Architecture:** One of the core generation tasks.

**Dependencies:**
- Internal: `agents.task_config.TaskConfig`

**Depended by:** `agents/tasks/__init__.py`

**Total `def` count in this file:** 3

**Key Contents:**
- `build_batch_prompt(rows)` — Build batch prompt with allowed audiences
- `build_single_prompt(row)` — Build single classification prompt
- `build_fallback(row)` — Theme-based fallback mapping
- `AUDIENCE_TASK` — TaskConfig instance
- `ALLOWED_AUDIENCES` — Predefined category list

**Side Effects:** None

---

## `agents/tasks/headline_task.py`

**Purpose:** Example/template task for headline generation.

**Role in Architecture:** Template for adding new tasks (mostly pass-through).

**Dependencies:**
- Internal: `agents.task_config.TaskConfig`

**Depended by:** `agents/tasks/__init__.py`

**Total `def` count in this file:** 3

**Key Contents:**
- `build_batch_prompt(rows)` — Pass-through
- `build_single_prompt(row, variation)` — Pass-through
- `build_fallback(row)` — Pass-through
- `HEADLINE_TASK` — TaskConfig instance

**Side Effects:** None

---

## `agents/tasks/prompt_gen.py`

**Purpose:** Image generation prompt task — fills "prompt" column.

**Role in Architecture:** One of the core generation tasks.

**Dependencies:**
- Internal: `agents.task_config.TaskConfig`

**Depended by:** `agents/tasks/__init__.py`

**Total `def` count in this file:** 3

**Key Contents:**
- `build_batch_prompt(rows)` — Build prompt using img_desc and color
- `build_single_prompt(row, variation)` — Build single prompt
- `build_fallback(row)` — Simple fallback using img_desc and color
- `PROMPT_TASK` — TaskConfig instance

**Side Effects:** None

---

## `core/__init__.py`

**Purpose:** Package init exporting core infrastructure.

**Dependencies:**
- Internal: `core.client`, `core.parser`, `core.skeleton`, `core.validator`

**Depended by:** `pipeline/orchestrator.py`

**Total `def` count in this file:** 0

---

## `core/client.py`

**Purpose:** Unified API client supporting Chat Completions and Responses APIs.

**Role in Architecture:** Single interface for all API calls. Handles streaming, thinking modes, retries.

**Dependencies:**
- External: `os`, `json`, `time`, `typing`, `openai` (optional)
- Internal: `config`, `utils_verbose`, `utils`

**Depended by:** `agents/base_agent.py`

**Total `def` count in this file:** ~25

**Key Contents:**
- `APIClient.__init__(verbose)` — Initialize with API mode
- `APIClient.call(prompt, system, temperature, log_label, extra_body, api_type)` — Main entry point
- `APIClient._call_chat_api()` — Route to chat API
- `APIClient._call_responses_api()` — Route to responses API
- `APIClient._call_chat_sdk()` — Chat via OpenAI SDK
- `APIClient._call_chat_raw()` — Chat via raw requests
- `APIClient._call_responses_sdk()` — Responses via OpenAI SDK
- `APIClient._call_responses_raw()` — Responses via raw requests
- `APIClient._handle_chat_stream_sdk()` — Handle chat streaming
- `APIClient._handle_responses_stream_sdk()` — Handle responses streaming
- `APIClient._log()` — Logging helper
- `APIClient._log_usage()` — Log token usage
- `APIClient._log_reasoning()` — Log reasoning content
- `APIClient._log_usage_obj()` — Log usage from chunk

**Side Effects:** API calls, file I/O (logging), state mutations

**Error Handling:** Returns None on failure, tries fallback API

---

## `core/parser.py`

**Purpose:** JSON parser with 5 fallback strategies.

**Role in Architecture:** Parses LLM JSON output into structured data.

**Dependencies:**
- External: `re`, `json`, `typing`

**Depended by:** `agents/base_agent.py`

**Total `def` count in this file:** 12

**Key Contents:**
- `JSONParser.__init__(verbose)` — Initialize
- `JSONParser._log()` — Logging helper
- `JSONParser.parse_batch(raw, primary_key, all_keys)` — Parse batch JSON
- `JSONParser._p1_direct()` — Strategy 1: Direct JSON parse
- `JSONParser._p2_clean()` — Strategy 2: Clean markdown then parse
- `JSONParser._p3_fix()` — Strategy 3: Fix common JSON errors
- `JSONParser._p4_line()` — Strategy 4: Parse individual JSON objects
- `JSONParser._p5_regex()` — Strategy 5: Regex extraction
- `JSONParser.parse_single(raw, keys, min_length)` — Parse single object
- `JSONParser._extract_from_text()` — Extract JSON from mixed text
- `JSONParser._fix_colons()` — Fix colons in values
- `JSONParser.clean_text()` — Clean text for parsing

**Side Effects:** None (pure parsing)

**Error Handling:** Returns empty list/dict on parse failure

---

## `core/skeleton.py`

**Purpose:** Builds perfectly grouped skeleton with guaranteed distributions.

**Role in Architecture:** Creates the base dataset structure before generation.

**Dependencies:**
- External: `random`, `pandas`, `collections.Counter`, `typing`
- Internal: `config`

**Depended by:** `pipeline/orchestrator.py`, `tests/`

**Total `def` count in this file:** 10

**Key Contents:**
- `_build_object_block_template()` — Build sorted emotion/sentiment pairs
- `_build_all_core_rows()` — Build all core rows in proper order
- `_build_pool(items)` — Build shuffled pool from count dict
- `_build_triple_pool()` — Build High/Medium/Low pool
- `_build_audience_pool()` — Build audience pool
- `build_skeleton(seed)` — Main entry point
- `verify_skeleton(df)` — Verify skeleton integrity
- `_verify_grouping(df)` — Verify perfect grouping
- `_chk(df, col, expected, errors)` — Check column distribution
- `print_skeleton_summary(df)` — Print summary

**Side Effects:** Random state changes (seeded)

**Error Handling:** Assertions for distribution verification

---

## `core/validator.py`

**Purpose:** Validates dataset integrity and distributions.

**Role in Architecture:** Quality assurance for generated datasets.

**Dependencies:**
- External: `pandas`, `collections.Counter`, `typing`
- Internal: `config`

**Depended by:** `pipeline/orchestrator.py`, `main.py`

**Total `def` count in this file:** 5

**Key Contents:**
- `validate_dataset(df)` — Full validation
- `_chk(df, col, expected, errors)` — Check column distribution
- `print_full_report(df)` — Print comprehensive report
- `validate_columns_exist(df, columns)` — Check required columns
- `validate_column_filled(df, column)` — Check column fill rate

**Side Effects:** Prints validation report

**Error Handling:** Returns errors list, never raises

---

## `pipeline/__init__.py`

**Purpose:** Package init exporting pipeline components.

**Dependencies:**
- Internal: `pipeline.orchestrator`, `pipeline.progress`, `pipeline.display`

**Depended by:** `main.py`

**Total `def` count in this file:** 0

---

## `pipeline/orchestrator.py`

**Purpose:** Unified pipeline orchestrating skeleton building, task execution, and saving.

**Role in Architecture:** Main coordinator tying all components together.

**Dependencies:**
- External: `os`, `time`, `pandas`, `datetime`, `typing`
- Internal: `config`, `core.skeleton`, `core.validator`, `agents.base_agent`, `agents.task_config`, `pipeline.progress`, `utils_verbose`

**Depended by:** `main.py`

**Total `def` count in this file:** ~20

**Key Contents:**
- `DatasetPipeline.__init__(verbose)` — Initialize
- `DatasetPipeline.run_task(task_name, input_csv, seed, force_restart)` — Run single task
- `DatasetPipeline.run_tasks(task_names, seed, force_restart)` — Run multiple tasks
- `DatasetPipeline._fresh_task()` — Run from scratch
- `DatasetPipeline._resume_task()` — Resume from saved progress
- `DatasetPipeline._run_batched()` — Run in batches
- `DatasetPipeline._save_final()` — Save final result
- `DatasetPipeline._is_task_complete()` — Check completion
- `DatasetPipeline._count_filled()` — Count filled rows
- `DatasetPipeline._is_row_filled()` — Check row filled
- `DatasetPipeline._banner()` — Display banner

**Side Effects:** File I/O, API calls, progress saving

**Error Handling:** Returns empty DataFrame on failure

---

## `pipeline/progress.py`

**Purpose:** Manages progress save/load/resume functionality.

**Role in Architecture:** Enables resuming long-running tasks.

**Dependencies:**
- External: `os`, `json`, `pandas`, `datetime`, `typing`
- Internal: `config`

**Depended by:** `pipeline/orchestrator.py`

**Total `def` count in this file:** 6

**Key Contents:**
- `ProgressManager.__init__(task_name)` — Initialize with task name
- `ProgressManager.save(df, completed_batches, total_batches, primary_column, min_length)` — Save progress
- `ProgressManager.load()` — Load saved progress
- `ProgressManager.load_dataframe()` — Load progress DataFrame
- `ProgressManager.cleanup()` — Remove progress files
- `ProgressManager.display_progress(progress)` — Display progress info

**Side Effects:** File I/O (JSON and CSV)

**Error Handling:** Returns None for missing/corrupted files

---

## `pipeline/thread_safe_progress.py`

**Purpose:** Thread-safe wrapper around ProgressManager.

**Role in Architecture:** Enables thread-safe progress saving in parallel execution.

**Dependencies:**
- External: `queue`, `threading`, `time`, `typing`, `pandas`
- Internal: `pipeline.progress`

**Depended by:** `pipeline/threading.py`

**Total `def` count in this file:** 5

**Key Contents:**
- `ThreadSafeProgressManager.__init__(progress_mgr, task_name)` — Start writer thread
- `ThreadSafeProgressManager.save_async()` — Queue save operation
- `ThreadSafeProgressManager._writer_loop()` — Dedicated writer thread
- `ThreadSafeProgressManager._do_save()` — Perform actual save
- `ThreadSafeProgressManager.stop()` — Stop writer thread

**Side Effects:** File I/O from background thread

**Error Handling:** Catches and logs write errors

---

## `pipeline/threading.py`

**Purpose:** Thread pool executor for parallel batch processing.

**Role in Architecture:** Enables parallel API calls with rate limiting.

**Dependencies:**
- External: `threading`, `time`, `concurrent.futures`, `dataclasses`, `typing`
- Internal: `agents.task_config`, `agents.base_agent`, `utils_verbose`

**Depended by:** `pipeline/orchestrator.py`

**Total `def` count in this file:** ~15

**Key Contents:**
- `Batch` dataclass — Immutable batch container
- `BatchResult` dataclass — Batch processing result
- `SharedDeduplicationSet` class — Thread-safe deduplication
- `RateLimiter` class — Token bucket rate limiter
- `ResultCollector` class — Collects results from threads
- `ThreadPoolBatchProcessor` class — Main thread pool executor
- `SharedDeduplicationSet.try_add()` — Try add value
- `SharedDeduplicationSet.contains()` — Check value
- `SharedDeduplicationSet.size()` — Get set size
- `RateLimiter.acquire()` — Acquire rate limit token
- `ResultCollector.add_result()` — Add batch result
- `ResultCollector.get_results()` — Get all results
- `ResultCollector.get_errors()` — Get all errors
- `ThreadPoolBatchProcessor.__init__()` — Initialize pool
- `ThreadPoolBatchProcessor.process_batches()` — Process all batches
- `ThreadPoolBatchProcessor._process_single()` — Process single batch
- `ThreadPoolBatchProcessor._worker()` — Worker thread function

**Side Effects:** Thread creation, API calls, file I/O

**Error Handling:** Retry logic, error collection

---

## `pipeline/display.py`

**Purpose:** Rich CLI display manager for beautiful terminal output.

**Role in Architecture:** Provides visual feedback during pipeline execution.

**Dependencies:**
- External: `os`, `time`, `typing`, `datetime`, `rich` (optional)

**Depended by:** `pipeline/orchestrator.py`

**Total `def` count in this file:** ~40

**Key Contents:**
- `SpeedColumn` class — Custom progress column
- `DisplayManager` class — Main display manager
- `display()` — Module-level display function
- `DisplayManager.banner()` — Display fancy banner
- `DisplayManager.progress()` — Display progress bar
- `DisplayManager.table()` — Display data table
- `DisplayManager.info()` — Display info message
- `DisplayManager.success()` — Display success message
- `DisplayManager.warning()` — Display warning
- `DisplayManager.error()` — Display error
- `DisplayManager.update_progress()` — Update progress display
- `DisplayManager.start_group()` — Start progress group
- `DisplayManager.end_group()` — End progress group
- `DisplayManager.clear()` — Clear display
- `DisplayManager.rule()` — Display horizontal rule

**Side Effects:** Terminal output

**Error Handling:** Falls back to basic print if rich unavailable

---

## `tests/__init__.py`

**Purpose:** Empty test package init.

**Total `def` count in this file:** 0

---

## `tests/conftest.py`

**Purpose:** Pytest configuration and fixtures.

**Role in Architecture:** Provides reusable test fixtures.

**Dependencies:**
- External: `os`, `sys`, `pytest`, `pandas`, `unittest.mock`

**Depended by:** All test files

**Total `def` count in this file:** 10 (fixtures)

**Key Contents:**
- `test_config` fixture — Test configuration
- `sample_skeleton_data` fixture — Sample skeleton DataFrame
- `sample_filled_data` fixture — Sample filled DataFrame
- `mock_api_response` fixture — Mock API response
- `temp_output_dir` fixture — Temporary output directory
- `mock_task_registry` fixture — Mock task registry
- `reset_config` fixture — Reset config between tests
- `json_test_cases` fixture — JSON parsing test cases
- `skeleton_test_params` fixture — Skeleton test parameters
- `validator_test_data` fixture — Validator test data

---

## `tests/run_tests.py`

**Purpose:** Test runner script with multiple run modes.

**Dependencies:**
- External: `os`, `sys`, `argparse`, `subprocess`, `pathlib`

**Depended by:** CLI invocation

**Total `def` count in this file:** 7

**Key Contents:**
- `get_project_root()` — Get project root
- `run_pytest(args)` — Run pytest
- `run_quick_tests()` — Run quick tests
- `run_core_tests()` — Run core tests only
- `run_with_coverage()` — Run with coverage
- `run_specific_test(test_file)` — Run specific test file
- `show_help()` — Show help
- `main()` — Main entry point

---

## Test Files (12 files)

Each test file follows pattern `test_<module>.py` and contains unit tests for that module:

| File | Module Tested | Key Classes |
|------|---------------|-------------|
| `test_base_agent.py` | `agents/base_agent.py` | TestBaseAgentInit, TestBaseAgentGenerate, TestBaseAgentPhases, etc. |
| `test_client.py` | `core/client.py` | TestAPIClientInit, TestAPIClientCall, TestAPIClientChatAPI, etc. |
| `test_integration.py` | Multiple modules | TestSkeletonValidation, TestDistributionIntegrity, etc. |
| `test_orchestrator.py` | `pipeline/orchestrator.py` | TestDatasetPipelineInit, TestDatasetPipelineRunTask, etc. |
| `test_parser.py` | `core/parser.py` | TestJSONParserInit, TestJSONParserParseBatch, etc. |
| `test_progress.py` | `pipeline/progress.py` | TestProgressManagerInit, TestProgressManagerSave, etc. |
| `test_skeleton.py` | `core/skeleton.py` | TestObjectBlockTemplate, TestBuildCoreRows, etc. |
| `test_task_config.py` | `agents/task_config.py` | TestTaskConfigInit, TestTaskConfigValidation, etc. |
| `test_validator.py` | `core/validator.py` | TestValidateColumns, TestValidateDataset, etc. |

---

## Configuration Files

---

## `pyproject.toml`

**Purpose:** Project configuration and dependency specification.

**Key Sections:**
- `[project]` — Name, version, description, Python version, dependencies
- `[project.optional-dependencies]` — Dev dependencies
- `[project.scripts]` — CLI entry points
- `[build-system]` — Build backend configuration
- `[tool.pytest.ini_options]` — Pytest configuration
- `[tool.setuptools]` — Package configuration
- `[tool.ruff]` — Linter configuration

---

## `docker-compose.yaml`

**Purpose:** Qdrant vector database service configuration.

**Key Contents:**
- Qdrant service definition with REST and gRPC ports
- Volume mounting for persistence
- Ulimits configuration

---

## `readme.md`

**Purpose:** User-facing project documentation.

---

