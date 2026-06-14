# Project Blueprint — DATASET_GEN

## What This Tool Does

**DATASET_GEN** is an AI-powered dataset generation pipeline that creates synthetic advertising datasets with perfectly balanced distributions. It uses NVIDIA's API (via OpenAI-compatible endpoints) to generate marketing content including ad copy, image descriptions, call-to-action phrases, and audience classifications.

The tool implements a **5-phase generation strategy** with automatic fallback:
1. **Full batch API call** — Attempt to generate all rows at once
2. **Retry gaps** — Retry failed rows
3. **Micro-batches** — Process remaining gaps in small batches (5 rows)
4. **Single generation** — Process row-by-row with variations
5. **Rule-based fallback** — Use template-based generation for any remaining unfilled rows

**Key Features:**
- Perfectly grouped skeleton generation (Theme → Object → Emotion → Sentiment → Cycle)
- Mathematically guaranteed distributions
- Progress saving/resuming for long-running tasks
- Thread-safe batch processing with rate limiting
- Multi-task pipeline orchestration
- Comprehensive validation

**Who Uses It:**
- Data scientists building training datasets
- ML engineers requiring synthetic advertising data
- Researchers needing controlled distribution datasets

**How It's Used:**
```bash
# Build skeleton only
python main.py skeleton

# Run single task
python main.py run text
python main.py run img_desc
python main.py run cta
python main.py run audience

# Run task on existing CSV
python main.py run audience dataset.csv

# Full pipeline (all tasks in sequence)
python main.py generate

# Full pipeline, ignore saved progress
python main.py generate --fresh

# Validate a dataset
python main.py validate dataset.csv

# Show progress status
python main.py status

# Clean progress files
python main.py clean
```

---

## Tech Stack

- **Python version:** 3.10+
- **Package manager:** pip (via pyproject.toml)
- **Key libraries:**
  - `openai>=2.24.0` — API client (NVIDIA OpenAI-compatible)
  - `pandas>=3.0.0` — DataFrame operations
  - `rich>=14.3.0` — Terminal display/UI
  - `pytest>=9.0.0` — Testing framework
  - `urllib3>=2.6.0` — HTTP utilities
  - `requests>=2.32.0` — HTTP client

---

## How to Install & Run

### Installation
```bash
# Clone repository
git clone https://github.com/root-aj000/DATASET_GEN.git
cd DATASET_GEN

# Install dependencies
pip install -e .

# Or install from pyproject.toml directly
pip install -r <(grep -A999 'dependencies' pyproject.toml | grep -v '^\s*\[project' | grep -v '^dependencies' | grep -v '^\s*#' | tr -d ',"')
```

### Environment Setup
```bash
# Set NVIDIA API key (required)
export NVIDIA_API_KEY="your-api-key-here"

# Optional: Enable verbose debugging
export VERBOSE=true
```

### Running Tests
```bash
# Run all tests
python -m pytest tests/

# Run with verbose output
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=. --cov-report=html

# Run core tests only
python tests/run_tests.py --core-only

# Run quick tests (skip slow integration tests)
python tests/run_tests.py --quick
```

### Entry Points
- `main.py` — Main CLI entry point
- `python main.py <command>` — Run commands

---

## Project Structure

```
DATASET_GEN/
├── .agents/                          # ← THIS BLUEPRINT DIRECTORY
│   ├── README.md                     # This file
│   ├── file-descriptions.md          # Detailed file-by-file documentation
│   ├── architecture.md               # System architecture & data flow
│   ├── functions.md                  # Complete function registry (CRITICAL)
│   ├── classes.md                    # Complete class registry
│   ├── conventions.md                # Coding conventions & patterns
│   ├── config-and-deps.md            # Dependencies & configuration
│   ├── data-models.md                # Data structures & formats
│   ├── testing.md                    # Testing blueprint
│   ├── rebuild-guide.md              # Step-by-step rebuild instructions
│   ├── call-graph.md                 # Function call relationships
│   └── prompts/                      # LLM prompts for recreation
│       └── recreate.md               # System prompt for codebase recreation
│
├── main.py                           # CLI entry point
├── config.py                         # Central configuration (API keys, model profiles)
├── utils.py                          # HTTP retry session utility
├── utils_verbose.py                  # Verbose debugging utilities
├── fix_csv.py                        # CSV fixing utility script
│
├── agents/                           # Agent module
│   ├── __init__.py                   # Exports BaseAgent, TaskConfig, TaskRegistry
│   ├── base_agent.py                 # Generic 5-phase generation engine (770 lines)
│   ├── task_config.py                # TaskConfig dataclass & TaskRegistry
│   └── tasks/                        # Task definitions
│       ├── __init__.py               # Registers all tasks
│       ├── text_task.py              # Text + keywords generation
│       ├── img_desc_task.py          # Image description generation
│       ├── cta_task.py               # CTA + monetary mention generation
│       ├── audience_task.py          # Target audience classification
│       ├── headline_task.py          # Headline generation (example/template)
│       └── prompt_gen.py             # Image generation prompt creation
│
├── core/                             # Core infrastructure
│   ├── __init__.py                   # Exports APIClient, JSONParser, skeleton, validator
│   ├── client.py                     # Unified API client (594 lines)
│   ├── parser.py                     # JSON parser with 5 strategies (301 lines)
│   ├── skeleton.py                   # Perfectly grouped skeleton builder (572 lines)
│   └── validator.py                  # Dataset validation (290 lines)
│
├── pipeline/                         # Pipeline orchestration
│   ├── __init__.py                   # Exports DatasetPipeline, ProgressManager
│   ├── orchestrator.py               # Unified pipeline (874 lines)
│   ├── progress.py                   # Progress save/load/resume
│   ├── thread_safe_progress.py       # Thread-safe progress manager
│   ├── threading.py                  # Thread pool executor (533 lines)
│   └── display.py                    # Rich CLI display manager (788 lines)
│
├── tests/                            # Test suite
│   ├── __init__.py                   # Empty test package init
│   ├── conftest.py                   # Pytest fixtures & configuration
│   ├── run_tests.py                  # Test runner script
│   ├── test_base_agent.py            # BaseAgent tests
│   ├── test_client.py                # APIClient tests
│   ├── test_integration.py           # Integration tests
│   ├── test_orchestrator.py          # DatasetPipeline tests
│   ├── test_parser.py                # JSONParser tests
│   ├── test_progress.py              # ProgressManager tests
│   ├── test_skeleton.py              # Skeleton builder tests
│   ├── test_task_config.py           # TaskConfig tests
│   └── test_validator.py             # Validator tests
│
├── generated_datasets/               # Output directory for generated datasets
├── pyproject.toml                    # Project configuration & dependencies
├── docker-compose.yaml               # Qdrant service configuration
├── readme.md                         # Project README
└── master_prompt.md                  # Original specification
```

---

## Stats

| Metric | Count |
|--------|-------|
| **Total Python files** | 35 |
| **Total classes** | 88 (including test classes) |
| **Total functions (def statements)** | 78 |
| **Total lines of code** | ~11,000+ |
| **Test files** | 12 |
| **Task types** | 5 (text, img_desc, cta, audience, prompt) |
| **Core modules** | 4 (client, parser, skeleton, validator) |
| **Pipeline modules** | 5 (orchestrator, progress, threading, display, thread_safe_progress) |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         main.py (CLI)                           │
└───────────────────────────────┬─────────────────────────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌───────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   agents/     │    │     core/        │    │    pipeline/    │
│               │    │                  │    │                 │
│ BaseAgent     │◄───│ APIClient        │    │ DatasetPipeline │
│ TaskConfig    │    │ JSONParser       │    │ ProgressManager │
│ TaskRegistry  │    │ Skeleton Builder │    │ DisplayManager  │
│ Tasks         │    │ Validator        │    │ ThreadPool      │
└───────────────┘    └──────────────────┘    └─────────────────┘
        │                       │                       │
        └───────────────────────┼───────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │   NVIDIA API          │
                    │   (OpenAI-compatible) │
                    └───────────────────────┘
```

---

## Key Design Patterns

1. **5-Phase Generation** — Automatic fallback from batch to single-row processing
2. **Task Registry** — Plugin-like task registration system
3. **Progress Persistence** — Save/resume long-running operations
4. **Thread-Safe Operations** — Rate limiting and deduplication across threads
5. **Perfect Grouping** — Mathematically guaranteed distribution balance