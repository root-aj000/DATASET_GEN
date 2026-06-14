# Configuration & Dependencies

## Dependencies (from pyproject.toml)

### Core Dependencies

| Package | Version | Why Used | Which Files Use It | What For |
|---------|---------|----------|-------------------|----------|
| `openai` | >=2.24.0 | API client SDK | `core/client.py` | NVIDIA OpenAI-compatible API calls |
| `pandas` | >=3.0.0 | Data manipulation | `core/skeleton.py`, `core/validator.py`, `pipeline/*.py` | DataFrame operations for datasets |
| `rich` | >=14.3.0 | Terminal UI | `pipeline/display.py` | Beautiful progress bars, tables, panels |
| `requests` | >=2.32.0 | HTTP client | `utils.py` | Retry-enabled session for API calls |
| `urllib3` | >=2.6.0 | HTTP utilities | `utils.py` | Retry strategy configuration |
| `pytest` | >=9.0.0 | Testing | All test files | Unit and integration tests |
| `python-dotenv` | - | Env vars | `config.py` | Load NVIDIA_API_KEY from .env |

### Type Checking & Validation

| Package | Version | Why Used | Which Files Use It | What For |
|---------|---------|----------|-------------------|----------|
| `annotated-types` | >=0.7.0 | Type hints | Type annotations | Enhanced type checking |
| `typing-inspection` | >=0.4.0 | Type utilities | Type annotations | Type inspection utilities |
| `typing-extensions` | >=4.15.0 | Type hints | Type annotations | Extended typing support |

### Data Processing

| Package | Version | Why Used | Which Files Use It | What For |
|---------|---------|----------|-------------------|----------|
| `numpy` | >=2.4.0 | Numerical computing | Data processing | Array operations |
| `pydantic` | >=2.12.0 | Data validation | Config/dataclass | Validation models |

### Web & API

| Package | Version | Why Used | Which Files Use It | What For |
|---------|---------|----------|-------------------|----------|
| `anyio` | >=4.12.0 | Async I/O | API utilities | Async HTTP |
| `certifi` | >=2026.2.25 | SSL certificates | Requests | HTTPS validation |
| `charset-normalizer` | >=3.4.0 | Encoding detection | Requests | Character encoding |
| `distro` | >=1.9.0 | Linux distribution | System info | Platform detection |
| `h11` | >=0.16.0 | HTTP/1.1 | HTTPX | HTTP protocol |
| `httpcore` | >=1.0.9 | HTTP core | HTTPX | HTTP abstractions |
| `httpx` | >=0.28.0 | HTTP client | API calls | Alternative HTTP client |
| `idna` | >=3.11 | Unicode domains | Requests | Domain name handling |
| `jiter` | >=0.13.0 | JSON iterator | OpenAI | Streaming JSON parsing |

### UI & Display

| Package | Version | Why Used | Which Files Use It | What For |
|---------|---------|----------|-------------------|----------|
| `markdown-it-py` | >=4.0.0 | Markdown parsing | Rich | Markdown rendering |
| `mdurl` | >=0.1.2 | URL utilities | Markdown | URL handling |
| `pygments` | >=2.19.0 | Syntax highlighting | Rich | Code highlighting |
| `tqdm` | >=4.67.0 | Progress bars | Pipeline | Progress indication |

### Other

| Package | Version | Why Used | Which Files Use It | What For |
|---------|---------|----------|-------------------|----------|
| `flet` | >=0.20.0 | GUI framework | - | (Available but not actively used) |
| `fastapi` | >=0.109.0 | Web framework | - | (Available but not actively used) |
| `uvicorn` | >=0.27.0 | ASGI server | - | (Available but not actively used) |
| `python-multipart` | >=0.0.6 | Form parsing | - | (Available but not actively used) |

---

## Dev Dependencies

| Package | Version | Why Used | What For |
|---------|---------|----------|----------|
| `pytest-asyncio` | >=0.23.0 | Async testing | Test async code |
| `pytest-cov` | >=4.1.0 | Coverage reporting | Measure test coverage |

---

## Environment Variables

### Required

| Variable | Purpose | Required | Default | Valid Values |
|----------|---------|----------|---------|--------------|
| `NVIDIA_API_KEY` | API authentication | **YES** | None | Valid NVIDIA API key string |

**Example:**
```bash
export NVIDIA_API_KEY="your-api-key-here"
```

### Optional

| Variable | Purpose | Required | Default | Valid Values |
|----------|---------|----------|---------|--------------|
| `VERBOSE` | Enable debug output | No | "" (disabled) | "1", "true", "yes" (case-insensitive) |

**Example:**
```bash
export VERBOSE=true
```

---

## Configuration Files

### `config.py` — Central Configuration

**Format:** Python module with constants

**All Configuration Keys:**

```python
# === Verbose Debugging ===
VERBOSE = False                    # Default verbose state
VERBOSE_TIMING = False             # Show timing info when verbose

# === Text Generation ===
TEXT_BATCH_SIZE = 30               # Rows per batch
DELAY_BETWEEN_BATCHES = 2          # Seconds between batches
MAX_RETRIES = 3                    # API call retries
RETRY_DELAY = 3                    # Seconds between retries

# === Multi-threading ===
ENABLE_MULTITHREADING = True       # Enable parallel processing
MAX_WORKERS = 12                   # Thread pool size
TEXT_BATCH_MAX_RETRIES = 3         # Batch retries
TEXT_BATCH_RETRY_DELAY = 2.0       # Batch retry delay

# === Rate Limiting ===
API_RATE_LIMIT_MAX_CALLS = 35      # Max concurrent calls
API_RATE_LIMIT_TIME_WINDOW = 60.0  # Time window in seconds
ENABLE_RATE_LIMITING = True        # Enable rate limiting

# === Master Switch ===
USE_OPENAI_SDK = True              # Use OpenAI SDK vs raw requests
ACTIVE_PROFILE = "oss-120"         # Current model profile
STREAM_PREVIEW = True              # Enable streaming preview

# === API Key ===
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")

# === API Endpoints ===
BASE_URL = "https://integrate.api.nvidia.com/v1"
INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
RESPONSES_URL = "https://integrate.api.nvidia.com/v1"

# === API Types ===
API_TYPE_CHAT = "chat"             # Chat Completions API
API_TYPE_RESPONSES = "responses"   # Responses API

# === Thinking Mode Configurations ===
THINKING_CONFIGS = {
    "standard": { ... },           # NVIDIA/DeepSeek style
    "glm": { ... },                # GLM-style
    "responses": { ... },          # Responses API with reasoning
    "none": { ... },               # No thinking
}

# === Model Profiles ===
MODEL_PROFILES = {
    "oss-120": {
        "model_name": "openai/gpt-oss-120b",
        "api_type": "chat",
        "temperature": 1,
        "top_p": 1,
        "max_tokens": 4096,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "stream": True,
        "thinking": False,
        "thinking_style": "responses",
    },
    # ... more profiles
}

# === Dataset Structure ===
THEME_ORDER = ["Food", "Fashion", "Tech", "Automotive", "Travel", "Finance", "Home", "Gaming", "Education"]
EMOTION_ORDER = ["Joy", "Anger", "Trust", "Excitement", "Fear"]
SENTIMENT_ORDER = ["Positive", "Negative", "Neutral"]

THEME_OBJECTS = {
    "Food": ["Pizza", "Burger", "Coffee", "Sushi", "Salad", "Juice"],
    "Fashion": ["Bag", "Watch", "Shoes", "Jacket", "Dress", "Scarf"],
    "Tech": ["Phone", "Laptop", "Headphones", "Camera", "Tablet", "Speaker"],
    # ... more themes
}

# === Distributions ===
PER_OBJECT_DISTRIBUTION = [
    ("Joy", "Positive", 4),
    ("Joy", "Neutral", 2),
    ("Joy", "Negative", 1),
    ("Anger", "Negative", 2),
    ("Trust", "Positive", 2),
    ("Trust", "Neutral", 1),
    ("Excitement", "Positive", 1),
    ("Excitement", "Neutral", 1),
    ("Fear", "Negative", 1),
]

COLOUR_DISTRIBUTION = {"Red": 540, "Black": 540, "Blue": 540, "White": 540, "Green": 540, "Yellow": 540}

# === Dataset Parameters ===
TOTAL_ROWS = 3240                  # Total rows in dataset
BASE_UNIT = 180                    # Base unit for grouping
NUM_CYCLES = 12                    # Number of cycles
ROWS_PER_OBJECT_PER_CYCLE = 15     # 15 emotion/sentiment pairs
OBJECTS_PER_THEME = 6              # Objects per theme
NUM_THEMES = 9                     # Number of themes
TOTAL_OBJECTS = 54                 # Total objects (9 * 6)

# === Output ===
OUTPUT_DIR = "generated_datasets"
```

---

## CLI Arguments / Entry Points

### Main CLI (`main.py`)

```
python main.py <command> [options]
```

#### Commands

| Command | Description | Example |
|---------|-------------|---------|
| `run <task>` | Run single task | `python main.py run text` |
| `run <task> <input.csv>` | Run task on existing CSV | `python main.py run audience dataset.csv` |
| `generate` | Run full pipeline | `python main.py generate` |
| `generate --fresh` | Run full pipeline fresh | `python main.py generate --fresh` |
| `skeleton` | Build skeleton only | `python main.py skeleton` |
| `validate <csv>` | Validate CSV file | `python main.py validate dataset.csv` |
| `status` | Show progress status | `python main.py status` |
| `clean` | Clean progress files | `python main.py clean` |
| `tasks` | List available tasks | `python main.py tasks` |
| `list` | List available CSVs | `python main.py list` |

#### Available Tasks

| Task | Output Columns | Description |
|------|---------------|-------------|
| `text` | `text`, `keywords` | Generate ad copy and keywords |
| `img_desc` | `img_desc1` | Generate image descriptions |
| `cta` | `monetary_mention`, `call_to_action` | Generate CTAs |
| `audience` | `target_audience` | Classify target audience |
| `prompt` | `prompt` | Generate image prompts |
| `headline` | `headline`, `subheadline` | Generate headlines |

---

## pyproject.toml Configuration

```toml
[project]
name = "aj000"
version = "0.1.0"
description = "Dataset generation pipeline with AI-powered task orchestration"
requires-python = ">=3.10"

[project.scripts]
aj = "main:main"  # Use: python main.py instead

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
python_classes = ["Test*"]
python_functions = ["test_*"]
addopts = "-v --tb=short"

[tool.setuptools]
packages = ["agents", "core", "pipeline", "agents.tasks"]
py-modules = ["main", "config", "utils", "utils_verbose"]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "W", "I", "N", "UP", "B", "C4"]
ignore = ["E501"]