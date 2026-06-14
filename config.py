
# config.py
"""
Central configuration file.
Supports: Chat Completions API, Responses API, multiple thinking modes.
"""

# ============================================================
# Verbose debugging configuration
# ============================================================
VERBOSE = False  # Default to False for backward compatibility
VERBOSE_TIMING = False  # Show timing information when verbose

# Text generation
TEXT_BATCH_SIZE = 20
DELAY_BETWEEN_BATCHES = 2
MAX_RETRIES = 1
RETRY_DELAY = 3

# Multi-threading configuration
ENABLE_MULTITHREADING = True
MAX_WORKERS = 10
TEXT_BATCH_MAX_RETRIES = 3
TEXT_BATCH_RETRY_DELAY = 2.0

# Rate limiting configuration (calls per time window)
API_RATE_LIMIT_MAX_CALLS = 30  # Maximum concurrent API calls
API_RATE_LIMIT_TIME_WINDOW = 60.0  # Time window in seconds
ENABLE_RATE_LIMITING = True

# ============================================================
#  MASTER SWITCH
# ============================================================
USE_OPENAI_SDK = True
ACTIVE_PROFILE = "gpt-oss"  
STREAM_PREVIEW = True

# ============================================================
# API KEY
# ============================================================
# Load API key from environment variable for security
import os
from dotenv import load_dotenv
load_dotenv()
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
if not NVIDIA_API_KEY:
    raise ValueError("NVIDIA_API_KEY environment variable is not set. Please set it before running.")


# ============================================================
#  API ENDPOINTS
# ============================================================
BASE_URL = "https://integrate.api.nvidia.com/v1"
INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
RESPONSES_URL = "https://integrate.api.nvidia.com/v1"

# ============================================================
#  API TYPES
# ============================================================
# "chat"      = Chat Completions API (client.chat.completions.create)
# "responses" = Responses API (client.responses.create)
API_TYPE_CHAT = "chat"
API_TYPE_RESPONSES = "responses"

# ============================================================
#  THINKING MODE CONFIGURATIONS (per model type)
# ============================================================
THINKING_CONFIGS = {
    # Standard NVIDIA/DeepSeek style (Chat API)
    "standard": {
        "api_type": "chat",
        "extra_body": {"chat_template_kwargs": {"thinking": True}},
        "reasoning_field": "reasoning_content",
    },
    # GLM-style (Chat API)
    "glm": {
        "api_type": "chat",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True, "clear_thinking": False}},
        "reasoning_field": "reasoning_content",
    },
    # Responses API with reasoning (like oss-120b)
    "responses": {
        "api_type": "responses",
        "extra_body": None,
        "reasoning_field": "reasoning_text",  # Different field in responses API
    },
    # No thinking
    "none": {
        "api_type": "chat",
        "extra_body": None,
        "reasoning_field": None,
    },
}

# ============================================================
#  MODEL PROFILES
# ============================================================
MODEL_PROFILES = {
    # ═══════════════════════════════════════════════════════
    # RESPONSES API MODELS
    # ═══════════════════════════════════════════════════════
    "step-3.7": {
        "model_name":        "stepfun-ai/step-3.7-flash",
        "api_type":          "chat",  # Uses Responses API
        "temperature":       1.0,
        "top_p":             1.0,
        "max_tokens":        70000,
        "frequency_penalty": 0.0,
        "presence_penalty":  0.0,
        "stream":            True,
        "thinking":          False,  # Has reasoning output
        "thinking_style":    "responses",
    },
        "gpt-oss": {
        "model_name":        "openai/gpt-oss-120b",
        "api_type":          "chat",  # Uses Responses API
        "temperature":       1.0,
        "top_p":             1.0,
        "max_tokens":        70000,
        "frequency_penalty": 0.0,
        "presence_penalty":  0.0,
        "stream":            True,
        "thinking":          False,  # Has reasoning output
        "thinking_style":    "responses",
    },

    "nemotron-3-super": {
        "model_name":        "nvidia/nemotron-3-super-120b-a12b",
        "api_type":          "responses",
        "temperature":       1,
        "top_p":             1,
        "max_tokens":        60000,
        "frequency_penalty": 0.0,
        "presence_penalty":  0.0,
        "stream":            True,
        "thinking":          False,
        "thinking_style":    "responses",
    },

    # ═══════════════════════════════════════════════════════
    # CHAT COMPLETIONS API MODELS
    # ═══════════════════════════════════════════════════════
    "qwen": {
        "model_name":        "qwen/qwen2.5-coder-32b-instruct",
        "api_type":          "chat",
        "temperature":       0.2,
        "top_p":             0.7,
        "max_tokens":        8000,
        "frequency_penalty": 0.0,
        "presence_penalty":  0.0,
        "stream":            False,
        "thinking":          False,
        "thinking_style":    "none",
    },

    "llama": {
        "model_name":        "meta/llama-4-maverick-17b-128e-instruct",
        "api_type":          "chat",
        "temperature":       0.7,
        "top_p":             0.9,
        "max_tokens":        8000,
        "frequency_penalty": 0.10,
        "presence_penalty":  0.10,
        "stream":            False,
        "thinking":          False,
        "thinking_style":    "none",
    },

    "deepseek": {
        "model_name":        "deepseek-ai/deepseek-v3.2",
        "api_type":          "chat",
        "temperature":       1.0,        
        "top_p":             0.95,       
        "max_tokens":        8192,       
        "frequency_penalty": 0.0,
        "presence_penalty":  0.0,
        "stream":            True,        
        "thinking":          True,
        "thinking_style":    "standard",
    },

    "minimaxai": {
        "model_name":        "minimaxai/minimax-m2.1",
        "api_type":          "chat",
        "temperature":       1.0,         
        "top_p":             0.95,        
        "max_tokens":        8192,        
        "frequency_penalty": 0.0,
        "presence_penalty":  0.0,
        "stream":            True,
        "thinking":          False,
        "thinking_style":    "none",
    },

    "glm4": {
        "model_name":        "z-ai/glm4.7",
        "api_type":          "chat",
        "temperature":       1.0,         
        "top_p":             0.95,        
        "max_tokens":        8192,        
        "frequency_penalty": 0.0,
        "presence_penalty":  0.0,
        "stream":            True,
        "thinking":          True,
        "thinking_style":    "glm",
    },

    "glm5": {
        "model_name":        "z-ai/glm5",
        "api_type":          "chat",
        "temperature":       1.0,         
        "top_p":             1,        
        "max_tokens":        16384,        
        "frequency_penalty": 0.0,
        "presence_penalty":  0.0,
        "stream":            True,
        "thinking":          True,
        "thinking_style":    "glm",
    },

    # ═══════════════════════════════════════════════════════
    # BOTH APIs SUPPORTED (example)
    # ═══════════════════════════════════════════════════════
    "dual-model": {
        "model_name":        "some/dual-model",
        "api_type":          "chat",  # Primary API
        "api_type_fallback": "responses",  # Fallback API
        "temperature":       1.0,
        "top_p":             0.95,
        "max_tokens":        8192,
        "frequency_penalty": 0.0,
        "presence_penalty":  0.0,
        "stream":            True,
        "thinking":          True,
        "thinking_style":    "standard",
    },
}

# ============================================================
#  EXTRACT ACTIVE PROFILE
# ============================================================
_profile = MODEL_PROFILES[ACTIVE_PROFILE]
MODEL_NAME         = _profile["model_name"]
API_TYPE           = _profile.get("api_type", "chat")  # Default to chat
API_TYPE_FALLBACK  = _profile.get("api_type_fallback", None)
TEMPERATURE        = _profile["temperature"]
TOP_P              = _profile["top_p"]
MAX_TOKENS         = _profile["max_tokens"]
FREQUENCY_PENALTY  = _profile.get("frequency_penalty", 0.0)
PRESENCE_PENALTY   = _profile.get("presence_penalty", 0.0)
STREAM             = _profile["stream"]
THINKING           = _profile.get("thinking", False)
THINKING_STYLE     = _profile.get("thinking_style", "none")

# Get thinking config
_thinking_cfg = THINKING_CONFIGS.get(THINKING_STYLE, THINKING_CONFIGS["none"])
THINKING_EXTRA_BODY = _thinking_cfg.get("extra_body")
THINKING_REASONING_FIELD = _thinking_cfg.get("reasoning_field")

# Override API type from thinking config if specified
if THINKING and _thinking_cfg.get("api_type"):
    API_TYPE = _thinking_cfg["api_type"]

# Custom thinking config override
if "thinking_config" in _profile:
    THINKING_EXTRA_BODY = _profile["thinking_config"]

# ============================================================
#  REST OF CONFIG (unchanged)
# ============================================================
# config.py


# config.py — Decision Tree approach, simple objects for small LLM image gen





# config.py — Decision Tree approach, simple objects for small LLM image gen

# ── Theme definitions ──────────────────────────────────────────────
THEME_OBJECTS = {
    "Food":       ["Pizza", "Burger", "Coffee", "Cake", "Apple", "Salad"],
    "Fashion":    ["Dress", "Watch", "Shoes", "Bag", "Hat", "Jacket"],
    "Tech":       ["Phone", "Laptop", "Camera", "Headphones", "TV", "Robot"],
    "Automotive": ["Car", "Truck", "Bike", "Bus", "Boat", "Plane"],
    "Travel":     ["Beach", "Mountain", "Hotel", "Forest", "Castle", "Island"],
    "Finance":    ["Coins", "Wallet", "Chart", "Bank", "Safe", "Dollar"],
    "Home":       ["Sofa", "Lamp", "Clock", "Bed", "Table", "Chair"],
    "Gaming":     ["Controller", "Console", "Dice", "Chess", "Cards", "Trophy"],
    "Education":  ["Book", "Pen", "Globe", "Ruler", "Backpack", "Telescope"],
}

THEME_ORDER = list(THEME_OBJECTS.keys())
THEME_NUM   = {theme: i for i, theme in enumerate(THEME_ORDER)}

NUM_THEMES        = len(THEME_OBJECTS)
OBJECTS_PER_THEME = len(list(THEME_OBJECTS.values())[0])
ROWS_PER_OBJECT_PER_CYCLE = 15
TOTAL_OBJECTS = NUM_THEMES * OBJECTS_PER_THEME
BASE_UNIT     = NUM_THEMES * OBJECTS_PER_THEME * ROWS_PER_OBJECT_PER_CYCLE

cycle      = 1
TOTAL_ROWS = BASE_UNIT * cycle
NUM_CYCLES = cycle

assert TOTAL_ROWS % BASE_UNIT == 0

EMOTION_ORDER   = ["Joy", "Anger", "Trust", "Excitement", "Fear"]
SENTIMENT_ORDER = ["Positive", "Negative", "Neutral"]

FORBIDDEN_COMBOS = {
    ("Joy",        "Negative"),
    ("Anger",      "Positive"),
    ("Trust",      "Negative"),
    ("Excitement", "Negative"),
    ("Fear",       "Positive"),
}

# ── THEME emotion×sentiment fingerprints ──────────────────────────
THEME_EMOTION_SENTIMENT = {
    "Food": [
        ("Joy",        "Positive", 7),
        ("Trust",      "Positive", 4),
        ("Trust",      "Neutral",  2),
        ("Anger",      "Negative", 1),
        ("Fear",       "Negative", 1),
    ],
    "Gaming": [
        ("Excitement", "Positive", 7),
        ("Anger",      "Negative", 5),
        ("Anger",      "Neutral",  2),
        ("Joy",        "Positive", 1),
    ],
    "Finance": [
        ("Fear",       "Negative", 7),
        ("Trust",      "Neutral",  4),
        ("Trust",      "Positive", 2),
        ("Anger",      "Negative", 2),
    ],
    "Travel": [
        ("Excitement", "Positive", 7),
        ("Joy",        "Positive", 5),
        ("Fear",       "Negative", 2),
        ("Excitement", "Neutral",  1),
    ],
    "Fashion": [
        ("Joy",        "Positive", 6),
        ("Excitement", "Positive", 5),
        ("Trust",      "Positive", 2),
        ("Anger",      "Negative", 2),
    ],
    "Tech": [
        ("Trust",      "Neutral",  6),
        ("Fear",       "Negative", 4),
        ("Excitement", "Positive", 3),
        ("Anger",      "Negative", 2),
    ],
    "Automotive": [
        ("Excitement", "Positive", 4),
        ("Trust",      "Neutral",  4),
        ("Anger",      "Negative", 4),
        ("Fear",       "Negative", 2),
        ("Joy",        "Positive", 1),
    ],
    "Home": [
        ("Trust",      "Positive", 6),
        ("Joy",        "Positive", 4),
        ("Trust",      "Neutral",  4),
        ("Fear",       "Negative", 1),
    ],
    "Education": [
        ("Fear",       "Negative", 5),
        ("Trust",      "Neutral",  5),
        ("Joy",        "Positive", 3),
        ("Excitement", "Positive", 1),
        ("Fear",       "Neutral",  1),
    ],
}

# Validate
for _theme, _dist in THEME_EMOTION_SENTIMENT.items():
    _total = sum(c for _, _, c in _dist)
    assert _total == ROWS_PER_OBJECT_PER_CYCLE, \
        f"{_theme} sums to {_total}, expected {ROWS_PER_OBJECT_PER_CYCLE}"
    for _emo, _sent, _ in _dist:
        assert (_emo, _sent) not in FORBIDDEN_COMBOS, \
            f"Forbidden ({_emo},{_sent}) in {_theme}"

PER_OBJECT_DISTRIBUTION = THEME_EMOTION_SENTIMENT["Food"]

# ── Numeric codes ──────────────────────────────────────────────────
SENTIMENT_NUM = {"Positive": 0, "Negative": 1, "Neutral":  2}
EMOTION_NUM   = {"Joy": 0, "Anger": 1, "Trust": 2, "Excitement": 3, "Fear": 4}
TRUST_NUM     = {"Safe": 0, "Questionable": 1, "Unsafe": 2}
ATTENTION_NUM = {"High": 0, "Medium": 1, "Low": 2}
CTR_NUM       = {"High": 0, "Medium": 1, "Low": 2}
SHARES_NUM    = {"High": 0, "Medium": 1, "Low": 2}

COLOUR_ORDER = [
    "Red", "Black", "Blue", "Green",
    "White", "Grey", "Yellow", "Brown", "Orange", "Purple"
]
COLOUR_NUM = {c: i for i, c in enumerate(COLOUR_ORDER)}

AUDIENCE_ORDER = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
AUDIENCE_NUM   = {a: i for i, a in enumerate(AUDIENCE_ORDER)}

# ══════════════════════════════════════════════════════════════════
# DECISION TREE WEIGHT TABLES
# ══════════════════════════════════════════════════════════════════

# ── 1. trust_safety ← sentiment ───────────────────────────────────
#                    Safe  Questionable  Unsafe
SENTIMENT_TRUST_WEIGHTS = {
    "Positive": [   93,        5,          2],
    "Negative": [    3,        5,         92],
    "Neutral":  [   10,       85,          5],
}

# ── 2. dominant_colour ← theme ────────────────────────────────────
# List order matches COLOUR_ORDER:
# [Red, Black, Blue, Green, White, Grey, Yellow, Brown, Orange, Purple]
THEME_COLOUR_WEIGHTS = {
    "Food":       [  5,   1,   1,   4,   4,   1,   8,   8,  68,   0],
    "Fashion":    [  4,  68,   4,   1,  14,   4,   1,   1,   1,   2],
    "Tech":       [  1,   8,  72,   1,   8,   8,   1,   0,   1,   0],
    "Automotive": [  8,  65,   8,   1,   4,  12,   1,   1,   0,   0],
    "Travel":     [  1,   1,  65,  16,   4,   1,   8,   2,   2,   0],
    "Finance":    [  1,   8,  72,   4,  12,   2,   1,   0,   0,   0],
    "Home":       [  2,   1,   4,  12,  68,   2,   6,   4,   1,   0],
    "Gaming":     [ 10,  16,   8,   1,   1,   4,   1,   0,   2,  57],
    "Education":  [  2,   2,  48,   8,  28,   4,   8,   0,   0,   0],
}

# ── 3. emotion colour bias — LIST aligned with COLOUR_ORDER ───────
# [Red, Black, Blue, Green, White, Grey, Yellow, Brown, Orange, Purple]
EMOTION_COLOUR_BIAS = {
    "Joy":        [  0,  -8,  -4,   4,   4,  -6,   8,   3,   6,  -4],
    "Anger":      [ 12,  10,  -8,  -8,  -8,  -4,  -6,  -4,   4,  -4],
    "Trust":      [ -8,  -6,  10,   8,  10,   4,  -6,   2,  -6,  -4],
    "Excitement": [  6,   4,  -4,  -4,  -4,  -8,   8,  -4,  10,   6],
    "Fear":       [  4,  12,  -6,  -8,  -8,   6,  -8,   4,  -4,   4],
}

# ── 4. trust colour bias — DICT of DICTS (use .get()) ─────────────
TRUST_COLOUR_BIAS = {
    "Safe":        {"White":  6, "Blue":  6, "Green":  5,
                    "Black": -5, "Red":  -4, "Orange": -2},
    "Unsafe":      {"Red":   8,  "Black":  8, "Orange":  5,
                    "White": -6, "Green": -5, "Blue":   -4},
    "Questionable":{"Grey":  6,  "Black":  5, "Purple":  4,
                    "White": -4, "Green": -4, "Blue":   -3},
}

# ── 5. target_audience ← theme ────────────────────────────────────
# List order matches AUDIENCE_ORDER:
# [18-24, 25-34, 35-44, 45-54, 55-64, 65+]
THEME_AUDIENCE_WEIGHTS = {
    "Food":       [ 12,  28,  32,  20,   6,   2],
    "Fashion":    [ 70,  22,   6,   1,   1,   0],
    "Tech":       [ 65,  28,   5,   2,   0,   0],
    "Automotive": [  4,  12,  38,  32,  12,   2],
    "Travel":     [  6,  18,  28,  28,  16,   4],
    "Finance":    [  2,   8,  28,  38,  20,   4],
    "Home":       [  1,  10,  38,  35,  14,   2],
    "Gaming":     [ 78,  16,   4,   2,   0,   0],
    "Education":  [ 72,  20,   6,   2,   0,   0],
}

# ── 6. sentiment audience bias — multipliers ──────────────────────
# List order matches AUDIENCE_ORDER
SENTIMENT_AUDIENCE_BIAS = {
    "Positive": [1.6,  1.3,  1.0,  0.7,  0.5,  0.3],
    "Negative": [0.3,  0.6,  1.0,  1.4,  1.6,  2.0],
    "Neutral":  [1.0,  1.0,  1.0,  1.0,  1.0,  1.0],
}

# ── 7. DECISION TREE: attention_score ─────────────────────────────
# PRIMARY driver: emotion+sentiment  (50% weight in generator)
# SECONDARY:      audience           (40% weight — KEY FIX)
# TERTIARY:       colour             (10% weight)
#
# Increasing audience to 40% is the fix for V=0.063
# emotion still dominant enough at 50% to keep V=0.5+
#
#                                        High  Medium  Low
ATTENTION_DECISION_TREE = {
    ("Excitement", "Positive"): [  96,     3,    1],
    ("Excitement", "Neutral"):  [  92,     6,    2],
    ("Anger",      "Negative"): [  94,     4,    2],
    ("Anger",      "Neutral"):  [  90,     8,    2],
    ("Fear",       "Negative"): [  95,     4,    1],
    ("Fear",       "Neutral"):  [  88,    10,    2],
    ("Joy",        "Positive"): [  70,    25,    5],
    ("Joy",        "Neutral"):  [  55,    38,    7],
    ("Trust",      "Positive"): [  18,    58,   24],
    ("Trust",      "Neutral"):  [  10,    52,   38],
}

# ── 8. audience → attention — EXTREME separation ──────────────────
# Gap between 18-24 and 65+ must be maximum
# This is what creates attention↔audience V=0.3+
#                      High  Medium  Low
AUDIENCE_ATTENTION_WEIGHTS = {
    "18-24": [  85,    12,    3],   # Strong High preference
    "25-34": [  70,    22,    8],
    "35-44": [  50,    35,   15],   # Balanced
    "45-54": [  30,    45,   25],
    "55-64": [  15,    35,   50],
    "65+":   [  10,    30,   60],   # Strong Low preference (not extreme)
}

# ── 9. colour → attention ─────────────────────────────────────────
#                        High  Medium  Low
COLOUR_ATTENTION_WEIGHTS = {
    "Red":    [  90,     8,    2],
    "Orange": [  85,    12,    3],
    "Yellow": [  80,    16,    4],
    "Purple": [  58,    34,    8],
    "Black":  [  48,    38,   14],
    "Green":  [  44,    42,   14],
    "Blue":   [  40,    46,   14],
    "White":  [  22,    48,   30],
    "Grey":   [  12,    42,   46],
    "Brown":  [   8,    32,   60],
}

# ── 10. DECISION TREE: predicted_ctr ──────────────────────────────
# PRIMARY driver: sentiment+match    (60% weight in generator)
# SECONDARY:      audience           (30% weight — KEY FIX)
# TERTIARY:       colour             (10% weight)
#
#                              High  Medium  Low
HIGH_CTR_MATCHES = {
    "Gaming":     ["18-24", "25-34"],
    "Fashion":    ["18-24", "25-34", "35-44"],
    "Tech":       ["18-24", "25-34", "35-44"],
    "Automotive": ["25-34", "35-44", "45-54"],
    "Finance":    ["35-44", "45-54", "55-64"],
    "Travel":     ["25-34", "35-44", "45-54", "55-64"],
    "Food":       ["18-24", "25-34", "35-44"],
    "Home":       ["35-44", "45-54", "55-64"],
    "Education":  ["18-24", "25-34", "35-44"],
}

CTR_DECISION_TREE = {
    ("Positive", "good_match"): [  94,     4,    2],
    ("Positive", "bad_match"):  [  72,    20,    8],
    ("Negative", "good_match"): [   8,    18,   74],
    ("Negative", "bad_match"):  [   2,     6,   92],
    ("Neutral",  "good_match"): [  60,    32,    8],
    ("Neutral",  "bad_match"):  [  20,    52,   28],
}

# ── 11. audience → ctr — EXTREME separation ───────────────────────
# Young = high clicks, Old = low clicks
# 30% weight in generator creates audience↔ctr V=0.3+
# Cascades: audience↔ctr + ctr↔shares → audience↔shares boost
#                      High  Medium  Low
AUDIENCE_CTR_WEIGHTS = {
    "18-24": [  80,    15,    5],
    "25-34": [  65,    25,   10],
    "35-44": [  45,    38,   17],   # Balanced
    "45-54": [  25,    45,   30],
    "55-64": [  12,    38,   50],
    "65+":   [   8,    28,   64],
}

# ── 12. colour → ctr ──────────────────────────────────────────────
#                        High  Medium  Low
COLOUR_CTR_WEIGHTS = {
    "Red":    [  88,     9,    3],
    "Orange": [  82,    13,    5],
    "Yellow": [  75,    18,    7],
    "Purple": [  52,    36,   12],
    "Black":  [  44,    38,   18],
    "Green":  [  50,    38,   12],
    "Blue":   [  46,    42,   12],
    "White":  [  28,    46,   26],
    "Grey":   [  12,    42,   46],
    "Brown":  [   8,    32,   60],
}

# ── 13. DECISION TREE: likelihood_shares ──────────────────────────
# PRIMARY driver: ctr+emotion        (55% weight in generator)
# SECONDARY:      audience           (38% weight — KEY FIX)
# TERTIARY:       colour             (7%  weight)
#
# 38% audience weight is the main fix for audience↔shares V=0.135
#                                        High  Medium  Low
SHARES_DECISION_TREE = {
    ("High",   "Excitement"): [  96,     3,    1],
    ("High",   "Joy"):        [  92,     6,    2],
    ("High",   "Anger"):      [  88,     8,    4],
    ("High",   "Fear"):       [  82,    12,    6],
    ("High",   "Trust"):      [  70,    22,    8],
    ("Medium", "Excitement"): [  35,    52,   13],
    ("Medium", "Joy"):        [  28,    58,   14],
    ("Medium", "Anger"):      [  40,    45,   15],
    ("Medium", "Fear"):       [  32,    48,   20],
    ("Medium", "Trust"):      [  12,    52,   36],
    ("Low",    "Excitement"): [  10,    25,   65],
    ("Low",    "Joy"):        [   8,    22,   70],
    ("Low",    "Anger"):      [  15,    28,   57],
    ("Low",    "Fear"):       [   6,    20,   74],
    ("Low",    "Trust"):      [   2,    12,   86],
}

# ── 14. audience → shares — EXTREME separation ────────────────────
# 38% weight in generator is the fix for audience↔shares
#                      High  Medium  Low
AUDIENCE_SHARES_WEIGHTS = {
    "18-24": [  88,    10,    2],   # Very strong High
    "25-34": [  75,    20,    5],
    "35-44": [  50,    38,   12],   # Balanced
    "45-54": [  25,    48,   27],
    "55-64": [  10,    35,   55],
    "65+":   [   5,    22,   73],   # Very strong Low
}

# ── 15. colour → shares ───────────────────────────────────────────
#                          High  Medium  Low
COLOUR_SHARES_WEIGHTS = {
    "Yellow": [  82,    14,    4],
    "Orange": [  80,    15,    5],
    "Red":    [  78,    16,    6],
    "Purple": [  60,    30,   10],
    "Green":  [  52,    36,   12],
    "Blue":   [  46,    40,   14],
    "White":  [  26,    44,   30],
    "Black":  [  30,    40,   30],
    "Grey":   [  10,    32,   58],
    "Brown":  [   8,    26,   66],
}

# ── CTA options ────────────────────────────────────────────────────
CTA_OPTIONS = [
    "None", "Order Now", "Book Now", "Shop Now", "Apply Now",
    "Sign Up", "Learn More", "Get Started", "Try Now",
    "Buy Now", "Subscribe"
]

MONETARY_OPTIONS = [
    "None", "None", "None", "None",
    "$9.99", "$14.99", "$19.99", "$29.99", "$49.99",
    "$99", "$199", "$299", "$499", "$899",
    "10% off", "15% off", "20% off", "25% off",
    "30% off", "50% off", "$5 off", "$10 off"
]

# ── Expected distributions ─────────────────────────────────────────
_ROWS_PER_THEME = OBJECTS_PER_THEME * ROWS_PER_OBJECT_PER_CYCLE * NUM_CYCLES

EXPECTED_THEME = {t: _ROWS_PER_THEME for t in THEME_ORDER}

EXPECTED = {
    "theme": EXPECTED_THEME,
    "object_detected": {
        obj: ROWS_PER_OBJECT_PER_CYCLE * NUM_CYCLES
        for objs in THEME_OBJECTS.values()
        for obj in objs
    },
}

OUTPUT_DIR    = "generated_datasets"
LOG_RESPONSES = True
LOG_DIR       = "api_logs"