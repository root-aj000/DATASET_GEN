# agents/tasks/prompt_task.py
"""
Product image generation prompt task — fills "prompt" column.

PURPOSE:
  Generates clean product-only images suitable for compositing onto
  backgrounds. Images are isolated products on transparent 
  backgrounds, optimized for later layering with background images.

  The img_desc is the THINKING STEP — rich and detailed.
  The prompt is the EXECUTION STEP — precise and SD-optimised.

  Key requirements:
    - Product isolation (no background)
    - Clean cutout style
    - Professional product photography
    - Lighting based on emotion/sentiment
    - No people, text, or logos

  Input  : img_desc + full label set
  Output : clean SD/DALL-E prompt for isolated product
"""

from typing import List, Dict
from agents.task_config import TaskConfig


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STYLE TAG HELPERS
#  Convert labels into SD-optimised style tags
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _quality_tags(theme: str, trust: str) -> str:
    """
    Generate SD quality and style tags for isolated product photography.
    Focus on product isolation and professional quality.
    """
    base = "product photography, isolated product, clean cutout, sharp focus, high resolution, 8k, professional"

    theme_style = {
        "Food":       "food photography, appetizing presentation, studio quality",
        "Fashion":    "fashion product photography, editorial style, elegant presentation",
        "Tech":       "consumer electronics photography, sleek design, modern minimal",
        "Automotive": "automotive product photography, powerful design, premium quality",
        "Travel":     "travel product photography, vibrant details, professional presentation",
        "Finance":    "corporate product photography, professional aesthetic, clean design",
        "Home":       "lifestyle product photography, warm aesthetic, inviting presentation",
        "Gaming":     "gaming product photography, dynamic design, high energy aesthetic",
        "Education":  "educational product photography, clear presentation, inspiring design",
    }.get(theme, "commercial product photography")

    trust_quality = {
        "Safe":         "clean professional quality, honest product presentation",
        "Questionable": "polished enhanced quality, stylized product presentation",
        "Unsafe":       "high impact dramatic quality, bold product presentation",
    }.get(trust, "studio quality")

    return f"{base}, {theme_style}, {trust_quality}"


def _lighting_tag(emotion: str, sentiment: str) -> str:
    """
    Convert emotion+sentiment to product lighting style.
    Optimized for isolated product photography.
    """
    mapping = {
        ("Joy",        "Positive"): "warm studio lighting, soft shadows, cheerful ambiance",
        ("Joy",        "Neutral"):  "soft diffused studio lighting, even illumination",
        ("Anger",      "Negative"): "harsh dramatic studio lighting, strong contrast, bold shadows",
        ("Anger",      "Neutral"):  "strong directional studio lighting, defined shadows",
        ("Trust",      "Positive"): "clean even studio lighting, professional setup",
        ("Trust",      "Neutral"):  "neutral studio lighting, balanced illumination",
        ("Excitement", "Positive"): "dynamic studio lighting, vibrant highlights, energetic",
        ("Excitement", "Neutral"):  "interesting studio rim lighting, dynamic highlights",
        ("Fear",       "Negative"): "dramatic moody studio lighting, deep shadows, intense",
        ("Fear",       "Neutral"):  "low-key studio lighting, subtle shadows",
    }
    return mapping.get(
        (emotion, sentiment),
        "professional studio lighting, three-point setup"
    )


def _background_instruction() -> str:
    """
    Standard background instruction for isolated product images.
    Ensures clean separation for compositing.
    """
    return "transparent background, isolated on transparent, clean product cutout, no context, product only"


def _negative_prompt() -> str:
    """
    Standard negative prompt for product images.
    Prevents unwanted elements and ensures clean isolation.
    """
    return (
        "people, person, face, hands, fingers, body parts, "
        "background elements, scenery, environment, room, floor, "
        "text, letters, words, numbers, watermark, signature, "
        "logo, brand name, trademark, copyright symbol, "
        "blurry, low quality, pixelated, distorted, cluttered, "
        "shadows on background, complex background, "
        "nsfw, violence, gore"
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SYSTEM PROMPTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SYSTEM_PROMPT = """You are an expert Stable Diffusion prompt engineer
specializing in isolated product photography for compositing.

Your job is to convert a detailed product description into
an optimized SD/DALL-E prompt that will produce a clean,
isolated product image on transparent background,
ready for later compositing onto designed backgrounds.

Rules:
  - Product must be isolated (transparent background)
  - No people, faces, hands, or body parts
  - No brand names, logos, or text visible
  - No background elements, scenery, or context
  - Professional studio product photography style
  - Always specify transparent background
  - Keep prompts under 75 words
  - Use comma-separated descriptors
  - Output ONLY valid JSON — no markdown, no explanation"""

SYSTEM_PROMPT_SINGLE = """You are an expert product photography prompt engineer.
Convert the description into a clean SD prompt for isolated product image.
transparent background only. No people. No text. No logos. No scenery.
Reply with ONLY a JSON object. Nothing else."""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PROMPT BUILDERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_batch_prompt(rows: List[Dict]) -> str:
    """
    Convert img_desc + labels into isolated product SD prompts.
    Focus on clean product isolation for compositing.
    """
    lines = []
    for i, r in enumerate(rows):
        img_desc     = r.get("img_desc", r.get("object_detected", "product"))
        theme        = r.get("theme", "")
        trust        = r.get("trust_safety", "Safe")
        emotion      = r.get("emotion", "Joy")
        sentiment    = r.get("sentiment", "Positive")

        quality      = _quality_tags(theme, trust)
        lighting     = _lighting_tag(emotion, sentiment)
        background   = _background_instruction()
        negative     = _negative_prompt()

        lines.append(
            f"{i+1}. PRODUCT     : {img_desc}\n"
            f"   BACKGROUND  : {background}\n"
            f"   LIGHTING    : {lighting}\n"
            f"   QUALITY     : {quality}\n"
            f"   NEGATIVE    : {negative}"
        )

    rows_block = "\n\n".join(lines)

    return f"""Convert {len(rows)} product descriptions into isolated product SD prompts.

Each prompt must:
  1. Start with the product description from PRODUCT
  2. Include transparent background instruction
  3. Include the LIGHTING style for product photography
  4. End with QUALITY tags for professional product isolation
  5. Be under 75 words total
  6. Never include anything from NEGATIVE

CRITICAL: Images must be isolated products only — no background elements,
no scenery, no environment. Clean product cutout style for compositing.

INPUTS:
{rows_block}

OUTPUT FORMAT — JSON array with exactly {len(rows)} objects:
[
  {{
    "id": 1,
    "prompt": "your optimized isolated product sd prompt here, comma separated"
  }}
]

RULES:
- Under 75 words per prompt
- Comma-separated descriptor style (not sentences)
- ALWAYS include transparent background instruction
- Focus on product isolation and clean cutout
- No background elements, scenery, or environment
- No people, no text, no logos, no brand names
- Professional studio product photography only
- Output ONLY the JSON array"""


def build_single_prompt(row: Dict, variation: int = 0) -> str:
    """
    Build single isolated product SD prompt with variation angle.
    Uses img_desc as primary source.
    """
    angles = [
        "centered front view, hero product shot",
        "three-quarter view, professional angle",
        "side view profile, clean presentation",
        "top-down overhead view, flat lay style",
        "close-up detail view, macro perspective",
        "slight angle view, dynamic presentation",
    ]
    angle = angles[variation % len(angles)]

    img_desc  = row.get("img_desc", row.get("object_detected", "product"))
    theme     = row.get("theme", "")
    trust     = row.get("trust_safety", "Safe")
    emotion   = row.get("emotion", "Joy")
    sentiment = row.get("sentiment", "Positive")

    quality      = _quality_tags(theme, trust)
    lighting     = _lighting_tag(emotion, sentiment)
    background   = _background_instruction()
    negative     = _negative_prompt()

    return f"""Convert this product description into isolated product SD prompt with {angle}.

PRODUCT           : {img_desc}
BACKGROUND        : {background}
LIGHTING          : {lighting}
QUALITY TAGS      : {quality}
NEGATIVE (exclude): {negative}

Requirements:
- Under 75 words
- Comma-separated descriptor style
- MUST include transparent background
- Isolated product only (no scenery, no environment)
- Professional studio product photography
- Use {angle} for composition
- Nothing from the NEGATIVE list

Reply with ONLY this JSON:
{{"prompt":"your optimized isolated product sd prompt here"}}"""


def build_fallback(row: Dict) -> Dict[str, str]:
    """
    Rule-based fallback that assembles isolated product SD prompt
    directly from labels without LLM.
    Always produces a usable prompt for clean product isolation.
    """
    obj       = row.get("object_detected", "product")
    theme     = row.get("theme", "")
    trust     = row.get("trust_safety", "Safe")
    emotion   = row.get("emotion", "Joy")
    sentiment = row.get("sentiment", "Positive")
    img_desc  = row.get("img_desc", "")

    # Use img_desc if available, otherwise build from object
    core = img_desc if img_desc else f"{obj} product"

    lighting   = _lighting_tag(emotion, sentiment)
    quality    = _quality_tags(theme, trust)
    background = _background_instruction()

    prompt = (
        f"{core}, "
        f"{background}, "
        f"{lighting}, "
        f"{quality}, "
        f"isolated product photography, no people, no text, no logos, "
        f"clean cutout, professional studio shot"
    )

    # Keep under 75 words
    words = prompt.split()
    if len(words) > 75:
        prompt = " ".join(words[:73])

    return {"prompt": prompt}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TASK CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PROMPT_TASK = TaskConfig(
    name="prompt",
    output_columns=["prompt"],
    primary_column="prompt",
    min_length=30,  # Slightly longer due to isolation instructions
    system_prompt=SYSTEM_PROMPT,
    system_prompt_single=SYSTEM_PROMPT_SINGLE,
    batch_prompt_builder=build_batch_prompt,
    single_prompt_builder=build_single_prompt,
    fallback_builder=build_fallback,
    deduplicate=False,
)