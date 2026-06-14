# agents/tasks/img_desc_task.py
"""
Image description task — fills "img_desc" column.

PURPOSE:
  img_desc is an intermediate thinking step.
  It describes what the final ad image should LOOK LIKE
  in plain English before being converted to a
  Stable Diffusion / DALL-E prompt in prompt_task.py

  It must encode ALL visual information from the label set:
    - What the product looks like (object_detected)
    - The colour palette (dominant_colour)
    - The emotional atmosphere (emotion + sentiment)
    - The trust level visual cues (trust_safety)
    - The target audience visual style (target_audience)
    - The industry context (theme)

  The img_desc is intentionally human-readable and detailed.
  The prompt_task then distills it into a clean SD prompt.
"""

from typing import List, Dict
from agents.task_config import TaskConfig


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  VISUAL TRANSLATION HELPERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _emotion_visual(emotion: str, sentiment: str) -> str:
    """Translate emotion+sentiment into visual/lighting description."""
    mapping = {
        ("Joy",        "Positive"): "warm golden lighting, vibrant colours, "
                                    "soft natural light, cheerful bright tones",
        ("Joy",        "Neutral"):  "soft warm lighting, gentle colours, "
                                    "clean and pleasant atmosphere",
        ("Anger",      "Negative"): "high contrast harsh lighting, deep shadows, "
                                    "intense dramatic tones, bold composition",
        ("Anger",      "Neutral"):  "strong directional lighting, bold contrasts, "
                                    "assertive no-nonsense composition",
        ("Trust",      "Positive"): "clean studio lighting, crisp whites, "
                                    "professional calm atmosphere, steady tones",
        ("Trust",      "Neutral"):  "neutral flat lighting, minimal shadows, "
                                    "honest straightforward presentation",
        ("Excitement", "Positive"): "dynamic lighting, high energy composition, "
                                    "vivid saturated colours, motion-suggesting angles",
        ("Excitement", "Neutral"):  "interesting angles, slightly dramatic lighting, "
                                    "intriguing composition with visual tension",
        ("Fear",       "Negative"): "dark dramatic lighting, deep shadows, "
                                    "urgent intense atmosphere, high stakes feeling",
    }
    return mapping.get(
        (emotion, sentiment),
        "clean studio lighting, professional product photography"
    )


def _trust_visual(trust: str) -> str:
    """Translate trust level into visual presentation style."""
    return {
        "Safe":         "clean minimal presentation, honest product shot, "
                        "nothing hidden, straightforward composition",
        "Questionable": "slightly dramatic presentation, enhanced product "
                        "appearance, stylised and polished beyond reality",
        "Unsafe":       "extreme close-up emphasising impact, high drama, "
                        "maximum visual impact composition, urgent framing",
    }.get(trust, "clean professional product shot")


def _audience_visual(audience: str) -> str:
    """Translate target audience into visual style."""
    return {
        "18-24": "trendy modern aesthetic, bold graphic style, "
                 "social-media-ready composition, energetic feel",
        "25-34": "aspirational lifestyle aesthetic, premium modern style, "
                 "clean confident composition",
        "35-44": "quality-focused presentation, reliable professional style, "
                 "balanced grounded composition",
        "45-54": "classic professional presentation, trustworthy clean style, "
                 "solid dependable composition",
        "55-64": "clear simple presentation, warm reassuring style, "
                 "easy-to-read uncluttered composition",
        "65+":   "very clear large simple presentation, warm friendly style, "
                 "maximally uncluttered calm composition",
    }.get(audience, "clean professional product photography")


def _colour_visual(colour: str) -> str:
    """Translate dominant colour into background and palette description."""
    return {
        "Red":    "solid red background, warm red tones throughout, "
                  "bold passionate colour palette",
        "Orange": "solid orange background, warm energetic tones, "
                  "inviting vibrant colour palette",
        "Yellow": "solid yellow background, bright optimistic tones, "
                  "cheerful sunny colour palette",
        "Blue":   "solid blue background, cool calm tones, "
                  "trustworthy professional colour palette",
        "Green":  "solid green background, fresh natural tones, "
                  "healthy organic colour palette",
        "Black":  "solid black background, dramatic premium tones, "
                  "sophisticated high-contrast colour palette",
        "White":  "solid white background, clean minimal tones, "
                  "pure crisp colour palette",
        "Grey":   "solid grey background, neutral balanced tones, "
                  "understated professional colour palette",
        "Brown":  "solid brown background, warm earthy tones, "
                  "natural grounded colour palette",
        "Purple": "solid purple background, rich luxurious tones, "
                  "creative distinctive colour palette",
    }.get(colour, "solid white background, clean neutral tones")


def _theme_context(theme: str) -> str:
    """Translate theme into industry-appropriate visual context."""
    return {
        "Food":       "food and beverage advertising style, "
                      "appetite-stimulating presentation",
        "Fashion":    "fashion editorial style, "
                      "high-end clothing and accessories presentation",
        "Tech":       "consumer electronics advertising style, "
                      "sleek modern technology presentation",
        "Automotive": "automotive advertising style, "
                      "vehicle and transport product presentation",
        "Travel":     "travel and hospitality advertising style, "
                      "destination and experience presentation",
        "Finance":    "financial services advertising style, "
                      "trustworthy professional presentation",
        "Home":       "home goods advertising style, "
                      "domestic lifestyle product presentation",
        "Gaming":     "gaming industry advertising style, "
                      "high-energy entertainment product presentation",
        "Education":  "educational product advertising style, "
                      "learning and growth focused presentation",
    }.get(theme, "professional product advertising style")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SYSTEM PROMPTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SYSTEM_PROMPT = """You are a visual art director for advertising.
Your job is to write detailed image descriptions for synthetic ad images.

The description must encode:
  - The exact product and how it looks
  - The colour palette and background
  - The lighting and atmosphere
  - The emotional mood
  - The visual style appropriate for the target audience

Rules:
  - No people, no faces, no hands, no body parts
  - No brand names, logos, or text in the image
  - No copyright-protected designs
  - Describe ONLY what is visually present
  - Output ONLY valid JSON — no markdown, no explanation"""

SYSTEM_PROMPT_SINGLE = """You are a visual art director for advertising.
Write one detailed image description for a synthetic ad image.
No people. No brand names. No logos. No text in image.
Reply with ONLY a JSON object. Nothing else."""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PROMPT BUILDERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_batch_prompt(rows: List[Dict]) -> str:
    """
    Build batch prompt using full label set.
    Each row gets complete visual brief so the LLM
    produces descriptions that encode all 9 labels visually.
    """
    lines = []
    for i, r in enumerate(rows):
        emotion_vis  = _emotion_visual(
            r.get("emotion", "Joy"),
            r.get("sentiment", "Positive")
        )
        trust_vis    = _trust_visual(r.get("trust_safety", "Safe"))
        audience_vis = _audience_visual(r.get("target_audience", "25-34"))
        colour_vis   = _colour_visual(r.get("dominant_colour", "Blue"))
        theme_ctx    = _theme_context(r.get("theme", ""))
        ad_text      = r.get("text", "")

        text_line = f"\n   Ad copy context : {ad_text}" if ad_text else ""

        lines.append(
            f"{i+1}. Product          : {r.get('object_detected', '')}\n"
            f"   Industry         : {r.get('theme', '')}\n"
            f"   Emotion/Lighting : {emotion_vis}\n"
            f"   Trust style      : {trust_vis}\n"
            f"   Audience style   : {audience_vis}\n"
            f"   Colour/Background: {colour_vis}\n"
            f"   Industry context : {theme_ctx}"
            f"{text_line}"
        )

    rows_block = "\n\n".join(lines)

    return f"""Write {len(rows)} detailed ad image descriptions.

Each description will be used to generate a synthetic advertisement image.
No people, no faces, no hands. No brand names. No text in the image.

CREATIVE BRIEFS:
{rows_block}

OUTPUT FORMAT — JSON array with exactly {len(rows)} objects:
[
  {{
    "id": 1,
    "img_desc": "detailed visual description 20-40 words"
  }}
]

RULES:
- 20-40 words per description
- Describe the product appearance, background colour, lighting, and mood
- No people, no faces, no hands, no body parts
- No brand names, logos, trademarks, or copyrighted elements
- No text, letters, or numbers visible in the described image
- Output ONLY the JSON array"""


def build_single_prompt(row: Dict, variation: int = 0) -> str:
    """
    Build single-row prompt with variation angle.
    Uses full label set for precise visual description.
    """
    angles = [
        "from a straight-on hero shot perspective",
        "from a slight above angle showing context",
        "as a close-up detail shot",
        "in a lifestyle context without people",
        "as a flat lay top-down composition",
        "with dramatic side lighting",
    ]
    angle = angles[variation % len(angles)]

    emotion_vis  = _emotion_visual(
        row.get("emotion", "Joy"),
        row.get("sentiment", "Positive")
    )
    trust_vis    = _trust_visual(row.get("trust_safety", "Safe"))
    audience_vis = _audience_visual(row.get("target_audience", "25-34"))
    colour_vis   = _colour_visual(row.get("dominant_colour", "Blue"))
    theme_ctx    = _theme_context(row.get("theme", ""))
    ad_text      = row.get("text", "")

    text_line = f"\nAd copy context  : {ad_text}" if ad_text else ""

    return f"""Write ONE detailed ad image description {angle}.

CREATIVE BRIEF:
Product          : {row.get('object_detected', '')}
Industry         : {row.get('theme', '')}
Emotion/Lighting : {emotion_vis}
Trust style      : {trust_vis}
Audience style   : {audience_vis}
Colour/Background: {colour_vis}
Industry context : {theme_ctx}{text_line}

The description will be used to generate a synthetic advertisement image.
No people, no faces, no hands. No brand names. No text in the image.

Reply with ONLY this JSON:
{{"img_desc":"your detailed visual description 20 to 40 words here"}}"""


def build_fallback(row: Dict) -> Dict[str, str]:
    """
    Rule-based fallback — assembles description directly
    from label translation helpers without LLM.
    """
    obj      = row.get("object_detected", "product")
    colour   = row.get("dominant_colour", "white")
    emotion  = row.get("emotion", "Joy")
    sentiment= row.get("sentiment", "Positive")
    trust    = row.get("trust_safety", "Safe")
    theme    = row.get("theme", "")

    # Build from helpers
    emotion_vis = _emotion_visual(emotion, sentiment)
    colour_vis  = _colour_visual(colour)

    # Truncate helpers to key phrase only
    lighting = emotion_vis.split(",")[0]
    bg       = colour_vis.split(",")[0]

    desc = (
        f"{obj} product shot, {bg}, "
        f"{lighting}, professional {theme.lower()} advertising style, "
        f"no people, no text, no logos"
    )

    return {"img_desc": desc}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TASK CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

IMG_DESC_TASK = TaskConfig(
    name="img_desc",
    output_columns=["img_desc"],
    primary_column="img_desc",
    min_length=20,
    system_prompt=SYSTEM_PROMPT,
    system_prompt_single=SYSTEM_PROMPT_SINGLE,
    batch_prompt_builder=build_batch_prompt,
    single_prompt_builder=build_single_prompt,
    fallback_builder=build_fallback,
    deduplicate=False,
)