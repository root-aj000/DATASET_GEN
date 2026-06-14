# agents/tasks/background_prompt_task.py
"""
Background-only image generation prompt task — fills "background_prompt" column.

PURPOSE:
  Generates prompts for MINIMAL, REALISTIC ADVERTISEMENT BACKGROUNDS ONLY — no products, no objects.
  Creates clean studio gradients and professional lighting layouts ready for compositing.
  
  This is a SEPARATE generation pass from the main product image.
  The background encodes all the label signals through color harmony, lighting,
  subtle shadows, and professional studio compositions.
"""

from typing import List, Dict
from agents.task_config import TaskConfig


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  BACKGROUND DESIGN COMPONENT BUILDERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _layout_structure(attention: str, color: str) -> str:
    """
    Generate minimal, high-end studio layout structures based on attention score.
    Focuses on empty space, lighting gradients, and realistic advertisement backdrops.
    """
    layouts = {
        "High": (
            f"premium solid {color} studio cyclorama, "
            f"smooth seamless wall-to-floor backdrop, "
            f"subtle central spotlight focus, "
            f"large empty center space for product placement"
        ),
        "Medium": (
            f"clean professional {color} studio wall, "
            f"soft linear gradient transition from dark to light, "
            f"gentle balanced exposure, "
            f"empty center space for product placement"
        ),
        "Low": (
            f"minimalist soft {color} backdrop, "
            f"very subtle flat pastel tone, "
            f"diffused atmospheric ambient light, "
            f"uncluttered empty center space for product placement"
        ),
    }
    return layouts.get(attention, layouts["Medium"])


def _emotion_design(emotion: str, color: str) -> str:
    """
    Emotion-driven background lighting and tone.
    Sets the mood using light qualities rather than busy abstract shapes.
    """
    designs = {
        "Joy": (
            f"cheerful warm {color} lighting, "
            f"gentle uplifting atmospheric glow, "
            f"soft warm color temperature, welcoming ambiance"
        ),
        "Anger": (
            f"dramatic high-contrast dark {color} tones, "
            f"stark directional side lighting, "
            f"deep sharp shadows, bold dynamic contrast"
        ),
        "Trust": (
            f"clean reliable {color} studio presentation, "
            f"perfectly balanced and symmetrical soft lighting, "
            f"pristine uniform exposure, professional polish"
        ),
        "Excitement": (
            f"vibrant energetic {color} tones, "
            f"vivid modern lighting accents, "
            f"bright dynamic glow, high-end commercial style"
        ),
        "Fear": (
            f"moody mysterious dark {color} vignette, "
            f"low-key lighting depth, "
            f"subtle shadow transitions, atmospheric suspense"
        ),
    }
    return designs.get(emotion, designs["Trust"])


def _sentiment_grading(sentiment: str) -> str:
    """
    Sentiment-driven color grading, depth, and clean finish.
    """
    grading = {
        "Positive": (
            "clean vibrant color grading, "
            "warm ambient highlights, "
            "bright professional catalog presentation"
        ),
        "Negative": (
            "subtle muted color tones, "
            "cool moody lighting highlights, "
            "understated dramatic atmospheric depth"
        ),
        "Neutral": (
            "natural balanced color grading, "
            "even white-balanced studio light, "
            "realistic standard commercial exposure"
        ),
    }
    return grading.get(sentiment, grading["Neutral"])


def _theme_patterns(theme: str) -> str:
    """
    Theme-specific ambient lighting, environmental shadows, and physical textures.
    Replaces busy vectors/grids with real photographic background treatments.
    """
    patterns = {
        "Food": (
            "subtle out-of-frame window shadow cast on the wall, "
            "warm inviting kitchen air feel, soft focus background depth"
        ),
        "Fashion": (
            "high-end solid fabric texture backdrop, "
            "soft editorial studio lighting, "
            "minimalist luxurious boutique aesthetic"
        ),
        "Tech": (
            "sleek ultra-smooth matte finish, "
            "modern clean sophisticated surface, "
            "precise subtle linear light reflection"
        ),
        "Automotive": (
            "cinematic low-key background glow, "
            "subtle industrial atmosphere, "
            "dramatic high-contrast dark studio walls"
        ),
        "Travel": (
            "airy open atmosphere, "
            "soft natural sky-like horizon gradient, "
            "gentle outdoor-style lighting depth"
        ),
        "Finance": (
            "corporate executive solid background, "
            "clean uniform neutral color tones, "
            "highly professional polished layout"
        ),
        "Home": (
            "cozy domestic room shadow, "
            "comfortable warm residential lighting transition, "
            "inviting interior feel"
        ),
        "Gaming": (
            "subtle neon back-glow effect, "
            "modern deep dark studio background, "
            "high-contrast gaming room atmosphere"
        ),
        "Education": (
            "organized clean layout, "
            "balanced natural soft illumination, "
            "clutter-free presentation backdrop"
        ),
    }
    return patterns.get(theme, "clean commercial studio presentation")


def _audience_aesthetic(audience: str) -> str:
    """
    Audience design aesthetics focusing on contemporary, realistic ad presentation styles.
    """
    aesthetics = {
        "18-24": (
            "modern trend-conscious soft gradient, "
            "vibrant youthful color palette, "
            "contemporary commercial studio polish"
        ),
        "25-34": (
            "sleek minimalist sophistication, "
            "understated high-end design, "
            "contemporary professional backdrop"
        ),
        "35-44": (
            "sophisticated premium catalog finish, "
            "elegant seamless presentation, "
            "upscale professional execution"
        ),
        "45-54": (
            "classic timeless solid backdrop, "
            "understated elegant presentation, "
            "refined subtle background quality"
        ),
        "55-64": (
            "traditional conservative plain backdrop, "
            "clean established professional composition, "
            "classic commercial elegance"
        ),
        "65+": (
            "simple clean high-contrast backdrop, "
            "uncluttered solid plain surface, "
            "straightforward studio presentation"
        ),
    }
    return aesthetics.get(audience, aesthetics["25-34"])


def _trust_treatment(trust: str) -> str:
    """
    Clean execution finish for safety and trust.
    """
    treatments = {
        "Safe": (
            "meticulously clean polished wall, "
            "perfectly symmetric balanced composition, "
            "flawless studio backdrop"
        ),
        "Unsafe": (
            "raw industrial texture background, "
            "unconventional moody dramatic shadows, "
            "edgy artistic execution"
        ),
        "Questionable": (
            "subtle mysterious light transitions, "
            "unconventional contrasting shadow shapes, "
            "creative experimental studio design"
        ),
    }
    return treatments.get(trust, treatments["Safe"])


def _ctr_urgency(ctr: str) -> str:
    """
    Spotlight/contrast accents to guide immediate attention.
    """
    urgencies = {
        "High": (
            "crisp bold contrast, "
            "defined professional central spotlight, "
            "focused attention on the placement area"
        ),
        "Medium": (
            "soft gentle contrast, "
            "comfortably balanced light transition, "
            "approachable presentation styling"
        ),
        "Low": (
            "passive flat lighting, "
            "highly subtle smooth backdrop, "
            "understated plain presentation"
        ),
    }
    return urgencies.get(ctr, urgencies["Medium"])


def _shares_optimization(shares: str) -> str:
    """
    Shareability design accents.
    """
    optimizations = {
        "High": (
            "modern catalog aesthetic, "
            "clean Instagram-ready commercial polish, "
            "visually striking clean presentation"
        ),
        "Medium": (
            "standard professional social-friendly presentation, "
            "broadly appealing solid design, "
            "clean balanced finish"
        ),
        "Low": (
            "minimalistic targeted background design, "
            "quiet selective presentation style"
        ),
    }
    return optimizations.get(shares, optimizations["Medium"])


def _background_negative_prompt() -> str:
    """
    Strict negative prompt specifically for minimal, photographic backgrounds.
    Excludes abstract shapes, lines, circles, and graphic design clutter.
    """
    return (
        "geometric shapes, abstract circles, lines, dots, stripes, "
        "diagonal slashes, wavy lines, overlapping frames, graphic patterns, "
        "vectors, diagrams, flat vector art, drawings, sketches, "
        "products, objects, items, people, faces, hands, "
        "text, letters, words, numbers, logos, brands, "
        "photographs of realistic objects, furniture, devices, "
        "food items, vehicles, animals, plants, buildings, "
        "landscapes, recognizable items, "
        "cluttered, messy, busy, amateur, "
        "low quality, blurry, distorted"
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SYSTEM PROMPTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SYSTEM_PROMPT = """You are an expert commercial advertising photographer specializing in 
clean studio backdrops for product compositing.

Your job is to convert advertisement labels into high-end, clean, and minimal
SD prompts for BACKGROUND-ONLY generation (no products, no objects).

The backgrounds must:
  - Be realistic photographic studio backdrops (seamless walls, cycloramas, coves)
  - Be absolutely minimalist to let the future product stand out
  - Have a clearly defined empty center space for product placement
  - Utilize soft gradients, professional spotlighting, and gentle shadows
  
Rules:
  - NEVER generate or mention abstract graphic design shapes (no lines, circles, patterns, grids)
  - NO products, objects, people, text, or clutter of any kind
  - Focus purely on lighting quality, color harmony, and seamless backdrops
  - Keep prompts under 60 words
  - Use comma-separated descriptive phrases
  - Output ONLY valid JSON — no markdown"""

SYSTEM_PROMPT_SINGLE = """You are a professional ad photographer.
Convert the labels into a minimal, clean, and professional SD background prompt.
No products, no objects, no abstract lines or shapes. Plain, high-end studio gradients only.
Reply with ONLY a JSON object."""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PROMPT BUILDERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_batch_prompt(rows: List[Dict]) -> str:
    """
    Build batch background prompts from label sets.
    """
    lines = []
    for i, r in enumerate(rows):
        color     = (r.get("dominant_colour") or "white").lower()
        attention = r.get("attention_score", "Medium")
        emotion   = r.get("emotion", "Joy")
        sentiment = r.get("sentiment", "Positive")
        theme     = r.get("theme", "")
        audience  = r.get("target_audience", "25-34")
        trust     = r.get("trust_safety", "Safe")
        ctr       = r.get("predicted_ctr", "Medium")
        shares    = r.get("likelihood_shares", "Medium")

        layout     = _layout_structure(attention, color)
        emo_design = _emotion_design(emotion, color)
        sent_grade = _sentiment_grading(sentiment)
        theme_pat  = _theme_patterns(theme)
        aud_aes    = _audience_aesthetic(audience)
        trust_treat= _trust_treatment(trust)
        ctr_urg    = _ctr_urgency(ctr)
        shares_opt = _shares_optimization(shares)

        lines.append(
            f"{i+1}. LAYOUT     : {layout}\n"
            f"   EMOTION    : {emo_design}\n"
            f"   SENTIMENT  : {sent_grade}\n"
            f"   THEME      : {theme_pat}\n"
            f"   AUDIENCE   : {aud_aes}\n"
            f"   TRUST      : {trust_treat}\n"
            f"   CTR        : {ctr_urg}\n"
            f"   SHARES     : {shares_opt}"
        )

    rows_block = "\n\n".join(lines)
    negative   = _background_negative_prompt()

    return f"""Convert {len(rows)} label sets into background-only SD prompts.

Each prompt must:
  1. Combine the color and lighting cues into a minimalist photographic background
  2. Create a clean, seamless, commercial studio cyclorama layout
  3. Include "empty center space for product placement"
  4. Be under 60 words
  5. Focus entirely on light and color, NEVER include vector shapes or geometric graphics
  6. Avoid everything listed in NEGATIVE

INPUTS:
{rows_block}

NEGATIVE (never include): {negative}

OUTPUT FORMAT — JSON array with exactly {len(rows)} objects:
[
  {{
    "id": 1,
    "background_prompt": "your background design prompt here"
  }}
]

RULES:
- Under 60 words per prompt
- Comma-separated descriptor style
- Photographic studio backdrops only (gradients, seamless walls, spotlights)
- NO products, objects, graphic shapes, or geometric lines
- Include "empty center space for product"
- Output ONLY the JSON array"""


def build_single_prompt(row: Dict, variation: int = 0) -> str:
    """
    Build single background prompt with optional variation.
    """
    color     = (row.get("dominant_colour") or "white").lower()
    attention = row.get("attention_score", "Medium")
    emotion   = row.get("emotion", "Joy")
    sentiment = row.get("sentiment", "Positive")
    theme     = row.get("theme", "")
    audience  = row.get("target_audience", "25-34")
    trust     = row.get("trust_safety", "Safe")
    ctr       = row.get("predicted_ctr", "Medium")
    shares    = row.get("likelihood_shares", "Medium")

    layout     = _layout_structure(attention, color)
    emo_design = _emotion_design(emotion, color)
    sent_grade = _sentiment_grading(sentiment)
    theme_pat  = _theme_patterns(theme)
    aud_aes    = _audience_aesthetic(audience)
    trust_treat= _trust_treatment(trust)
    ctr_urg    = _ctr_urgency(ctr)
    shares_opt = _shares_optimization(shares)
    negative   = _background_negative_prompt()

    return f"""Convert these labels into a background-only SD prompt.

LAYOUT STRUCTURE : {layout}
EMOTION DESIGN   : {emo_design}
SENTIMENT GRADE  : {sent_grade}
THEME PATTERNS   : {theme_pat}
AUDIENCE STYLE   : {aud_aes}
TRUST TREATMENT  : {trust_treat}
CTR URGENCY      : {ctr_urg}
SHARES OPTIMIZATION: {shares_opt}
NEGATIVE (exclude): {negative}

Requirements:
- Under 60 words
- Combine colors and lighting into a single, seamless, minimalist commercial studio backdrop
- Include "empty center space for product placement"
- Highly professional, realistic, photographic elements only (NO graphic shapes/patterns)
- Comma-separated descriptor style

Reply with ONLY this JSON:
{{"background_prompt":"your background design prompt here"}}"""


def build_fallback(row: Dict) -> Dict[str, str]:
    color = (row.get("dominant_colour") or "white").lower()
    return {
        "background_prompt": (
            f"minimalist clean {color} studio backdrop, "
            f"seamless wall-to-floor cyclorama, "
            f"subtle central spotlight, soft shadows, "
            f"empty center space for product placement"
        )
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TASK CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

BACKGROUND_PROMPT_TASK = TaskConfig(
    name="bg_prompt",
    output_columns=["background_prompt"],
    primary_column="background_prompt",
    min_length=30,
    system_prompt=SYSTEM_PROMPT,
    system_prompt_single=SYSTEM_PROMPT_SINGLE,
    batch_prompt_builder=build_batch_prompt,
    single_prompt_builder=build_single_prompt,
    fallback_builder=build_fallback,
    deduplicate=False,
)