# agents/tasks/text_task.py
"""
Text generation task — fills "text" and "keywords" columns.

DESIGN PHILOSOPHY:
  Every label that was carefully derived in skeleton.py must be
  reflected in the generated text. The text is the linguistic
  materialisation of the creative brief (the label set).

  Labels used in text generation:
    theme            → vocabulary, industry context
    object_detected  → the specific product/item
    sentiment        → overall tone (positive/negative/neutral)
    emotion          → the specific feeling to evoke
    trust_safety     → how bold/honest/alarming the claims are
    target_audience  → who the text speaks to (age group voice)
    dominant_colour  → subtle atmospheric reference
    call_to_action   → the CTA phrase if not "None"
    monetary_mention → price/discount if not "None"
"""

from typing import List, Dict
from agents.task_config import TaskConfig


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TRANSLATION HELPERS
#  Convert raw label values into natural language
#  instructions for the LLM
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _trust_instruction(trust: str) -> str:
    return {
        "Safe":         "Make honest, factual, credible claims. "
                        "No exaggeration.",
        "Questionable": "Use mildly exaggerated claims and superlatives. "
                        "Sound bold but not alarming.",
        "Unsafe":       "Use strong urgency, fear of missing out, or "
                        "exaggerated promises. Sound persuasive and intense.",
    }.get(trust, "")


def _audience_instruction(audience: str) -> str:
    return {
        "18-24": "Write in a casual, energetic, modern voice. "
                 "Use short punchy words. Appeal to trends and identity.",
        "25-34": "Write in a confident, aspirational voice. "
                 "Appeal to lifestyle upgrades and career success.",
        "35-44": "Write in a balanced, quality-focused voice. "
                 "Appeal to value, reliability, and family.",
        "45-54": "Write in a trustworthy, professional voice. "
                 "Appeal to experience, security, and practicality.",
        "55-64": "Write in a clear, warm, reassuring voice. "
                 "Appeal to comfort, health, and peace of mind.",
        "65+":   "Write in a simple, friendly, respectful voice. "
                 "Appeal to ease of use, safety, and well-being.",
    }.get(audience, "")


def _emotion_instruction(emotion: str, sentiment: str) -> str:
    mapping = {
        ("Joy",        "Positive"): "Radiate warmth, happiness, and delight. "
                                    "The reader should feel uplifted.",
        ("Joy",        "Neutral"):  "Convey quiet contentment and everyday pleasure.",
        ("Anger",      "Negative"): "Channel frustration with the status quo. "
                                    "The product is the solution to something broken.",
        ("Anger",      "Neutral"):  "Express mild dissatisfaction and the promise "
                                    "of something better.",
        ("Trust",      "Positive"): "Project confidence, reliability, and safety. "
                                    "The reader should feel secure.",
        ("Trust",      "Neutral"):  "Convey quiet dependability and steady quality.",
        ("Excitement", "Positive"): "Build energy, anticipation, and enthusiasm. "
                                    "Make the reader feel something big is coming.",
        ("Excitement", "Neutral"):  "Create intrigue and curiosity without "
                                    "overselling.",
        ("Fear",       "Negative"): "Highlight a real risk or problem the reader "
                                    "faces. The product is the protection.",
    }
    return mapping.get(
        (emotion, sentiment),
        f"Evoke {emotion.lower()} in a {sentiment.lower()} tone."
    )


def _cta_instruction(cta: str) -> str:
    if not cta or cta == "None":
        return ""
    return f'End with or naturally include the phrase "{cta}".'


def _monetary_instruction(monetary: str) -> str:
    if not monetary or monetary == "None":
        return ""
    return f"Naturally mention the offer or price: {monetary}."


def _colour_atmosphere(colour: str) -> str:
    """
    Subtle atmospheric hint from dominant colour.
    Not 'the product is red' but 'the feeling is bold and urgent'.
    """
    return {
        "Red":    "The atmosphere is bold, urgent, and passionate.",
        "Orange": "The atmosphere is warm, energetic, and inviting.",
        "Yellow": "The atmosphere is bright, optimistic, and cheerful.",
        "Blue":   "The atmosphere is calm, trustworthy, and professional.",
        "Green":  "The atmosphere is fresh, natural, and healthy.",
        "Black":  "The atmosphere is premium, sophisticated, and powerful.",
        "White":  "The atmosphere is clean, minimal, and pure.",
        "Grey":   "The atmosphere is neutral, balanced, and understated.",
        "Brown":  "The atmosphere is warm, earthy, and grounded.",
        "Purple": "The atmosphere is creative, luxurious, and distinctive.",
    }.get(colour, "")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SYSTEM PROMPTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SYSTEM_PROMPT = """You are an expert advertising copywriter.
You write concise, emotionally resonant ad copy that precisely
matches a given creative brief.

Your output must:
  - Reflect the exact emotion, sentiment, and trust level specified
  - Speak directly to the specified target audience
  - Sound like a real advertisement for the specified industry
  - NEVER mention any brand names, company names, or trademarked terms
  - NEVER use colons (:) or apostrophes inside string values
  - Output ONLY valid JSON — no explanation, no markdown"""

SYSTEM_PROMPT_SINGLE = """You are an expert advertising copywriter.
Write ONE precise ad copy line that matches the creative brief exactly.
Reply with ONLY a JSON object. Nothing else. No markdown. No explanation."""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PROMPT BUILDERS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_batch_prompt(rows: List[Dict]) -> str:
    """
    Build batch prompt using the full label set.
    Each row gets a rich creative brief so the LLM
    produces text that genuinely reflects all 9 labels.
    """
    lines = []
    for i, r in enumerate(rows):

        # Build the constraint string for this row
        trust_inst    = _trust_instruction(r.get("trust_safety", "Safe"))
        audience_inst = _audience_instruction(r.get("target_audience", "25-34"))
        emotion_inst  = _emotion_instruction(
            r.get("emotion", "Joy"),
            r.get("sentiment", "Positive")
        )
        colour_inst   = _colour_atmosphere(r.get("dominant_colour", "Blue"))
        cta_inst      = _cta_instruction(r.get("call_to_action", "None"))
        money_inst    = _monetary_instruction(r.get("monetary_mention", "None"))

        # Combine all constraints into one dense brief
        brief_parts = [
            emotion_inst,
            trust_inst,
            audience_inst,
            colour_inst,
        ]
        if cta_inst:
            brief_parts.append(cta_inst)
        if money_inst:
            brief_parts.append(money_inst)

        brief = " ".join(p for p in brief_parts if p)

        lines.append(
            f"{i+1}. "
            f"[{r.get('theme','')} | {r.get('object_detected','')} | "
            f"{r.get('emotion','')} | {r.get('sentiment','')} | "
            f"Audience:{r.get('target_audience','')} | "
            f"Trust:{r.get('trust_safety','')}]\n"
            f"   Brief: {brief}"
        )

    rows_block = "\n".join(lines)

    return f"""Generate {len(rows)} ad copy lines from these creative briefs.

BRIEFS:
{rows_block}

OUTPUT FORMAT — JSON array with exactly {len(rows)} objects:
[
  {{
    "id": 1,
    "text": "Your ad copy here 8 to 15 words",
    "keywords": "keyword1 keyword2 keyword3 keyword4"
  }}
]

STRICT RULES:
- "text" must be 8-15 words
- "keywords" must be 3-5 single words, space-separated, no punctuation
- Match the emotion, sentiment, trust level, and audience voice EXACTLY
- No brand names, no company names, no trademarked terms
- No colons or apostrophes inside any string value
- Output ONLY the JSON array — nothing before or after it"""


def build_single_prompt(row: Dict, variation: int = 0) -> str:
    """
    Build single-row prompt with variation angle.
    Uses full label set for precise text generation.
    """
    angles = [
        "focusing on the core benefit",
        "emphasizing urgency and scarcity",
        "highlighting superior quality",
        "making a strong emotional appeal",
        "using an implied social proof angle",
        "opening with a provocative question",
    ]
    angle = angles[variation % len(angles)]

    # Full creative brief
    trust_inst    = _trust_instruction(row.get("trust_safety", "Safe"))
    audience_inst = _audience_instruction(row.get("target_audience", "25-34"))
    emotion_inst  = _emotion_instruction(
        row.get("emotion", "Joy"),
        row.get("sentiment", "Positive")
    )
    colour_inst   = _colour_atmosphere(row.get("dominant_colour", "Blue"))
    cta_inst      = _cta_instruction(row.get("call_to_action", "None"))
    money_inst    = _monetary_instruction(row.get("monetary_mention", "None"))

    cta_line   = f"\nCTA instruction    : {cta_inst}"   if cta_inst   else ""
    money_line = f"\nMonetary instruction: {money_inst}" if money_inst else ""

    return f"""Write ONE ad copy line {angle}.

CREATIVE BRIEF:
  Industry         : {row.get('theme', '')}
  Product          : {row.get('object_detected', '')}
  Emotion to evoke : {row.get('emotion', '')}
  Sentiment        : {row.get('sentiment', '')}
  Trust level      : {row.get('trust_safety', '')}
  Target audience  : {row.get('target_audience', '')}
  Colour atmosphere: {row.get('dominant_colour', '')}

WRITING INSTRUCTIONS:
  Emotion   : {emotion_inst}
  Trust     : {trust_inst}
  Audience  : {audience_inst}
  Atmosphere: {colour_inst}{cta_line}{money_line}

OUTPUT — reply with ONLY this JSON object:
{{"text":"your ad copy 8 to 15 words here","keywords":"keyword1 keyword2 keyword3"}}

RULES:
- 8-15 words in text
- 3-5 keywords, space-separated
- No brand names
- No colons or apostrophes in string values"""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  FALLBACK BUILDER
#  Used when LLM fails after all retries.
#  Must still reflect the full label set.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_fallback(row: Dict) -> Dict[str, str]:
    pass


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TASK CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TEXT_TASK = TaskConfig(
    name="text",
    output_columns=["text", "keywords"],
    primary_column="text",
    min_length=8,
    system_prompt=SYSTEM_PROMPT,
    system_prompt_single=SYSTEM_PROMPT_SINGLE,
    batch_prompt_builder=build_batch_prompt,
    single_prompt_builder=build_single_prompt,
    fallback_builder=build_fallback,
    deduplicate=False,
)