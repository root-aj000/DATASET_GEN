
# agents/tasks/prompt_task.py
"""
Image generation prompt task — fills "prompt" column.
Generates creative, visually compelling AI image prompts for advertising.
"""

from typing import List, Dict
from agents.task_config import TaskConfig


SYSTEM_PROMPT = """You are a creative director specializing in AI image generation for advertising.
Create visually stunning prompts that incorporate ALL these elements:
- OBJECT as the hero product with appealing details
- DOMINANT COLOR as the main background
- TEXT context for scene feeling
Output ONLY valid JSON.
Never use colons or apostrophes inside text strings."""

SYSTEM_PROMPT_SINGLE = """You are a creative director for AI-generated advertising visuals.
Create a prompt incorporating object, color, emotion, theme, and text context.
Reply with ONLY a JSON object."""


def build_batch_prompt(rows: List[Dict]) -> str:
    lines = []
    for i, r in enumerate(rows):
        lines.append(
            f"{i+1}. PRODUCT: {r.get('object_detected', '')} | "
            f"BACKGROUND: {r.get('dominant_colour', 'white')} | "
            # f"EMOTION: {r.get('emotion', '')} | "
            f"THEME: {r.get('theme', '')} | "
            f"AD TEXT: \"{r.get('text', '')}\""
        )
    rows_block = "\n".join(lines)

    return f"""Create {len(rows)} advertising image prompts using ALL elements.

ROWS:
{rows_block}

OUTPUT FORMAT:
[
  {{"id":1,"prompt":"your prompt"}},
  {{"id":2,"prompt":"another prompt"}}
]

USE ALL ELEMENTS:
1. PRODUCT - Hero element with textures, details, appeal
2. BACKGROUND - Dominant color as solid/gradient background
3. THEME - Visual style (Food=appetizing, Tech=sleek, Fashion=elegant)
4. AD TEXT - Scene feeling based on message context

PROMPT STRUCTURE:
[Product with details], [COLOR background],  clean space for headline, CTA area, quality tags

prompt should be simple accurate and precious for low end models like flux-1, codeview, 
Output ONLY JSON array."""


def build_single_prompt(row: Dict, variation: int = 0) -> str:
    obj = row.get('object_detected', 'product')
    color = row.get('dominant_colour', 'white') or 'white'
    emotion = row.get('emotion', 'Joy')
    theme = row.get('theme', '')
    text = row.get('text', '')

    return f"""Create ONE advertising image prompt using ALL elements.

PRODUCT: {obj}
BACKGROUND COLOR: {color}
EMOTION: {emotion}
THEME: {theme}
AD TEXT: "{text}"

INCLUDE ALL:
1. {obj} as hero with appealing details (textures, steam, shine, freshness)
2. Solid/gradient {color} background (dominant, 50-60% of image)
3. {emotion} mood through lighting (Joy=warm, Excitement=dynamic, Trust=soft)
4. {theme} visual style
5. Scene feeling from ad text context

Leave clean space for text overlay and CTA button.

Reply with ONLY:
{{"prompt":"your prompt here"}}"""


def build_fallback():
   pass

PROMPT_TASK = TaskConfig(
    name="prompt",
    output_columns=["prompt"],
    primary_column="prompt",
    min_length=20,
    system_prompt=SYSTEM_PROMPT,
    system_prompt_single=SYSTEM_PROMPT_SINGLE,
    batch_prompt_builder=build_batch_prompt,
    single_prompt_builder=build_single_prompt,
    fallback_builder=build_fallback,
    deduplicate=False,
)