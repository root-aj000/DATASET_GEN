# # # agents/tasks/prompt_task.py
# # """
# # Image generation prompt task — fills "prompt" column.
# # Generates detailed AI image generation prompts based on detected objects, themes, and emotions.
# # """

# # from typing import List, Dict
# # from agents.task_config import TaskConfig


# # SYSTEM_PROMPT = """You are an expert AI image generation prompt writer.
# # Generate detailed, descriptive prompts for AI image generation (DALL-E, Midjourney, Stable Diffusion).
# # Output ONLY valid JSON.
# # Never use colons or apostrophes inside text strings."""

# # SYSTEM_PROMPT_SINGLE = """You are an AI image generation prompt specialist.
# # Write one detailed, vivid image generation prompt.
# # Reply with ONLY a JSON object."""


# # def build_batch_prompt(rows: List[Dict]) -> str:
# #     lines = []
# #     for i, r in enumerate(rows):
# #         context = f"Ad Copy: {r.get('text', '')}" if r.get('text') else ""
# #         lines.append(
# #             f"{i+1}. {r.get('object_detected', '')} | "
# #             f"{r.get('theme', '')} |  {context}"
# #             # f"{r.get('emotion', '')} |  "
# #             # f"{r.get('dominant_colour', '')} | "
# #         )
# #     rows_block = "\n".join(lines)

# #     return f"""Generate {len(rows)} AI image generation prompts.

# # ROWS (format: object | theme | context):
# # {rows_block}

# # OUTPUT FORMAT - JSON array with {len(rows)} objects:
# # [
# #   {{"id":1,"prompt":"detailed image generation prompt here"}},
# #   {{"id":2,"prompt":"another detailed prompt"}}
# # ]

# # RULES:
# # - Each prompt 15-40 words
# # - Include subject, style, lighting.
# # - Be real and prompt must match as per text description
# # - Be specific and visually descriptive and realistic
# # - Output ONLY JSON array"""


# # def build_single_prompt(row: Dict, variation: int = 0) -> str:
# #     styles = [
# #         "photorealistic professional photography",
# #         "cinematic with dramatic lighting",
# #         "minimalist modern aesthetic",
# #         "vibrant colorful artistic style",
# #         "premium product photography",
# #         "editorial magazine quality",
# #     ]
# #     style = styles[variation % len(styles)]

# #     context = f"\nAd Copy Context: {row.get('text', '')}" if row.get('text') else ""

# #     return f"""Create ONE detailed AI image generation prompt in {style}.

# # Subject: {row.get('object_detected', '')}
# # Theme: {row.get('theme', '')}
# # Emotion: {row.get('emotion', '')}
# # Dominant Color: {row.get('dominant_colour', '')}{context}

# # Include in your prompt:
# # - Main subject description
# # - Lighting and atmosphere
# # - Style and artistic direction
# # - Colors and mood
# # - Composition details

# # Reply with ONLY:
# # {{"prompt":"your detailed image generation prompt here"}}"""


# # def build_fallback(row: Dict) -> Dict[str, str]:
# #     pass

# # PROMPT_TASK = TaskConfig(
# #     name="prompt",
# #     output_columns=["prompt"],
# #     primary_column="prompt",
# #     min_length=20,
# #     system_prompt=SYSTEM_PROMPT,
# #     system_prompt_single=SYSTEM_PROMPT_SINGLE,
# #     batch_prompt_builder=build_batch_prompt,
# #     single_prompt_builder=build_single_prompt,
# #     fallback_builder=build_fallback,
# #     deduplicate=False,
# # )

# # agents/tasks/prompt_task.py
# """
# Image generation prompt task — fills "prompt" column.
# Generates detailed AI image generation prompts with text overlay and CTA instructions.
# """

# from typing import List, Dict
# from agents.task_config import TaskConfig


# SYSTEM_PROMPT = """You are an expert AI image generation prompt writer for advertising.
# Generate detailed prompts that include text overlays and call-to-action (CTA) elements.
# Output ONLY valid JSON.
# Never use colons or apostrophes inside text strings."""

# SYSTEM_PROMPT_SINGLE = """You are an AI image generation prompt specialist for ads.
# Write one detailed prompt including text overlay and CTA placement.
# Reply with ONLY a JSON object."""


# def build_batch_prompt(rows: List[Dict]) -> str:
#     lines = []
#     for i, r in enumerate(rows):
#         text = r.get('text', '') or 'No text provided'
#         # cta = r.get('cta', '') or r.get('call_to_action', '') or 'Learn More'
#         lines.append(
#             f"{i+1}. Object: {r.get('object_detected', '')} | "
#             f"Theme: {r.get('theme', '')} | "
#             f"Emotion: {r.get('emotion', '')} | "
#             f"Color: {r.get('dominant_colour', '')} | "
#             f"Text: \"{text}\" | "
#             f"CTA: \"{r.get('cta')}\""
#         )
#     rows_block = "\n".join(lines)

#     return f"""Generate {len(rows)} AI image generation prompts for advertising images.

# ROWS:
# {rows_block}

# OUTPUT FORMAT - JSON array with {len(rows)} objects:
# [
#   {{"id":1,"prompt":"detailed image prompt with text overlay instructions"}},
#   {{"id":2,"prompt":"another detailed prompt"}}
# ]

# RULES:
# - Each prompt 20-50 words
# - Include the exact text to display in the image using quotes
# - Specify CTA button style and placement
# - Describe typography style (font style, size emphasis, color)
# - Include subject, lighting, mood, composition
# - Mention text placement (top, center, bottom, left, right)
# - Ensure text is readable against background
# - Output ONLY JSON array

# EXAMPLE PROMPT STRUCTURE:
# "[Subject description], [lighting/mood], with text overlay saying [exact text] in [font style] at [position], [CTA button description] saying [CTA text], [color scheme], [style]"
# """


# def build_single_prompt(row: Dict, variation: int = 0) -> str:
#     styles = [
#         "modern minimalist design",
#         "bold and vibrant advertising style",
#         "elegant premium aesthetic",
#         "dynamic social media ad style",
#         "clean corporate design",
#         "eye-catching banner style",
#     ]
#     style = styles[variation % len(styles)]

#     text = row.get('text', '') or 'Your Message Here'
#     cta = row.get('cta', '') or row.get('call_to_action', '') or 'Learn More'

#     return f"""Create ONE detailed AI image generation prompt in {style}.

# Subject: {row.get('object_detected', '')}
# Theme: {row.get('theme', '')}
# Emotion: {row.get('emotion', '')}
# Dominant Color: {row.get('dominant_colour', '')}

# TEXT TO DISPLAY IN IMAGE: "{text}"
# CTA BUTTON TEXT: "{cta}"

# Your prompt MUST include:
# 1. Main subject and background description
# 2. Lighting and atmosphere
# 3. Text overlay with exact text: "{text}"
# 4. Typography style (bold, elegant, modern, etc.)
# 5. Text placement (top, center, bottom)
# 6. CTA button with text: "{cta}"
# 7. CTA button style and position
# 8. Color scheme ensuring text readability

# Reply with ONLY:
# {{"prompt":"your detailed image generation prompt here"}}"""


# def build_fallback(row: Dict) -> Dict[str, str]:
#     obj = row.get("object_detected", "product")
#     color = row.get("dominant_colour", "")
#     theme = row.get("theme", "")
#     emotion = row.get("emotion", "")
#     text = row.get("text", "") or "Your Message Here"
#     cta = row.get("cta", "") or row.get("call_to_action", "") or "Learn More"

#     parts = [obj]

#     mood_map = {
#         "Joy": "bright cheerful atmosphere, warm lighting",
#         "Anger": "bold dramatic scene, high contrast",
#         "Trust": "clean professional look, soft lighting",
#         "Excitement": "vibrant dynamic composition",
#         "Fear": "dramatic moody atmosphere",
#         "Surprise": "striking eye-catching composition",
#         "Sadness": "muted tones, gentle lighting",
#         "Anticipation": "focused detailed clarity"
#     }

#     if emotion in mood_map:
#         parts.append(mood_map[emotion])

#     if theme:
#         parts.append(f"{theme.lower()} theme")

#     if color and color.lower() not in ['none', 'mixed', 'unknown', '']:
#         parts.append(f"{color.lower()} color scheme")

#     # Add text overlay instruction
#     parts.append(f'with bold text overlay saying "{text}" centered')
    
#     # Add CTA instruction
#     parts.append(f'CTA button at bottom saying "{cta}" in contrasting color')
    
#     # Add style
#     parts.append("professional advertising design, high resolution")

#     prompt = ", ".join(parts)

#     return {"prompt": prompt}


# PROMPT_TASK = TaskConfig(
#     name="prompt",
#     output_columns=["prompt"],
#     primary_column="prompt",
#     min_length=30,
#     system_prompt=SYSTEM_PROMPT,
#     system_prompt_single=SYSTEM_PROMPT_SINGLE,
#     batch_prompt_builder=build_batch_prompt,
#     single_prompt_builder=build_single_prompt,
#     fallback_builder=build_fallback,
#     deduplicate=False,
# )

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
- EMOTION through lighting and mood
- THEME context in styling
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
            f"EMOTION: {r.get('emotion', '')} | "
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
3. EMOTION - Lighting and mood (Joy=warm bright, Excitement=dynamic, Trust=soft even)
4. THEME - Visual style (Food=appetizing, Tech=sleek, Fashion=elegant)
5. AD TEXT - Scene feeling based on message context

PROMPT STRUCTURE:
[Product with details], [COLOR background], [EMOTION lighting], [THEME style], [TEXT mood], clean space for headline, CTA area, quality tags

EXAMPLE:
Input: Pizza | Red | Joy | Food | "Gather friends for happiness"
Output: "Hot fresh pizza with melty cheese and crispy crust, steam rising, solid red background, bright warm golden lighting, appetizing food photography style, friendly gathering atmosphere, product floating with soft shadow, clean space at top for text, CTA area bottom right, 8k detailed"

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


def build_fallback(row: Dict) -> Dict[str, str]:
    """Generate a fallback prompt using row data."""
    obj = row.get("object_detected", "product")
    color = row.get("dominant_colour", "white") or "white"
    emotion = row.get("emotion", "Joy")
    theme = row.get("theme", "")
    text = row.get("text", "") or "Your message here"
    
    # Map emotions to lighting/mood descriptions
    emotion_map = {
        "Joy": "bright warm lighting, cheerful atmosphere",
        "Anger": "dramatic high-contrast lighting, bold mood",
        "Trust": "soft even lighting, professional calm atmosphere",
        "Excitement": "dynamic vibrant lighting, energetic mood",
        "Fear": "moody low-key lighting, mysterious atmosphere",
    }
    lighting = emotion_map.get(emotion, "balanced professional lighting")
    
    # Map themes to style descriptions
    theme_map = {
        "Food": "appetizing food photography style, fresh and inviting",
        "Fashion": "elegant fashion photography, stylish composition",
        "Tech": "sleek modern tech aesthetic, clean lines",
        "Automotive": "dynamic automotive photography, powerful presence",
        "Travel": "inviting travel photography, sense of adventure",
        "Finance": "professional financial imagery, trustworthy feel",
        "Home": "cozy home lifestyle photography, warm and welcoming",
        "Gaming": "energetic gaming aesthetic, bold colors",
        "Education": "clean educational imagery, focused and clear",
    }
    style = theme_map.get(theme, "professional commercial photography style")
    
    # Build the prompt
    prompt = f"{obj} as the hero product with detailed textures and appealing presentation, solid {color} background, {lighting}, {style}, clean space for text overlay saying \"{text}\", area for CTA button, commercial advertising quality, 8k detailed"
    
    return {"prompt": prompt}


PROMPT_TASK = TaskConfig(
    name="prompt",
    output_columns=["prompt"],
    primary_column="prompt",
    min_length=10,
    system_prompt=SYSTEM_PROMPT,
    system_prompt_single=SYSTEM_PROMPT_SINGLE,
    batch_prompt_builder=build_batch_prompt,
    single_prompt_builder=build_single_prompt,
    fallback_builder=build_fallback,
    deduplicate=False,
)