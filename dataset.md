# Dataset Generation — README

---

## Overview

This document explains the design philosophy, architecture, and methodology behind the synthetic advertising dataset used to train the multi-modal ad analysis model. The dataset was built entirely from scratch without scraping any real-world data, brand content, or proprietary images.

---

## Why Build A Synthetic Dataset?

Real advertising datasets are either:
- **Proprietary** — owned by ad platforms (Google, Meta) and not publicly available
- **Incomplete** — missing ground truth labels for subjective attributes like emotion or trust
- **Biased** — over-represented by certain industries, demographics, or platforms
- **Legally restricted** — brand logos, copyrighted images, and user data cannot be freely used

A fully synthetic dataset solves all of these problems:

```
✅ Full control over label distributions
✅ No copyright or privacy issues
✅ Ground truth is exact — no human annotation error
✅ Reproducible — same seed = same dataset
✅ Scalable — generate any size on demand
✅ Balanced — no demographic or industry bias by design
```

---

## Dataset Structure

### What Each Row Represents

Each row in the dataset represents **one synthetic advertisement** consisting of:

```
├── An image         (synthetically generated visual)
├── Ad text          (synthetically generated copy)
└── 9 labels         (describing properties of the ad)
```

### The 9 Label Attributes

| Attribute | Type | Classes | Description |
|---|---|---|---|
| `theme` | Independent | 9 | Industry/category of the ad |
| `sentiment` | Independent | 3 | Overall emotional tone |
| `emotion` | Derived | 5 | Primary emotion conveyed |
| `dominant_colour` | Derived | 10 | Main colour palette |
| `trust_safety` | Derived | 3 | How trustworthy/safe the ad is |
| `target_audience` | Derived | 6 | Age group the ad targets |
| `attention_score` | Derived | 3 | Predicted viewer attention level |
| `predicted_ctr` | Derived | 3 | Predicted click-through rate |
| `likelihood_shares` | Derived | 3 | Predicted social share likelihood |

---

## Core Design Principle: Labels Must Cause Content

The most important design decision in this dataset is the direction of causality:

```
WRONG approach:
  Generate image → Generate text → Assign labels independently
  Result: Labels have zero relationship to content
          Model cannot learn anything meaningful

CORRECT approach:
  Decide labels first → Generate image FROM labels → Generate text FROM labels
  Result: Content is caused by labels
          Model can learn real signal from image and text
```

Every piece of content in this dataset was generated **after** all labels were decided. The labels act as a creative brief that fully constrains what the image and text must look like.

---

## Label Architecture: Independent vs Derived

### Why This Distinction Matters

If all 9 labels were assigned independently, the dataset would have a quality score near 0% — no pair of attributes would be statistically correlated, meaning the model could not use any one label to inform another. This is the equivalent of training on pure noise.

Instead, we split labels into two categories:

### Independent Labels (3)

These are chosen freely with no constraints from other labels:

```
theme      — What industry is this ad for?
             9 classes, perfectly balanced (360 rows each)
             Food, Fashion, Tech, Automotive, Travel,
             Finance, Home, Gaming, Education

sentiment  — What is the overall emotional tone?
             3 classes, unbalanced by theme design
             Positive, Negative, Neutral

trust_safety — How honest/safe is this ad?
               3 classes, probabilistic
               Safe, Questionable, Unsafe
               (NOT derived from sentiment — truly independent)
```

### Derived Labels (6)

These are computed FROM the independent labels using weighted probability tables. This creates **real statistical correlations** between attributes while preserving natural variation through added noise:

```
emotion          ← theme + sentiment
dominant_colour  ← theme + trust_safety
target_audience  ← theme + sentiment
attention_score  ← emotion + sentiment + target_audience
predicted_ctr    ← theme + audience + sentiment + dominant_colour
likelihood_shares← emotion + sentiment + dominant_colour
```

### The Derivation Chain

```
theme ──────────────────────────────────┐
   │                                    │
   ├──→ sentiment ──→ trust_safety      │
   │         │              │           │
   │         ↓              ↓           ↓
   │       emotion ──→ attention_score  dominant_colour
   │         │              │                │
   │         │              ↓                │
   │         └──────→ predicted_ctr ←────────┘
   │                        │
   └──→ target_audience     │
              │             ↓
              └──────→ likelihood_shares
```

Every derived label uses **weighted random choice** rather than deterministic mapping. This means:
- The correlations are real and learnable
- The labels are not perfectly predictable from each other
- The dataset resembles real-world probabilistic relationships

---

## Theme-Specific Emotional Character

One of the most important design decisions is that **different themes have different emotional profiles**. This is grounded in real advertising psychology:

```
Theme        Dominant Emotions        Sentiment Bias
──────────── ──────────────────────── ──────────────────
Food         Joy, Trust, Excitement   Positive-skewed
Gaming       Excitement, Anger        Mixed
Finance      Trust, Fear              Negative/Neutral-skewed
Travel       Joy, Excitement          Strongly Positive
Fashion      Joy, Excitement          Positive-skewed
Tech         Excitement, Trust, Fear  Mixed/Negative
Automotive   Trust, Fear, Anger       Balanced
Home         Trust, Joy               Positive-skewed
Education    Trust, Fear              Mixed
```

This means the dataset captures the fact that a Finance ad feels fundamentally different from a Gaming ad — not just in content but in emotional register, colour palette, target demographic, and predicted performance.

---

## Colour Psychology

Dominant colour is derived from both **theme** and **trust_safety** using real colour psychology principles:

```
Theme → Colour bias:
  Tech        → Blue, Black, White     (innovation, precision)
  Food        → Orange, Red, Yellow    (appetite, warmth)
  Finance     → Blue, Green, Black     (trust, money, stability)
  Gaming      → Black, Red, Purple     (dark, intense, creative)
  Travel      → Blue, Green, Orange    (sky, nature, adventure)
  Home        → White, Green, Brown    (clean, natural, warm)
  Fashion     → Black, White, Purple   (elegance, luxury)
  Education   → Blue, Green, Yellow    (clarity, growth)
  Automotive  → Black, Grey, Red       (power, speed)

Trust Safety → Colour modifier:
  Safe        → Boosts White, Blue, Green   (clean, honest)
  Unsafe      → Boosts Red, Black, Orange   (aggressive, urgent)
  Questionable→ Boosts Grey, Black, Blue    (ambiguous)
```

---

## Audience Targeting Logic

Target audience is derived from both **theme** and **sentiment** because:

1. Different industries naturally attract different age groups
2. Negative ads tend to resonate with older demographics (financial fear, health concerns)
3. Positive aspirational ads tend to target younger demographics

```
Theme → Base audience weights:
  Gaming    → 18-24 (50%), 25-34 (32%)   strongly young
  Fashion   → 18-24 (40%), 25-34 (35%)   young skew
  Finance   → 35-44 (32%), 45-54 (28%)   older skew
  Home      → 35-44 (32%), 45-54 (28%)   older skew
  Education → 18-24 (45%), 25-34 (32%)   strongly young

Sentiment → Multiplier on base weights:
  Positive  → 1.3× weight for 18-24, 0.7× for 65+
  Negative  → 0.7× weight for 18-24, 1.4× for 65+
  Neutral   → no modification
```

---

## Performance Metrics Logic

### Predicted CTR

Click-through rate is derived from the interaction of four factors:

```
1. Theme-Audience match
   Good match (e.g. Gaming ad → 18-24 audience) → High CTR base
   Bad match  (e.g. Gaming ad → 65+ audience)   → Low CTR base

2. Sentiment modifier
   Positive + good match → 65% High CTR
   Negative + bad match  → 72% Low CTR

3. Colour urgency
   Red/Orange/Yellow → boosts High CTR by 30%
   Grey/Brown        → boosts Low CTR by 30%

4. Noise (5%)
   Prevents perfect determinism
```

### Attention Score

```
1. Emotion arousal level
   Fear + Negative    → 75% High attention  (threat response)
   Excitement         → 70% High attention  (novelty response)
   Trust + Neutral    → 15% High attention  (low arousal)

2. Target audience modifier
   18-24 → +65% weight toward High    (digital natives)
   65+   → +53% weight toward Low     (ad-resistant)

3. Blending: 60% emotion, 40% audience
```

### Likelihood of Shares

```
1. Emotion shareability
   Excitement + Positive → 80% High  (viral potential)
   Joy + Positive        → 72% High  (feel-good sharing)
   Trust + Neutral       → 57% Low   (informational, not shareable)

2. Colour vibrancy modifier
   Yellow/Orange/Red → boosts High shares
   Grey/Brown        → boosts Low shares

3. Blending: 70% emotion, 30% colour
```

---

## Dataset Quality Validation

Every generated dataset is validated using chi-square independence tests across all 36 possible pairs of the 9 label attributes.

### Quality Metric

```
Quality Score = (correlated pairs / total pairs) × 100

Where correlated means: chi-square p-value < 0.05
```

### Quality Progression During Development

```
Version   Score    Problem
────────── ──────── ──────────────────────────────────────────
v1 (old)   19.4%   Labels assigned independently via round-robin
v2         50.0%   Fixed colour and audience, trust still 1:1
v3         91.7%   Theme-specific emotions, probabilistic trust
v4 (final) 100.0%  Added colour→CTR, colour→shares, audience→attention
```

### Final Quality Report

```
36/36 pairs correlated  (100%)
0  synthetic attributes
0  perfectly uniform distributions (except theme — intentional)
0  round-robin assigned columns
0  perfect 1:1 mappings between any two columns

All 9 attributes: ✅ REAL SIGNAL
```

---

## Content Generation

### Ad Text Generation

Text is generated by a language model using the full label set as a constrained creative brief:

```
Prompt includes:
  - Theme          (what product/industry)
  - Object         (specific item in the ad)
  - Sentiment      (emotional tone required)
  - Emotion        (primary emotion to evoke)
  - Trust level    (how honest vs exaggerated)
  - Target audience(who the ad speaks to)
  - Dominant colour(visual atmosphere reference)

Output:
  - Headline       (short, punchy, max 10 words)
  - Body           (2-3 sentences of ad copy)
  - Call to action (button text)
  - Combined text  (full ad copy as one string)
```

### Image Generation

Images are generated from a detailed visual prompt that is itself generated by a language model from the label set:

```
Visual prompt includes:
  - Composition and framing
  - Colour palette (grounded in dominant_colour label)
  - Lighting and mood (grounded in sentiment and emotion)
  - Subject matter (grounded in theme and object)
  - Target audience visual cues
  - Style: professional advertising photography

No brand names, logos, or real-world trademarks are used.
No faces of real people.
No copyrighted visual elements.
```

---

## Dataset Scale and Balance

```
Total rows           : 3,240
Themes               : 9  (360 rows each — perfectly balanced)
Objects per theme    : 6  (60 rows each — perfectly balanced)
Generation cycles    : 4  (each object×emotion×sentiment repeated 4×)

Label balance:
  theme              : Perfect (360 each)
  sentiment          : Natural (Positive > Negative > Neutral)
  emotion            : Natural (Trust > Excitement > Joy > Anger = Fear)
  dominant_colour    : Natural (Blue > Black > White > ...)
  target_audience    : Natural (25-34 > 18-24 > 35-44 > ...)
  trust_safety       : Natural (Safe > Questionable > Unsafe)
  attention_score    : Natural (High > Medium > Low)
  predicted_ctr      : Near-balanced (slight High skew)
  likelihood_shares  : Natural (High > Medium > Low)

Train / Val split    : 80% / 20%
  Train              : 2,592 rows
  Val                : 648 rows
```

---

## What The Model Can Learn

Because every label is statistically correlated with multiple others, and all content was generated from the labels, the model is able to learn real cross-modal signals:

```
From IMAGE alone:
  → theme           (visual content is strongly theme-specific)
  → dominant_colour (directly visible)
  → emotion         (colour + composition conveys mood)
  → sentiment       (correlated with emotion and colour)

From TEXT alone:
  → theme           (vocabulary is theme-specific)
  → sentiment       (tone and word choice)
  → emotion         (emotional language)
  → trust_safety    (claim strength, urgency language)
  → call_to_action  (directly present in text)

From IMAGE + TEXT combined:
  → target_audience (demographic language + visual style)
  → attention_score (production quality + emotional intensity)
  → predicted_ctr   (urgency + colour + audience match)
  → likelihood_shares (emotional arousal + visual appeal)
```

---

## Reproducibility

The entire dataset can be regenerated identically from:

```bash
python main.py --seed 42
```

All randomness is seeded. Given the same seed and config, the skeleton, text, and image prompts are fully reproducible.

---

## Files

```
DATASET_GEN/
├── config.py              # All label schemas, weights, and rules
├── core/
│   ├── skeleton.py        # Builds the label structure
│   └── validator.py       # Chi-square quality validation
├── pipeline/
│   ├── orchestrator.py    # End-to-end generation pipeline
│   └── display.py         # Progress display
└── dataset/
    ├── images/            # Generated ad images
    ├── train.csv          # Training split
    └── val.csv            # Validation split
```