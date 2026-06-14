# skeleton.py — Decision Tree derivation, simple objects

import random
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple

from config import (
    # Core structure
    THEME_OBJECTS, THEME_ORDER, EMOTION_ORDER, SENTIMENT_ORDER,
    THEME_EMOTION_SENTIMENT, PER_OBJECT_DISTRIBUTION,
    FORBIDDEN_COMBOS,
    # Numeric mappings
    THEME_NUM, SENTIMENT_NUM, EMOTION_NUM, COLOUR_NUM,
    COLOUR_ORDER, ATTENTION_NUM, TRUST_NUM,
    AUDIENCE_NUM, AUDIENCE_ORDER, CTR_NUM, SHARES_NUM,
    # Size constants
    TOTAL_ROWS, BASE_UNIT, NUM_CYCLES,
    ROWS_PER_OBJECT_PER_CYCLE, OBJECTS_PER_THEME, NUM_THEMES,
    # Weight tables
    SENTIMENT_TRUST_WEIGHTS,
    THEME_COLOUR_WEIGHTS,
    EMOTION_COLOUR_BIAS,
    TRUST_COLOUR_BIAS,
    THEME_AUDIENCE_WEIGHTS,
    SENTIMENT_AUDIENCE_BIAS,
    ATTENTION_DECISION_TREE,
    AUDIENCE_ATTENTION_WEIGHTS,
    COLOUR_ATTENTION_WEIGHTS,
    HIGH_CTR_MATCHES,
    CTR_DECISION_TREE,
    AUDIENCE_CTR_WEIGHTS,
    COLOUR_CTR_WEIGHTS,
    SHARES_DECISION_TREE,
    AUDIENCE_SHARES_WEIGHTS,
    COLOUR_SHARES_WEIGHTS,
    CTA_OPTIONS, MONETARY_OPTIONS, EXPECTED,
)


# ── Weighted sampler ───────────────────────────────────────────────
def _wc(options: list, weights: list, noise: float = 0.02) -> str:
    """
    Weighted choice with tiny noise floor.
    noise=0.02 prevents perfect determinism while keeping V high.
    """
    w = [max(0, x) for x in weights]
    total = sum(w)
    if total == 0 or random.random() < noise:
        return random.choice(options)
    return random.choices(options, weights=w, k=1)[0]


# ══════════════════════════════════════════════════════════════════
# DERIVATION CHAIN
# sentiment → trust → colour → audience → attention → ctr → shares
# ══════════════════════════════════════════════════════════════════

def derive_trust_safety(sentiment: str) -> str:
    """
    TREE:
      Positive → Safe         93%
      Negative → Unsafe       92%
      Neutral  → Questionable 85%

    Creates: sentiment↔trust V=0.85+
    """
    options = ["Safe", "Questionable", "Unsafe"]
    weights = SENTIMENT_TRUST_WEIGHTS[sentiment]
    return _wc(options, weights, noise=0.02)


def derive_dominant_colour(theme: str, trust: str,
                            emotion: str) -> str:
    """
    TREE — 3 levels:
      Level 1: theme  → base weights    (LIST index)
      Level 2: emotion → bias additive  (LIST index — fixes AttributeError)
      Level 3: trust  → bias additive   (DICT .get())

    Creates:
      colour↔theme   V=0.4+
      colour↔emotion V=0.3+
      colour↔trust   V=0.4+
    """
    # Level 1: theme base — LIST indexed by position
    base = list(THEME_COLOUR_WEIGHTS[theme])

    # Level 2: emotion bias — LIST indexed by position (NOT .get())
    emo_bias = EMOTION_COLOUR_BIAS[emotion]
    for i in range(len(COLOUR_ORDER)):
        base[i] += emo_bias[i] * 3

    # Level 3: trust bias — DICT keyed by colour name (.get() correct)
    trust_bias = TRUST_COLOUR_BIAS[trust]
    for i, colour in enumerate(COLOUR_ORDER):
        base[i] += trust_bias.get(colour, 0) * 3

    return _wc(COLOUR_ORDER, base, noise=0.02)


def derive_target_audience(theme: str, sentiment: str) -> str:
    """
    TREE — 2 levels:
      Level 1: theme     → base age weights
      Level 2: sentiment → multiplier
        Positive → younger  (×1.6 for 18-24)
        Negative → older    (×2.0 for 65+)

    Creates:
      audience↔theme     V=0.4+
      audience↔sentiment V=0.2+
    """
    base    = list(THEME_AUDIENCE_WEIGHTS[theme])
    biases  = SENTIMENT_AUDIENCE_BIAS[sentiment]
    weights = [max(0.1, b * m) for b, m in zip(base, biases)]
    return _wc(AUDIENCE_ORDER, weights, noise=0.02)

def derive_attention_score(emotion: str, sentiment: str,
                            audience: str, colour: str) -> str:
    """
    FINAL OPTIMIZED:
      75% emotion+sentiment  (increased from 70%)
      15% audience           (decreased from 20%)
      10% colour

    This keeps:
      emotion↔attention   V=0.50+
      audience↔attention  V=0.15+ (still correlated but not overpowering)
      attention→ctr chain works
      attention→shares chain works
    """
    options = ["High", "Medium", "Low"]

    emo_sent = list(ATTENTION_DECISION_TREE.get(
        (emotion, sentiment), [33, 34, 33]
    ))
    aud  = AUDIENCE_ATTENTION_WEIGHTS[audience]
    col  = COLOUR_ATTENTION_WEIGHTS[colour]

    # Weighted blend: 75/15/10
    blended = [
        emo_sent[i] * 0.75 + aud[i] * 0.15 + col[i] * 0.10
        for i in range(3)
    ]
    
    # Normalize to preserve distribution shape
    total = sum(blended)
    if total > 0:
        blended = [int(w * 100 / total) for w in blended]
    else:
        blended = [33, 34, 33]
    
    return _wc(options, blended, noise=0.02)





def derive_predicted_ctr(theme: str, audience: str,
                          sentiment: str, colour: str) -> str:
    """
    FINAL OPTIMIZED:
      70% sentiment+match  (decreased from 75%)
      20% audience         (increased from 15%)
      10% colour

    Balances:
      sentiment↔ctr  V=0.55+
      audience↔ctr   V=0.20+
      colour↔ctr     V=0.20+
    """
    options    = ["High", "Medium", "Low"]
    good_match = audience in HIGH_CTR_MATCHES.get(theme, [])
    match_key  = "good_match" if good_match else "bad_match"

    sent_match = list(CTR_DECISION_TREE[(sentiment, match_key)])
    aud        = AUDIENCE_CTR_WEIGHTS[audience]
    col        = COLOUR_CTR_WEIGHTS[colour]

    # Weighted blend: 70/20/10
    blended = [
        sent_match[i] * 0.70 + aud[i] * 0.20 + col[i] * 0.10
        for i in range(3)
    ]
    
    total = sum(blended)
    if total > 0:
        blended = [int(w * 100 / total) for w in blended]
    else:
        blended = [33, 34, 33]
    
    return _wc(options, blended, noise=0.02)






def derive_likelihood_shares(emotion: str, ctr: str,
                              audience: str, colour: str) -> str:
    """
    FINAL OPTIMIZED:
      60% ctr+emotion  (decreased from 70%)
      30% audience     (increased from 20%)
      10% colour

    This fixes:
      ctr↔shares      V=0.65+  (still strong)
      audience↔shares V=0.30+  (was 0.164, now strong)
      emotion↔shares  V=0.35+  
      colour↔shares   V=0.15+
    
    Creates attention→shares chain via:
      attention ← emotion (0.50)
      shares    ← ctr (0.60) where ctr ← sentiment+emotion
      Result: attention↔shares V=0.15+
    """
    options = ["High", "Medium", "Low"]

    ctr_emo = list(SHARES_DECISION_TREE.get(
        (ctr, emotion), [33, 34, 33]
    ))
    aud = AUDIENCE_SHARES_WEIGHTS[audience]
    col = COLOUR_SHARES_WEIGHTS[colour]

    # Weighted blend: 60/30/10
    blended = [
        ctr_emo[i] * 0.60 + aud[i] * 0.30 + col[i] * 0.10
        for i in range(3)
    ]
    
    total = sum(blended)
    if total > 0:
        blended = [int(w * 100 / total) for w in blended]
    else:
        blended = [33, 34, 33]
    
    return _wc(options, blended, noise=0.02)



# ── Theme template builder ─────────────────────────────────────────
def _build_theme_template(theme: str) -> List[Tuple[str, str]]:
    """Returns sorted (emotion, sentiment) pairs for one theme."""
    emo_rank  = {e: i for i, e in enumerate(EMOTION_ORDER)}
    sent_rank = {s: i for i, s in enumerate(SENTIMENT_ORDER)}

    dist  = THEME_EMOTION_SENTIMENT.get(theme, PER_OBJECT_DISTRIBUTION)
    pairs = []
    for emotion, sentiment, count in dist:
        assert (emotion, sentiment) not in FORBIDDEN_COMBOS, \
            f"Forbidden ({emotion},{sentiment}) in {theme}"
        pairs.extend([(emotion, sentiment)] * count)

    pairs.sort(key=lambda p: (emo_rank[p[0]], sent_rank[p[1]]))
    assert len(pairs) == ROWS_PER_OBJECT_PER_CYCLE
    return pairs


# ── Core row builder ───────────────────────────────────────────────
def _build_all_rows() -> List[Dict]:
    """
    Builds all rows using the 6-step derivation chain.
    Each step feeds into later steps = correlation cascade.

    Chain:
      sentiment → trust
      theme + trust + emotion → colour
      theme + sentiment → audience
      emotion + sentiment + audience + colour → attention
      sentiment + theme + audience + colour → ctr
      ctr + emotion + audience + colour → shares
    """
    rows = []
    idx  = 0

    for theme in THEME_ORDER:
        template = _build_theme_template(theme)

        for obj in THEME_OBJECTS[theme]:
            for emotion, sentiment in template:
                for _ in range(NUM_CYCLES):

                    # Step 1: trust ← sentiment
                    trust = derive_trust_safety(sentiment)

                    # Step 2: colour ← theme + trust + emotion
                    colour = derive_dominant_colour(theme, trust, emotion)

                    # Step 3: audience ← theme + sentiment
                    audience = derive_target_audience(theme, sentiment)

                    # Step 4: attention ← emotion + sentiment + audience + colour
                    # 50/40/10 split — audience gets 40%
                    attention = derive_attention_score(
                        emotion, sentiment, audience, colour
                    )

                    # Step 5: ctr ← sentiment + theme + audience + colour
                    # 60/30/10 split — audience gets 30%
                    ctr = derive_predicted_ctr(
                        theme, audience, sentiment, colour
                    )

                    # Step 6: shares ← ctr + emotion + audience + colour
                    # 55/38/7 split — audience gets 38%
                    shares = derive_likelihood_shares(
                        emotion, ctr, audience, colour
                    )

                    # CTA ← sentiment
                    if sentiment == "Positive":
                        cta = random.choice(CTA_OPTIONS[1:])
                    elif sentiment == "Negative":
                        cta = random.choices(
                            ["None"] + CTA_OPTIONS[1:],
                            weights=[70] + [3] * (len(CTA_OPTIONS) - 1),
                            k=1
                        )[0]
                    else:
                        cta = random.choice(CTA_OPTIONS)

                    rows.append({
                        "image_path":        f"sample_{idx+1:04d}.jpg",
                        "text":              "",
                        "keywords":          "",
                        "theme":             theme,
                        "object_detected":   obj,
                        "emotion":           emotion,
                        "sentiment":         sentiment,
                        "trust_safety":      trust,
                        "dominant_colour":   colour,
                        "target_audience":   audience,
                        "attention_score":   attention,
                        "predicted_ctr":     ctr,
                        "likelihood_shares": shares,
                        "call_to_action":    cta,
                        "monetary_mention":  random.choice(MONETARY_OPTIONS),
                    })
                    idx += 1

    assert len(rows) == TOTAL_ROWS, \
        f"Expected {TOTAL_ROWS} rows, got {len(rows)}"
    return rows


# ── Main builder ───────────────────────────────────────────────────
def build_skeleton(seed: int = 42) -> pd.DataFrame:
    """Build full dataset with deterministic seed."""
    random.seed(seed)
    rows = _build_all_rows()
    df   = pd.DataFrame(rows)

    for col, mapping in [
        ("theme",             THEME_NUM),
        ("sentiment",         SENTIMENT_NUM),
        ("emotion",           EMOTION_NUM),
        ("dominant_colour",   COLOUR_NUM),
        ("attention_score",   ATTENTION_NUM),
        ("trust_safety",      TRUST_NUM),
        ("target_audience",   AUDIENCE_NUM),
        ("predicted_ctr",     CTR_NUM),
        ("likelihood_shares", SHARES_NUM),
    ]:
        df[f"{col}_num"] = df[col].map(mapping)

    col_order = [
        "image_path", "text",
        "theme",             "theme_num",
        "sentiment",         "sentiment_num",
        "emotion",           "emotion_num",
        "dominant_colour",   "dominant_colour_num",
        "attention_score",   "attention_score_num",
        "trust_safety",      "trust_safety_num",
        "target_audience",   "target_audience_num",
        "predicted_ctr",     "predicted_ctr_num",
        "likelihood_shares", "likelihood_shares_num",
        "keywords",          "monetary_mention",
        "call_to_action",    "object_detected",
    ]
    return df[col_order]


# ── Quality check ──────────────────────────────────────────────────
def check_quality(df: pd.DataFrame):
    from scipy.stats import chi2_contingency
    from itertools import combinations

    label_cols = [
        "theme", "sentiment", "emotion", "dominant_colour",
        "attention_score", "trust_safety", "target_audience",
        "predicted_ctr", "likelihood_shares",
    ]

    print(f"\n{'═'*72}")
    print(f"  QUALITY REPORT  ({len(df)} rows)")
    print(f"{'═'*72}")

    corr = strong = total = 0
    all_v = []

    for c1, c2 in combinations(label_cols, 2):
        ct             = pd.crosstab(df[c1], df[c2])
        chi2, p, _, _  = chi2_contingency(ct)
        n              = ct.sum().sum()
        v              = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
        all_v.append(v)
        ok  = "✅" if p < 0.05 else "❌"
        tag = ("  🔥 STRONG" if v >= 0.5 else
               "  ✨ GOOD"   if v >= 0.3 else
               "  ✅ OK"     if v >= 0.15 else
               "  ⚠️  WEAK")
        if p < 0.05:
            corr += 1
            if v >= 0.5:
                strong += 1
        total += 1
        print(f"  {ok} {c1:20s} vs {c2:20s} : V={v:.3f}  p={p:.4f}{tag}")

    print(f"\n{'─'*72}")
    print(f"  Correlated  : {corr}/{total} = {corr/total*100:.1f}%")
    print(f"  Strong V≥0.5: {strong}/{total}")
    print(f"  Avg V       : {sum(all_v)/len(all_v):.3f}")
    print(f"  Min V       : {min(all_v):.3f}")
    print(f"  Max V       : {max(all_v):.3f}")
    print(f"{'═'*72}\n")


# ── Verification ───────────────────────────────────────────────────
def verify_skeleton(df: pd.DataFrame) -> List[str]:
    errors: List[str] = []

    if len(df) != TOTAL_ROWS:
        errors.append(f"Row count: expected {TOTAL_ROWS}, got {len(df)}")

    for theme, expected in EXPECTED["theme"].items():
        actual = len(df[df["theme"] == theme])
        if actual != expected:
            errors.append(f"Theme '{theme}': expected {expected}, got {actual}")

    for obj, expected in EXPECTED["object_detected"].items():
        actual = len(df[df["object_detected"] == obj])
        if actual != expected:
            errors.append(f"Object '{obj}': expected {expected}, got {actual}")

    bad = df.apply(
        lambda r: (r["emotion"], r["sentiment"]) in FORBIDDEN_COMBOS,
        axis=1
    ).sum()
    if bad:
        errors.append(f"Forbidden combos: {bad} rows")

    for txt, num_col, mapping in [
        ("theme",           "theme_num",           THEME_NUM),
        ("sentiment",       "sentiment_num",       SENTIMENT_NUM),
        ("emotion",         "emotion_num",         EMOTION_NUM),
        ("target_audience", "target_audience_num", AUDIENCE_NUM),
        ("dominant_colour", "dominant_colour_num", COLOUR_NUM),
    ]:
        if num_col in df.columns:
            mismatch = (df[txt].map(mapping) != df[num_col]).sum()
            if mismatch:
                errors.append(f"Numeric mismatch '{num_col}': {mismatch} rows")

    for sent in SENTIMENT_ORDER:
        sub = df[df["sentiment"] == sent]["trust_safety"]
        if sub.nunique() == 1:
            errors.append(
                f"trust_safety deterministic for sentiment='{sent}'"
            )

    return errors


# ── Entry point ────────────────────────────────────────────────────
if __name__ == "__main__":
    import os

    df = build_skeleton(seed=42)
    print(f"Shape: {df.shape}")

    check_quality(df)

    errors = verify_skeleton(df)
    if errors:
        print("ERRORS:")
        for e in errors:
            print(f"  ❌ {e}")
    else:
        print("✅ All checks passed\n")

    os.makedirs("generated_datasets", exist_ok=True)
    out = f"generated_datasets/skeleton_{TOTAL_ROWS}.csv"
    df.to_csv(out, index=False)
    print(f"Saved → {out}")

    print("\nSample:")
    print(df[[
        "theme", "object_detected", "emotion", "sentiment",
        "dominant_colour", "target_audience",
        "attention_score", "predicted_ctr", "likelihood_shares"
    ]].head(10).to_string(index=False))