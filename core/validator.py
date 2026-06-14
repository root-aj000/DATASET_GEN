# core/validator.py
"""
Validates any scale dataset using auto-calculated EXPECTED from config.

FIXED vs old version:
  1. Removed SENTIMENT_TRUST_MAP strict check
     (trust_safety is now probabilistic — not 1:1 with sentiment)
  2. Added chi-square correlation checks for all derived columns
  3. Added distribution checks for dominant_colour / target_audience
     (now derived from theme — should show real correlation)
  4. Removed hard EXPECTED checks for probabilistic columns
     (attention_score, predicted_ctr, likelihood_shares, 
      dominant_colour, target_audience, trust_safety)
     since they are weighted-random, not exact counts
  5. Added per-column quality grade
"""

import pandas as pd
import numpy as np
from collections import Counter
from itertools import combinations
from typing import List, Tuple
from scipy.stats import chi2_contingency

from config import (
    THEME_OBJECTS, THEME_ORDER, EMOTION_ORDER, SENTIMENT_ORDER,
    THEME_NUM, SENTIMENT_NUM, EMOTION_NUM,
    AUDIENCE_NUM, AUDIENCE_ORDER,
    FORBIDDEN_COMBOS, PER_OBJECT_DISTRIBUTION,
    TOTAL_ROWS, NUM_CYCLES, ROWS_PER_OBJECT_PER_CYCLE,
    EXPECTED,
)


BRAND_NAMES = [
    "iphone", "samsung", "apple", "google", "pixel", "bmw",
    "mercedes", "tesla", "audi", "toyota", "honda", "ford",
    "nike", "adidas", "gucci", "prada", "rolex", "amazon",
    "microsoft", "facebook", "instagram", "twitter",
    "starbucks", "mcdonalds", "coca-cola", "pepsi",
    "netflix", "spotify", "uber", "airbnb", "sony",
    "dell", "hp", "lenovo", "canon", "nikon",
]

EXPECTED_COLUMNS = [
    "image_path", "text", "theme", "theme_num",
    "sentiment", "sentiment_num", "emotion", "emotion_num",
    "dominant_colour", "dominant_colour_num",
    "attention_score", "attention_score_num",
    "trust_safety", "trust_safety_num",
    "target_audience", "target_audience_num",
    "predicted_ctr", "predicted_ctr_num",
    "likelihood_shares", "likelihood_shares_num",
    "keywords", "monetary_mention",
    "call_to_action", "object_detected",
]

# Columns with EXACT expected counts (deterministic from skeleton)
EXACT_DIST_COLS = ["theme", "sentiment", "emotion", "object_detected"]

# Columns that are DERIVED (probabilistic) — check correlation, not exact count
DERIVED_COLS = {
    "trust_safety":      "sentiment",    # derived from sentiment
    "dominant_colour":   "theme",        # derived from theme
    "target_audience":   "theme",        # derived from theme
    "attention_score":   "emotion",      # derived from emotion + sentiment
    "predicted_ctr":     "theme",        # derived from theme + audience + sentiment
    "likelihood_shares": "emotion",      # derived from emotion + sentiment
}

# Minimum Cramér's V we expect for derived columns
MIN_CRAMERS_V = {
    "trust_safety":      0.15,
    "dominant_colour":   0.10,
    "target_audience":   0.10,
    "attention_score":   0.08,
    "predicted_ctr":     0.08,
    "likelihood_shares": 0.08,
}


# ── Helpers ──────────────────────────────────────────────────────

def _cramers_v(df: pd.DataFrame, col1: str, col2: str) -> Tuple[float, float]:
    """Return (cramers_v, p_value) for two categorical columns."""
    ct = pd.crosstab(df[col1], df[col2])
    chi2, p, _, _ = chi2_contingency(ct)
    n = ct.sum().sum()
    min_dim = min(ct.shape) - 1
    v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else 0.0
    return round(v, 4), round(p, 6)


def _chk_exact(df: pd.DataFrame, col: str,
               expected: dict, errors: List[str]):
    """Check column distribution matches expected exactly."""
    actual = Counter(df[col])
    for val, exp in expected.items():
        got = actual.get(val, 0)
        if got != exp:
            errors.append(f"{col}: '{val}' expected {exp}, got {got}")
    for val in actual:
        if val not in expected:
            errors.append(f"{col}: unexpected value '{val}' × {actual[val]}")


def _is_perfect_map(df: pd.DataFrame, col_from: str,
                    col_to: str) -> bool:
    """Return True if col_to is a 1:1 deterministic function of col_from."""
    for val in df[col_from].unique():
        if df[df[col_from] == val][col_to].nunique() == 1:
            return True   # at least one source value maps to exactly one target
    return False


# ── Main validator ───────────────────────────────────────────────

def validate_dataset(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Full validation.

    Returns:
        (is_valid, list_of_errors)
    """
    errors:   List[str] = []
    warnings: List[str] = []

    # ── 1. Columns ───────────────────────────────────────────────
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        errors.append(f"Missing columns: {sorted(missing)}")
        return False, errors          # cannot continue without columns

    # ── 2. Row count ─────────────────────────────────────────────
    if len(df) != TOTAL_ROWS:
        errors.append(f"Rows: expected {TOTAL_ROWS}, got {len(df)}")

    # ── 3. Exact distributions (deterministic columns) ───────────
    for col in EXACT_DIST_COLS:
        if col in EXPECTED:
            _chk_exact(df, col, EXPECTED[col], errors)

    # ── 4. Forbidden combos ──────────────────────────────────────
    bad = sum(
        1 for _, r in df.iterrows()
        if (r["emotion"], r["sentiment"]) in FORBIDDEN_COMBOS
    )
    if bad:
        errors.append(f"Forbidden emotion×sentiment combos: {bad}")

    # ── 5. Per-object joint distribution (exact) ─────────────────
    joint_bad = 0
    for theme in THEME_ORDER:
        for obj in THEME_OBJECTS[theme]:
            sub = df[
                (df["theme"] == theme) &
                (df["object_detected"] == obj)
            ]
            for emotion, sentiment, base_count in PER_OBJECT_DISTRIBUTION:
                expected_joint = base_count * NUM_CYCLES
                actual = len(
                    sub[
                        (sub["emotion"] == emotion) &
                        (sub["sentiment"] == sentiment)
                    ]
                )
                if actual != expected_joint:
                    joint_bad += 1
    if joint_bad:
        errors.append(f"Per-object joint distribution errors: {joint_bad}")

    # ── 6. Theme × Sentiment (exact) ─────────────────────────────
    exp_ts = 30 * NUM_CYCLES
    ts_bad = sum(
        1
        for theme in THEME_ORDER
        for s in SENTIMENT_ORDER
        if len(df[(df["theme"] == theme) &
                  (df["sentiment"] == s)]) != exp_ts
    )
    if ts_bad:
        errors.append(f"Theme×Sentiment count errors: {ts_bad} cells wrong")

    # ── 7. Theme × Emotion (exact) ───────────────────────────────
    exp_te = 18 * NUM_CYCLES
    te_bad = sum(
        1
        for theme in THEME_ORDER
        for e in EMOTION_ORDER
        if len(df[(df["theme"] == theme) &
                  (df["emotion"] == e)]) != exp_te
    )
    if te_bad:
        errors.append(f"Theme×Emotion count errors: {te_bad} cells wrong")

    # ── 8. Derived columns: correlation check (probabilistic) ─────
    for derived_col, source_col in DERIVED_COLS.items():
        v, p = _cramers_v(df, derived_col, source_col)
        min_v = MIN_CRAMERS_V[derived_col]

        if p >= 0.05:
            errors.append(
                f"{derived_col} ← {source_col}: NOT correlated "
                f"(p={p:.4f}, V={v:.3f}) — derivation broken"
            )
        elif v < min_v:
            errors.append(
                f"{derived_col} ← {source_col}: correlation too weak "
                f"(V={v:.3f} < min {min_v}) — weights too flat?"
            )

    # ── 9. trust_safety must NOT be a perfect 1:1 map ────────────
    perfect = all(
        df[df["sentiment"] == s]["trust_safety"].nunique() == 1
        for s in SENTIMENT_ORDER
    )
    if perfect:
        errors.append(
            "trust_safety is still a PERFECT 1:1 map of sentiment "
            "(V=1.000) — probabilistic derivation not applied"
        )

    # ── 10. Numeric code consistency ─────────────────────────────
    num_pairs = [
        ("theme",             "theme_num",             THEME_NUM),
        ("sentiment",         "sentiment_num",         SENTIMENT_NUM),
        ("emotion",           "emotion_num",           EMOTION_NUM),
        ("target_audience",   "target_audience_num",   AUDIENCE_NUM),
    ]
    for txt, num, mapping in num_pairs:
        bad_codes = df[df[txt].map(mapping) != df[num]]
        if len(bad_codes):
            errors.append(
                f"Numeric code mismatch in '{num}': "
                f"{len(bad_codes)} rows wrong"
            )

    # ── 11. Text quality ─────────────────────────────────────────
    texts = df["text"].fillna("").astype(str).tolist()

    empty = sum(1 for t in texts if len(t.strip()) < 5)
    if empty:
        errors.append(f"Empty/too-short texts: {empty}")

    dupes = [t for t, c in Counter(texts).items()
             if c > 1 and len(t.strip()) > 5]
    if dupes:
        errors.append(f"Duplicate texts: {len(dupes)} repeated values")

    brand_hits = sum(
        1 for t in texts
        if any(b in t.lower() for b in BRAND_NAMES)
    )
    if brand_hits:
        errors.append(f"Texts containing brand names: {brand_hits}")

    return len(errors) == 0, errors


# ── Correlation quality report ───────────────────────────────────

def print_correlation_report(df: pd.DataFrame):
    """Full chi-square pairwise report with quality score."""

    label_cols = [
        "theme", "sentiment", "emotion", "dominant_colour",
        "attention_score", "trust_safety", "target_audience",
        "predicted_ctr", "likelihood_shares",
    ]

    print(f"\n{'═'*70}")
    print(f"  CHI-SQUARE CORRELATION REPORT")
    print(f"{'═'*70}")
    print(f"  p < 0.05   = correlated  ✅")
    print(f"  V > 0.30   = strong      ✅✅")
    print(f"  V = 1.000  = duplicate   🚨")
    print(f"  p ≥ 0.05   = independent ⚠️\n")

    results = []
    for c1, c2 in combinations(label_cols, 2):
        v, p = _cramers_v(df, c1, c2)
        results.append((c1, c2, v, p))

    correlated  = [(a, b, v, p) for a, b, v, p in results if p < 0.05]
    independent = [(a, b, v, p) for a, b, v, p in results if p >= 0.05]
    duplicates  = [(a, b, v, p) for a, b, v, p in results if v >= 0.99]

    print(f"  ✅ Correlated pairs  (p<0.05) : {len(correlated)}")
    for a, b, v, p in sorted(correlated, key=lambda x: -x[2]):
        flag = " 🚨 DUPLICATE" if v >= 0.99 else " ✅✅" if v > 0.30 else ""
        print(f"     {a:22s} ↔ {b:22s}  V={v:.3f}  p={p:.4f}{flag}")

    print(f"\n  ⚠️  Independent pairs (p≥0.05) : {len(independent)}")
    for a, b, v, p in independent:
        print(f"     {a:22s} ↔ {b:22s}  V={v:.3f}  p={p:.4f}")

    if duplicates:
        print(f"\n  🚨 DUPLICATE columns (V≥0.99) : {len(duplicates)}")
        for a, b, v, p in duplicates:
            print(f"     {a} ↔ {b}  V={v:.3f}")

    total = len(results)
    score = len(correlated) / total * 100
    grade = (
        "🟢 GOOD"     if score >= 65 else
        "🟡 MODERATE" if score >= 40 else
        "🔴 POOR"
    )
    print(f"\n  📊 QUALITY SCORE : {score:.1f}/100  {grade}")
    print(f"  📊 Pairs checked : {total}")
    print(f"  📊 Correlated    : {len(correlated)}")
    print(f"  📊 Independent   : {len(independent)}")
    print(f"  📊 Duplicates    : {len(duplicates)}")
    print(f"{'═'*70}\n")


# ── Per-attribute quality grades ─────────────────────────────────

def print_attribute_grades(df: pd.DataFrame):
    """Grade each attribute by how many others it correlates with."""

    label_cols = [
        "theme", "sentiment", "emotion", "dominant_colour",
        "attention_score", "trust_safety", "target_audience",
        "predicted_ctr", "likelihood_shares",
    ]

    print(f"\n{'═'*70}")
    print(f"  PER-ATTRIBUTE QUALITY GRADES")
    print(f"{'═'*70}")
    print(f"  Score = % of other attributes this one correlates with\n")

    all_pairs = list(combinations(label_cols, 2))
    results = {}
    for c1, c2 in all_pairs:
        v, p = _cramers_v(df, c1, c2)
        results[(c1, c2)] = (v, p)
        results[(c2, c1)] = (v, p)

    for col in label_cols:
        related = [
            (other, v, p)
            for (c1, c2), (v, p) in results.items()
            if c1 == col
            for other in [c2]
        ]
        corr = [(o, v, p) for o, v, p in related if p < 0.05]
        score = len(corr) / len(related) * 100 if related else 0
        avg_v = np.mean([v for _, v, _ in related]) if related else 0

        grade = (
            "🟢 REAL SIGNAL" if score >= 40 else
            "🟡 WEAK"        if score >  0  else
            "🔴 SYNTHETIC"
        )

        # Flag if it is a duplicate
        dup_flag = ""
        for o, v, p in corr:
            if v >= 0.99:
                dup_flag = f"  ⚠️  DUPLICATE of {o}"

        print(
            f"  {col:22s}: {score:5.1f}% correlated | "
            f"avg V={avg_v:.3f} | {grade}{dup_flag}"
        )

    print(f"{'═'*70}\n")


# ── Full printed report ───────────────────────────────────────────

def print_full_report(df: pd.DataFrame):
    """Comprehensive human-readable report."""

    print(f"\n{'═'*70}")
    print(f"  DATASET REPORT  ({len(df)} rows, {NUM_CYCLES} cycles)")
    print(f"{'═'*70}")

    # ── Marginal distributions ────────────────────────────────────
    exact_cols = [
        ("THEME",     "theme"),
        ("SENTIMENT", "sentiment"),
        ("EMOTION",   "emotion"),
    ]
    prob_cols = [
        ("COLOUR",    "dominant_colour"),
        ("TRUST",     "trust_safety"),
        ("ATTENTION", "attention_score"),
        ("AUDIENCE",  "target_audience"),
        ("CTR",       "predicted_ctr"),
        ("SHARES",    "likelihood_shares"),
    ]

    for title, col in exact_cols:
        expected = EXPECTED.get(col, {})
        print(f"\n  {title} (EXACT):")
        actual = Counter(df[col])
        for val in sorted(expected.keys()):
            got = actual.get(val, 0)
            exp = expected[val]
            ok  = "✓" if got == exp else "✗"
            bar = "█" * max(1, got // max(1, TOTAL_ROWS // 50))
            print(f"    {ok} {val:25s} {got:>6}/{exp:<6} {bar}")

    for title, col in prob_cols:
        print(f"\n  {title} (PROBABILISTIC — no exact target):")
        actual = Counter(df[col])
        total  = sum(actual.values())
        for val in sorted(actual.keys()):
            got = actual[val]
            pct = got / total * 100
            bar = "█" * max(1, got // max(1, TOTAL_ROWS // 50))
            print(f"    {val:25s} {got:>6} ({pct:4.1f}%)  {bar}")

    # ── Cross tabs ────────────────────────────────────────────────
    exp_ts = 30 * NUM_CYCLES
    print(f"\n  THEME × SENTIMENT (expect {exp_ts} each):")
    print(f"    {'':15s} {'Pos':>8} {'Neg':>8} {'Neu':>8} {'Tot':>8}")
    for theme in THEME_ORDER:
        t = df[df["theme"] == theme]
        p = len(t[t["sentiment"] == "Positive"])
        n = len(t[t["sentiment"] == "Negative"])
        u = len(t[t["sentiment"] == "Neutral"])
        ok = "✓" if p == exp_ts and n == exp_ts and u == exp_ts else "✗"
        print(f"  {ok} {theme:15s} {p:>8} {n:>8} {u:>8} {p+n+u:>8}")

    exp_te = 18 * NUM_CYCLES
    print(f"\n  THEME × EMOTION (expect {exp_te} each):")
    hdr = f"    {'':15s}" + "".join(
        f" {e[:5]:>7}" for e in EMOTION_ORDER
    )
    print(hdr)
    for theme in THEME_ORDER:
        t = df[df["theme"] == theme]
        counts = [len(t[t["emotion"] == e]) for e in EMOTION_ORDER]
        ok = "✓" if all(c == exp_te for c in counts) else "✗"
        print(
            f"  {ok} {theme:15s}" +
            "".join(f" {c:>7}" for c in counts)
        )

    # ── Trust safety distribution per sentiment ───────────────────
    print(f"\n  SENTIMENT × TRUST_SAFETY (should be probabilistic, NOT 1:1):")
    print(f"    {'':12s} {'Safe':>8} {'Quest':>8} {'Unsafe':>8}")
    for s in SENTIMENT_ORDER:
        sub = df[df["sentiment"] == s]
        sa  = len(sub[sub["trust_safety"] == "Safe"])
        qu  = len(sub[sub["trust_safety"] == "Questionable"])
        un  = len(sub[sub["trust_safety"] == "Unsafe"])
        tot = len(sub)
        # Flag if any value is 0 (still deterministic)
        ok  = "✓" if sa > 0 and qu > 0 and un > 0 else "🚨"
        print(
            f"  {ok} {s:12s} {sa:>8} ({sa/tot*100:.0f}%)"
            f" {qu:>6} ({qu/tot*100:.0f}%)"
            f" {un:>6} ({un/tot*100:.0f}%)"
        )

    # ── Objects ───────────────────────────────────────────────────
    exp_obj = ROWS_PER_OBJECT_PER_CYCLE * NUM_CYCLES
    print(f"\n  OBJECTS (each={exp_obj}):")
    for theme in THEME_ORDER:
        cnts = [
            len(df[df["object_detected"] == o])
            for o in THEME_OBJECTS[theme]
        ]
        ok = "✓" if all(c == exp_obj for c in cnts) else "✗"
        s  = ", ".join(
            f"{o}={c}" for o, c in zip(THEME_OBJECTS[theme], cnts)
        )
        print(f"  {ok} {theme:12s}: {s}")

    # ── Text stats ────────────────────────────────────────────────
    wc   = df["text"].fillna("").astype(str).str.split().str.len()
    dups = df["text"].duplicated().sum()
    empty = (df["text"].fillna("").astype(str).str.len() < 5).sum()
    print(f"\n  TEXT QUALITY:")
    print(f"    Words : min={wc.min()} "
          f"avg={wc.mean():.1f} "
          f"med={wc.median():.0f} "
          f"max={wc.max()}")
    print(f"    Duplicates : {dups}")
    print(f"    Empty      : {empty}")

    print(f"{'═'*70}\n")


# ── Standalone entry point ───────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python validator.py <csv_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    print(f"\n  Validating: {filepath}")

    df = pd.read_csv(filepath)

    print_full_report(df)
    print_attribute_grades(df)
    print_correlation_report(df)

    ok, errs = validate_dataset(df)

    if ok:
        print("  ✅ VALID — dataset passed all checks\n")
    else:
        print(f"  ✗ {len(errs)} issue(s) found:\n")
        for e in errs:
            print(f"    • {e}")
        sys.exit(1)