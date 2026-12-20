"""Explainable colour-harmony scoring and colour suggestions for an outfit.

Colours are compared in CIE LCh (lightness, chroma, hue angle from LAB). Low-chroma colours
(black, white, grey, cream, beige) are neutrals and go with anything. For two chromatic
colours the hue difference decides the relation, using classic colour-wheel rules:

    monochrome  < 20 deg      analogous  20-75 deg     triadic  100-140 deg
    complementary 140-180 deg (opposite sides)           75-100 deg: clash

The bands are wider than on an artist's RYB wheel because LAB hue angles are perceptually
compressed in the warm range (maroon to gold is 62 deg in LCh).

Every score comes with the rule that produced it, so the recommendation can be explained
(this module feeds the team's interpretable outfit recommender FYP).
"""

import itertools

import numpy as np

from src.attributes import COLOUR_NAMES, _to_lab

NEUTRAL_CHROMA = 25.0        # cream, beige, greys, black, white
RULES = [  # (name, low, high, score, why)
    ("monochrome", 0, 20, 85, "shades of the same hue look calm and matched"),
    ("analogous", 20, 75, 90, "neighbouring hues on the colour wheel blend smoothly"),
    ("triadic", 100, 140, 75, "evenly spaced hues give a lively but balanced look"),
    ("complementary", 140, 181, 80, "opposite hues make each other stand out"),
]
CLASH = ("clash", 45, "these hues are neither close nor opposite, so they compete")
NEUTRAL = ("neutral", 95, "a neutral colour goes with anything")


def lch(rgb):
    """(L, C, h in degrees) of an (r, g, b) colour."""
    L, a, b = _to_lab(np.array([rgb], np.uint8))[0]
    return float(L), float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)


def colour_rgb(name_or_rgb):
    if isinstance(name_or_rgb, str):
        v = COLOUR_NAMES[name_or_rgb]
        return tuple(v[0] if isinstance(v, list) else v)
    return tuple(int(x) for x in name_or_rgb)


def pair_relation(rgb1, rgb2):
    """(rule name, score 0-100, explanation) for two colours."""
    (L1, c1, h1), (L2, c2, h2) = lch(rgb1), lch(rgb2)
    if c1 < NEUTRAL_CHROMA or c2 < NEUTRAL_CHROMA:
        return NEUTRAL
    d = abs(h1 - h2) % 360
    d = min(d, 360 - d)
    for name, lo, hi, score, why in RULES:
        if lo <= d < hi:
            # tiny bonus for lightness contrast between garments (readable silhouette)
            return name, min(100, score + int(min(abs(L1 - L2), 30) / 6)), why
    return CLASH


def outfit_harmony(garment_colours):
    """Score an outfit from each garment's main colour.

    garment_colours: {"upper": (r, g, b) or name, ...}. Returns
    {"score": 0-100, "pairs": [{"a", "b", "rule", "score", "why"}], "verdict": str}.
    """
    items = [(g, colour_rgb(c)) for g, c in garment_colours.items() if c is not None]
    pairs = []
    for (ga, ca), (gb, cb) in itertools.combinations(items, 2):
        rule, score, why = pair_relation(ca, cb)
        pairs.append({"a": ga, "b": gb, "rule": rule, "score": score, "why": why})
    if not pairs:
        return {"score": None, "pairs": [], "verdict": "Need at least two garments to judge."}
    score = int(round(np.mean([p["score"] for p in pairs])))
    worst = min(pairs, key=lambda p: p["score"])
    if score >= 85:
        verdict = "Well matched."
    elif score >= 70:
        verdict = "Works, with some contrast."
    else:
        verdict = f"The {worst['a']} and {worst['b']} clash; try changing one of them."
    return {"score": score, "pairs": pairs, "verdict": verdict}


def suggest_colours(garment_colours, target, top=5):
    """Best named colours for `target` (e.g. "dupatta") given the other garments' colours.
    Returns [(name, score, reason)] best first."""
    others = {g: c for g, c in garment_colours.items() if g != target and c is not None}
    out = []
    for name in COLOUR_NAMES:
        res = outfit_harmony({**others, target: name})
        if res["score"] is None:
            continue
        mine = [p for p in res["pairs"] if target in (p["a"], p["b"])]
        # explain with the most informative pair: a colour-wheel rule beats "neutral"
        best = max(mine, key=lambda p: (p["rule"] != "neutral", p["score"]))
        other = best["b"] if best["a"] == target else best["a"]
        neutral = lch(colour_rgb(name))[1] < NEUTRAL_CHROMA
        out.append((name, res["score"], f"{best['rule']} with the {other}: {best['why']}",
                    neutral))
    out.sort(key=lambda x: -x[1])
    # prefer variety: at most two neutral colours in the list
    picked, neutrals = [], 0
    for *item, is_neutral in out:
        if is_neutral and neutrals >= 2:
            continue
        neutrals += is_neutral
        picked.append(tuple(item))
        if len(picked) == top:
            break
    return picked
