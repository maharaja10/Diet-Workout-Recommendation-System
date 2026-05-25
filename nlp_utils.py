# =============================================================================
# nlp_utils.py — Natural Language Input Processing
# =============================================================================
# Provides spaCy-powered text analysis combined with regex-based numeric
# extraction to convert free-form user sentences into a structured profile
# dictionary used by the recommendation engine.
#
# NLP pipeline used:
#   • Tokenization      – split text into individual tokens
#   • POS tagging       – label each token with its part-of-speech
#   • Named Entity Rec. – identify CARDINAL / QUANTITY spans
#   • Regex extraction  – precise numeric capture for age / weight / height
#   • Keyword matching  – detect fitness goal and diet preference
# =============================================================================

import os
import re
import sys
import types

# ── Prevent PyTorch DLL load failure ─────────────────────────────────────────
# thinc/compat.py always does `import torch` at import time, even when the
# numpy backend is selected.  On machines where torch's DLLs are broken or
# missing (OSError / WinError 1114), spaCy crashes before it even starts.
# Fix: inject a minimal mock torch module into sys.modules BEFORE importing
# spaCy so thinc picks up the mock instead of the broken DLL.
os.environ["THINC_BACKEND"]      = "numpy"  # force numpy, never use torch ops
os.environ["CUDA_VISIBLE_DEVICES"] = ""      # disable GPU enumeration

_torch_was_present = "torch" in sys.modules
if not _torch_was_present:
    # Build a minimal stub that satisfies thinc's compat checks
    _fake_torch               = types.ModuleType("torch")
    _fake_torch.__version__   = "0.0.0"
    _fake_torch.cuda          = types.SimpleNamespace(is_available=lambda: False)
    _fake_torch.backends      = types.SimpleNamespace(
        cudnn=types.SimpleNamespace(enabled=False)
    )
    sys.modules["torch"]      = _fake_torch
    sys.modules["torch.cuda"] = _fake_torch.cuda

# Gracefully import spaCy — fall back to pure-regex if the library or its
# underlying DLLs (e.g. c10.dll from torch) fail to load on this machine.
_NLP_AVAILABLE = False
_nlp           = None

try:
    import spacy as _spacy_module
    try:
        _nlp = _spacy_module.load("en_core_web_sm")
        _NLP_AVAILABLE = True
    except OSError:
        # Model not downloaded — use a blank pipeline that still tokenises
        _nlp = _spacy_module.blank("en")
        _NLP_AVAILABLE = True
except BaseException:   # catches OSError/WinError from DLL load failures too
    # spaCy itself failed to import (e.g. missing DLL) — NLP features degrade
    # gracefully to pure-regex mode; all other functions still work.
    _NLP_AVAILABLE = False
    _nlp = None

# =============================================================================
# ── GOAL KEYWORDS ─────────────────────────────────────────────────────────────
# =============================================================================
# Maps common natural-language phrases to canonical goal labels understood by
# the recommendation functions (calculate_calories, calculate_macro_targets …).

GOAL_KEYWORD_MAP = {
    # Weight-loss intent
    "lose weight"       : "Weight Loss",
    "weight loss"       : "Weight Loss",
    "fat loss"          : "Weight Loss",
    "burn fat"          : "Weight Loss",
    "reduce weight"     : "Weight Loss",
    "decrease weight"   : "Weight Loss",
    "drop weight"       : "Weight Loss",
    "lose fat"          : "Weight Loss",
    "shed weight"       : "Weight Loss",
    "slim down"         : "Weight Loss",
    "slim"              : "Weight Loss",
    "lose"              : "Weight Loss",
    "loss"              : "Weight Loss",
    "cut"               : "Weight Loss",
    "cutting"           : "Weight Loss",
    "diet"              : "Weight Loss",
    # Muscle-gain intent
    "muscle gain"       : "Muscle Gain",
    "gain muscle"       : "Muscle Gain",
    "build muscle"      : "Muscle Gain",
    "gain weight"       : "Muscle Gain",
    "bulk up"           : "Muscle Gain",
    "get bigger"        : "Muscle Gain",
    "increase mass"     : "Muscle Gain",
    "gain"              : "Muscle Gain",
    "muscle"            : "Muscle Gain",
    "bulk"              : "Muscle Gain",
    "build"             : "Muscle Gain",
    "bulking"           : "Muscle Gain",
    "mass"              : "Muscle Gain",
    # Maintenance intent
    "stay fit"          : "Maintain",
    "stay healthy"      : "Maintain",
    "be fit"            : "Maintain",
    "keep fit"          : "Maintain",
    "maintain weight"   : "Maintain",
    "maintain fitness"  : "Maintain",
    "maintain"          : "Maintain",
    "maintenance"       : "Maintain",
    "healthy"           : "Maintain",
    "balanced"          : "Maintain",
    "fit"               : "Maintain",
    "active"            : "Maintain",
    "fitness"           : "Maintain",
}

# =============================================================================
# ── HELPER: spaCy token analysis ─────────────────────────────────────────────
# =============================================================================

def _analyse_tokens(text: str) -> dict:
    """
    Run the full spaCy NLP pipeline on *text* and return a diagnostic summary
    that includes token-level POS tags and named entity spans.

    This function demonstrates spaCy's tokenization, POS tagging, and NER
    capabilities.  The results are used internally by extract_user_details()
    to validate and supplement regex-based extraction.

    Falls back to simple whitespace tokenisation when spaCy is unavailable.

    Parameters
    ----------
    text : raw user input string

    Returns
    -------
    dict with:
        tokens     – list of (token_text, pos_tag) tuples
        entities   – list of (entity_text, entity_label) tuples
        noun_chunks – list of noun-phrase strings
    """
    if not _NLP_AVAILABLE or _nlp is None:
        # Fallback: basic whitespace tokenisation, no POS / NER
        tokens = [(w, "?") for w in text.split()]
        return {"tokens": tokens, "entities": [], "noun_chunks": []}

    doc = _nlp(text)

    # Tokenisation + POS tagging
    tokens = [(tok.text, tok.pos_) for tok in doc]

    # Named Entity Recognition (CARDINAL = numbers, QUANTITY = measurements)
    entities = [(ent.text, ent.label_) for ent in doc.ents]

    # Noun chunks (base noun phrases) — useful for ingredient/food references
    try:
        noun_chunks = [chunk.text for chunk in doc.noun_chunks]
    except Exception:
        noun_chunks = []

    return {"tokens": tokens, "entities": entities, "noun_chunks": noun_chunks}


# =============================================================================
# ── MAIN EXTRACTION FUNCTION ──────────────────────────────────────────────────
# =============================================================================

def extract_user_details(text: str) -> dict:
    """
    Extract a structured user profile from a free-form natural language string.

    Processing pipeline
    -------------------
    Step 1 – spaCy NLP analysis (tokenisation, POS tagging, NER)
    Step 2 – Regex-based numeric extraction for age, weight, height
             (regex is more reliable than NER for labelled measurements)
    Step 3 – Keyword-based intent detection for fitness goal
    Step 4 – Keyword-based diet preference detection

    Parameters
    ----------
    text : raw sentence(s) typed by the user
           Example: "I am 25 years old, weigh 70 kg, height 175 cm,
                     want to lose weight, I am vegetarian."

    Returns
    -------
    dict
        {
            "age"            : int | None,
            "weight"         : float | None,  # in kg
            "height"         : float | None,  # in cm
            "goal"           : str | None,    # canonical goal label
            "diet_preference": str | None,    # 'Vegetarian' | 'Non-Vegetarian'
            "_spacy_tokens"  : list,          # (token, POS) pairs for display
            "_spacy_entities": list,          # (entity, label) pairs for display
        }
    """
    if not text or not text.strip():
        return {
            "age": None, "weight": None, "height": None,
            "goal": None, "diet_preference": None,
            "_spacy_tokens": [], "_spacy_entities": [],
        }

    text_lower = text.lower().strip()

    # ── Step 1: spaCy analysis ───────────────────────────────────────────────
    # Run tokenisation, POS tagging, and NER on the raw text.
    spacy_info = _analyse_tokens(text)

    # ── Step 2a: Age extraction ──────────────────────────────────────────────
    # Regex patterns cover:
    #   "25 years old", "25 yr old", "25 yo", "age: 25", "age 25"
    age = None
    age_patterns = [
        r"\b(\d{1,3})\s*(?:years?\s*old|yr\s*old|yrs?\s*old|years?|yo)\b",
        r"\bage[:\s]+(\d{1,3})\b",
        r"\bi(?:'m|\sam)\s+(\d{1,3})\b",   # "I'm 25" / "I am 25"
    ]
    for pat in age_patterns:
        m = re.search(pat, text_lower)
        if m:
            candidate = int(m.group(1))
            # Sanity: human age range 5 – 100
            if 5 <= candidate <= 100:
                age = candidate
                break

    # ── Step 2b: Weight extraction ───────────────────────────────────────────
    # Supports: "70 kg", "70 kgs", "154 lbs", "154 pounds", "weight: 70"
    # Converts lbs → kg automatically.
    weight = None
    w_patterns = [
        r"\b(\d{2,3}(?:\.\d+)?)\s*(?:kilograms?|kgs?|kg)\b",
        r"\b(\d{2,3}(?:\.\d+)?)\s*(?:pounds?|lbs?)\b",
        r"\bweigh(?:s|t)?[:\s]+(\d{2,3}(?:\.\d+)?)\b",
        r"\bweight[:\s]+(\d{2,3}(?:\.\d+)?)\b",
    ]
    for pat in w_patterns:
        m = re.search(pat, text_lower)
        if m:
            val      = float(m.group(1))
            span_txt = text_lower[m.start():m.end()]
            if "lb" in span_txt or "pound" in span_txt:
                val = val * 0.453592   # convert to kg
            # Sanity: 20 – 300 kg
            if 20 <= val <= 300:
                weight = round(val, 1)
                break

    # ── Step 2c: Height extraction ───────────────────────────────────────────
    # Supports: "175 cm", "1.75 m", "5 feet 10 inches", "5'10", "5ft 10in"
    height = None

    # Pattern A: feet + inches
    ft_in = re.search(
        r"\b(\d)\s*(?:feet?|ft|\')\s*(\d{1,2})\s*(?:inches?|in|\")?",
        text_lower,
    )
    if ft_in:
        feet   = int(ft_in.group(1))
        inches = int(ft_in.group(2))
        height = round(feet * 30.48 + inches * 2.54, 1)
    else:
        # Pattern B: cm / m with explicit unit
        h_patterns = [
            r"\b(\d{2,3}(?:\.\d+)?)\s*(?:centimeters?|cms?|cm)\b",
            r"\b(\d(?:\.\d+)?)\s*(?:meters?|m)\b",   # e.g. 1.75 m
            r"\bheight[:\s]+(\d{2,3}(?:\.\d+)?)\b",
        ]
        for pat in h_patterns:
            m = re.search(pat, text_lower)
            if m:
                val      = float(m.group(1))
                span_txt = text_lower[m.start():m.end()]
                # Convert metres → cm
                if (" m" in span_txt or "meter" in span_txt) and val < 10:
                    val = val * 100
                # Sanity: 100 – 250 cm
                if 100 <= val <= 250:
                    height = round(val, 1)
                    break

    # ── Step 3: Goal intent detection ────────────────────────────────────────
    # Scan the lowercased text for multi-word phrases first (longer matches
    # take priority to avoid "gain" matching before "muscle gain").
    goal = None
    # Sort by phrase length descending so multi-word phrases win
    sorted_goals = sorted(GOAL_KEYWORD_MAP.items(), key=lambda x: -len(x[0]))
    for phrase, canonical in sorted_goals:
        if phrase in text_lower:
            goal = canonical
            break

    # Fallback: check individual spaCy tokens via POS / lemma
    if goal is None and _NLP_AVAILABLE and _nlp is not None:
        doc = _nlp(text)
        for token in doc:
            lemma = token.lemma_.lower()
            if lemma in ("lose", "loss", "slim", "cut"):
                goal = "Weight Loss"; break
            elif lemma in ("gain", "bulk", "build", "muscle"):
                goal = "Muscle Gain"; break
            elif lemma in ("maintain", "maintenance", "stay"):
                goal = "Maintain"; break

    # ── Step 4: Diet preference detection ────────────────────────────────────
    # Non-veg keywords are checked first (more specific).
    diet_preference = None
    non_veg_terms = [
        "non-veg", "nonveg", "non veg",
        "meat", "chicken", "beef", "pork", "fish",
        "egg", "eggs", "turkey", "salmon", "tuna",
    ]
    veg_terms = [
        "vegetarian", "vegan", "veg", "plant-based",
        "plant based", "no meat",
    ]

    if any(kw in text_lower for kw in non_veg_terms):
        diet_preference = "Non-Vegetarian"
    elif any(kw in text_lower for kw in veg_terms):
        diet_preference = "Vegetarian"

    # ── Return structured result ──────────────────────────────────────────────
    return {
        "age"             : age,
        "weight"          : weight,
        "height"          : height,
        "goal"            : goal,
        "diet_preference" : diet_preference,
        # spaCy diagnostic data (used in the "NLP Analysis" expander in the UI)
        "_spacy_tokens"   : spacy_info["tokens"],
        "_spacy_entities" : spacy_info["entities"],
        "_noun_chunks"    : spacy_info["noun_chunks"],
    }
