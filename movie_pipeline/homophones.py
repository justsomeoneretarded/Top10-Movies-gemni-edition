"""Exact dictionary pronunciations for standalone spoken-title verification.

This is recognition normalization, not a TTS respelling table. No script words,
audio bytes, numeric ranks or subtitle text are changed.
"""
from __future__ import annotations

import re
from functools import lru_cache


@lru_cache(maxsize=1)
def _lexicon() -> dict:
    try:
        import cmudict
    except ImportError:
        # A missing optional normalization route must never accept uncertain speech.
        return {}
    return cmudict.dict()


@lru_cache(maxsize=2048)
def pronunciation_forms(token: str) -> frozenset[str]:
    """Known complete English pronunciations, retaining vowel and consonant identity."""
    if not re.fullmatch(r"[a-z]{1,64}", token):
        return frozenset()
    variants = _lexicon().get(token, ())
    forms = set()
    for phones in variants[:4]:
        if not phones:
            continue
        variants_for_accent = [phones]
        # English smoothing before r: mayor/mare, payer/pair and layer/lair
        # can be homophones. This is a final-phoneme dialect rule, not a list
        # of film-title aliases or approximate consonant-only matching.
        if len(phones) >= 2 and phones[-2:] == ["EY1", "ER0"]:
            variants_for_accent.append([*phones[:-2], "EH1", "R"])
        for variant in variants_for_accent:
            forms.add("@" + ".".join(re.sub(r"\d", "", phone) for phone in variant))
    return frozenset(forms)
