"""Match the CPU/GPU names of a listing to PassMark benchmark names.

The old code kept a hand-written dictionary of ~100 GPU names, which went
stale whenever a new laptop came out and contained a few wrong entries (a GTX
1650 mapped to a GTX 1060, an RX 6500M mapped to an RX 6650M...). Laptops
whose GPU was not in the dictionary were silently dropped, which removed
about a third of the listing.

The matcher below works on tokens instead:
  * a benchmark name is only a candidate if it contains every model token of
    the laptop's name (tokens with digits, plus suffixes like Ti / Super / XT),
  * among candidates the closest string wins, with a penalty for extra model
    tokens (so "RTX 3050" prefers "RTX 3050 Laptop GPU" over "RTX 3050 Ti"),
  * a name with no model token at all ("Intel Graphics") is only matched by
    a near-exact string, otherwise it stays unmatched instead of guessed.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache

import pandas as pd

# Manual fixes for names the matcher gets wrong. Keys are the cleaned laptop
# names (see clean_cpu_name / clean_gpu_name), values exact PassMark names.
CPU_OVERRIDES: dict[str, str] = {}
GPU_OVERRIDES: dict[str, str] = {}

_SUFFIXES = {"ti", "super", "xt", "xtx", "max", "plus", "pro", "hx", "hs", "elite", "ultra", "ada"}
_NOISE = {"intel", "amd", "nvidia", "qualcomm", "apple", "silicon", "arm", "geforce",
          "core", "graphics", "the", "with", "processor", "r", "tm", "generation"}


_CORE_COUNT = re.compile(r"\b\d+\s*[- ]?\s*(?:cores?|c(?:oe|œ)urs|c)\b|\b0 mhz\b", re.I)
_SNAPDRAGON_CODE = re.compile(r"\b(X\d)([EP])?-?(\d{2})-?(\d{3})\b", re.I)  # X2E-84-100 == X2E84100
_APPLE_SUFFIX = re.compile(r"\b(M\d)(Pro|Max|Ultra)\b", re.I)  # "M5Pro" -> "M5 Pro"


def normalize(name: str) -> str:
    """Spellings that differ between sites but mean the same chip."""
    def snapdragon(m: re.Match) -> str:
        # Some listings drop the letter ("X2-88-100"); Elite codes use E, Plus codes P.
        letter = m.group(2) or ("P" if re.search(r"\bPlus\b", name, re.I) else "E")
        return (m.group(1) + letter + m.group(3) + m.group(4)).upper()

    if re.search(r"snapdragon", name, re.I):
        name = _SNAPDRAGON_CODE.sub(snapdragon, name)
    name = _APPLE_SUFFIX.sub(r"\1 \2", name)
    name = re.sub(r"\b\d+(?:\.\d+)?\s*TFLOPS\b", " ", name, flags=re.I)
    return _CORE_COUNT.sub(" ", name)  # core counts are variants, not models


def _tokens(name: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize(name).lower())


def _model_tokens(tokens: list[str]) -> set[str]:
    return {t for t in tokens if any(c.isdigit() for c in t) or t in _SUFFIXES}


def clean_cpu_name(raw) -> str:
    if not isinstance(raw, str):
        return ""
    name = re.sub(r"\(\s*\d+\s*c(?:oe|œ)urs.*$", "", raw)  # drop "(8 coeurs x 4.10 GHz)"
    name = re.sub(r"\(\s*\d+\s*/\s*\d+\s*c\s*\)", " ", name)  # Apple "(12 / 18c)"
    name = re.sub(r"\b(i[3579])\s+(\d{4,5}[A-Z]*)\b", r"\1-\2", name)  # "i5 7200U" -> "i5-7200U"
    name = name.split("@")[0]
    return re.sub(r"\s+", " ", name).strip()


def clean_gpu_name(raw) -> str:
    if not isinstance(raw, str):
        return ""
    name = raw.split("Version")[0]
    name = re.sub(r"\(\s*\d+\s*Go\s*\)", " ", name)  # VRAM "(8 Go)"
    name = re.sub(r"\(\s*\d+\s*EU\s*\)", " ", name)  # "(96 EU)"
    name = re.sub(r"\(\s*\d+\s*c(?:oe|œ)urs\s*\)", " ", name)  # Apple "(10 cœurs)"
    name = re.sub(r"\(\s*\d+\s*/\s*\d+\s*c\s*\)", " ", name)  # Apple "(10/10c)"
    name = re.sub(r"\(\s*mobile\s*\)|\bMax-?[QP]\b", " ", name, flags=re.I)
    name = re.sub(r"\s-\s.*$", "", name)  # " - Raptor Lake"
    name = re.sub(r"^(Intel|AMD|Nvidia|Qualcomm|Apple)\s+(?=\1\b)", "", name, flags=re.I)  # "Intel Intel Graphics"
    return re.sub(r"\s+", " ", name).strip()


class BenchMatcher:
    def __init__(self, names: list[str], prefer: str = ""):
        self.names = list(dict.fromkeys(n for n in names if isinstance(n, str)))
        self.prefer = prefer  # preferred variant, e.g. "laptop gpu"
        skip = _NOISE | set(_tokens(prefer))
        self._index = []
        for name in self.names:
            toks = _tokens(name.split("@")[0])
            # The preferred words are left out of the compared text and only
            # give a bonus, so "RTX 5060 Laptop GPU" beats the desktop "RTX 5060".
            self._index.append((name, " ".join(t for t in toks if t not in skip), set(toks), _model_tokens(toks)))

    @lru_cache(maxsize=None)
    def match(self, query: str) -> str | None:
        if not query:
            return None
        q_toks = _tokens(query)
        q_model = _model_tokens(q_toks)
        q_text = " ".join(t for t in q_toks if t not in _NOISE and t not in _tokens(self.prefer))
        # Small bonus for the preferred variant (e.g. "Laptop GPU" rather than
        # the desktop card with the same number). Not for generic names.
        prefer = set(_tokens(self.prefer)) if q_model else set()
        best, best_score = None, 0.0
        for name, text, toks, model in self._index:
            if q_model:
                if not q_model <= toks:
                    continue
                extra = len(model - q_model)
            else:
                extra = 0
            score = SequenceMatcher(None, q_text, text).ratio() - 0.15 * extra
            score += 0.05 * len(prefer & toks)
            if score > best_score:
                best, best_score = name, score
        threshold = 0.5 if q_model else 0.85
        return best if best_score >= threshold else None


def match_column(values: pd.Series, bench_names: list[str], cleaner, overrides: dict, prefer: str = "") -> pd.Series:
    matcher = BenchMatcher(bench_names, prefer)
    cache = {}
    out = []
    for raw in values:
        cleaned = cleaner(raw)
        if cleaned not in cache:
            cache[cleaned] = overrides.get(cleaned) or matcher.match(cleaned)
        out.append(cache[cleaned])
    return pd.Series(out, index=values.index, dtype="object")


def match_cpus(values: pd.Series, bench_names: list[str]) -> pd.Series:
    return match_column(values, bench_names, clean_cpu_name, CPU_OVERRIDES)


def match_gpus(values: pd.Series, bench_names: list[str]) -> pd.Series:
    return match_column(values, bench_names, clean_gpu_name, GPU_OVERRIDES, prefer="laptop gpu")
