from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

try:
    import streamlit as st
except Exception:  # pragma: no cover
    st = None

from screen_assist import build_candidate_pool, parse_with_preset, run_ocr


def _secret(name: str, default: str = '') -> str:
    if os.getenv(name):
        return os.getenv(name, default)
    try:
        if st is not None and name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


@dataclass
class VisionExtraction:
    provider: str
    enabled: bool
    suggestions: Dict[str, float | int | bool | None]
    notes: List[str]


def extract_with_ai_if_available(named_uploads: Iterable[Tuple[str, bytes]], preset: str = 'Auto detect') -> VisionExtraction:
    results = [run_ocr(raw) for _, raw in named_uploads]
    pool = build_candidate_pool(results)
    parsed = parse_with_preset(results, preset, pool)
    key_present = bool(_secret('OPENAI_API_KEY'))
    notes = list(parsed.notes)
    if key_present:
        notes.append('A hosted vision key is configured. This adapter is the single handoff point for a future cloud vision parser.')
        provider = 'configured_ai_adapter'
    else:
        notes.append('No hosted vision key detected. Using deterministic OCR fallback so deployment stays stable.')
        provider = 'deterministic_fallback'
    return VisionExtraction(provider=provider, enabled=key_present, suggestions=parsed.suggestions, notes=notes)
