from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image


@dataclass
class OCRResult:
    text: str
    decimals: List[float]
    integers: List[int]
    percents: List[float]
    score_pairs: List[Tuple[int, int]]


@dataclass
class PresetParseResult:
    preset_name: str
    confidence: str
    notes: List[str]
    suggestions: Dict[str, float | int | None]


@dataclass
class AutoPackResult:
    suggestions: Dict[str, float | int | bool | None]
    field_confidence: Dict[str, str]
    field_sources: Dict[str, str]
    detected_layouts: Dict[str, str]
    notes: List[str]
    raw_texts: Dict[str, str]


STAT_KEYWORDS = {
    'fg': ['field goals', 'fg%', 'fg ', '2 points', '2-point', '2pt'],
    'tp': ['three pointers', '3pt', '3-pt', '3 points', '3pts', '3 point'],
    'ft': ['free throws', 'ft ', 'fts', 'free-throws'],
    'q1': ['1q', 'q1', '1st quarter', 'quarter 1'],
    'q2': ['2q', 'q2', '2nd quarter', 'quarter 2'],
}
FIELD_ORDER = ['q1_total', 'q2_total', 'ht_total', 'live_line', 'ht_fta_total', 'ht_lead_abs', 'ht_fg_avg_pct', 'ht_3pt_avg_pct']


def _prepare_image(pil_img: Image.Image, mode: str) -> np.ndarray:
    arr = np.array(pil_img.convert('RGB'))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if mode == 'grayscale':
        return gray
    if mode == 'threshold':
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th
    if mode == 'invert_threshold':
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return 255 - th
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    sharp = cv2.addWeighted(gray, 1.8, blur, -0.8, 0)
    _, th = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def _crop_image(pil_img: Image.Image, crop_mode: str) -> Image.Image:
    w, h = pil_img.size
    if crop_mode == 'full':
        return pil_img
    if crop_mode == 'top_half':
        return pil_img.crop((0, 0, w, h // 2))
    if crop_mode == 'bottom_half':
        return pil_img.crop((0, h // 2, w, h))
    if crop_mode == 'middle_band':
        return pil_img.crop((0, int(h * 0.25), w, int(h * 0.75)))
    if crop_mode == 'top_third':
        return pil_img.crop((0, 0, w, h // 3))
    if crop_mode == 'bottom_third':
        return pil_img.crop((0, int(h * 0.66), w, h))
    return pil_img


def run_ocr(uploaded_bytes: bytes, preprocess_mode: str = 'threshold', crop_mode: str = 'full') -> OCRResult:
    pil_img = Image.open(io.BytesIO(uploaded_bytes))
    cropped = _crop_image(pil_img, crop_mode)
    prepared = _prepare_image(cropped, preprocess_mode)
    text = pytesseract.image_to_string(prepared, config='--oem 3 --psm 6')

    score_pairs = []
    for a, b in re.findall(r'(?<!\d)(\d{1,3})\s*[-:]\s*(\d{1,3})(?!\d)', text):
        ia, ib = int(a), int(b)
        if 0 <= ia <= 160 and 0 <= ib <= 160:
            score_pairs.append((ia, ib))

    percents = [float(x) for x in re.findall(r'(?<!\d)(\d{1,2}(?:\.\d)?)\s*%', text)]
    decimals = [float(x) for x in re.findall(r'(?<!\d)(\d{2,3}\.\d)(?!\d)', text)]
    decimals = [x for x in decimals if 0 <= x <= 260]
    integers = [int(x) for x in re.findall(r'(?<![\d.])(\d{1,3})(?![\d.])', text)]
    integers = [x for x in integers if 0 <= x <= 260]

    return OCRResult(
        text=text,
        decimals=sorted(set(decimals)),
        integers=sorted(set(integers)),
        percents=sorted(set(percents)),
        score_pairs=sorted(set(score_pairs)),
    )


def build_candidate_pool(results: List[OCRResult]) -> Dict[str, List]:
    decimals: List[float] = []
    integers: List[int] = []
    percents: List[float] = []
    score_pairs: List[Tuple[int, int]] = []
    for r in results:
        decimals.extend(r.decimals)
        integers.extend(r.integers)
        percents.extend(r.percents)
        score_pairs.extend(r.score_pairs)

    unique_decimals = sorted(set(decimals))
    unique_integers = sorted(set(integers))
    unique_percents = sorted(set(percents))
    unique_pairs = sorted(set(score_pairs))

    return {
        'live_line': sorted(set([x for x in unique_decimals if 120 <= x <= 260])),
        'ht_total': sorted(set([x for x in unique_decimals if 60 <= x <= 120] + [float(x) for x in unique_integers if 60 <= x <= 120])),
        'fta': sorted(set([x for x in unique_integers if 0 <= x <= 40])),
        'lead': sorted(set([abs(a - b) for a, b in unique_pairs if 0 <= abs(a - b) <= 40])),
        'percent': unique_percents,
        'score_pairs': unique_pairs,
        'q_totals': sorted(set([float(x) for x in unique_integers if 10 <= x <= 55])),
    }


def _normalize_text(text: str) -> str:
    text = text.replace('—', '-').replace('–', '-')
    text = text.replace('lQ', '1Q').replace('IQ', '1Q').replace('OQ', '0Q')
    text = text.replace('Free Throw', 'Free Throws').replace('Field Goal', 'Field Goals')
    return text.replace('S8', '58')


def detect_preset(texts: List[str]) -> str:
    merged = _normalize_text('\n'.join(texts)).lower()
    flashscore_hits = sum(1 for kw in ['flashscore', 'field goals', 'three pointers', 'free throws', 'quarter', '1q', '2q'] if kw in merged)
    oddsportal_hits = sum(1 for kw in ['oddsportal', 'over', 'under', 'opening odds', 'closing odds'] if kw in merged)
    if flashscore_hits >= 4:
        return 'Guven Custom Mixed Pack'
    if flashscore_hits >= oddsportal_hits and flashscore_hits >= 2:
        return 'Flashscore-like'
    if oddsportal_hits >= 2:
        return 'OddsPortal-like'
    return 'Generic'


def _line_percents(line: str) -> List[float]:
    return [float(x) for x in re.findall(r'(?<!\d)(\d{1,2}(?:\.\d)?)\s*%', line)]


def _line_pairs(line: str) -> List[Tuple[int, int]]:
    return [(int(a), int(b)) for a, b in re.findall(r'(?<!\d)(\d{1,3})\s*[-:]\s*(\d{1,3})(?!\d)', line)]


def _line_made_attempt(line: str) -> List[Tuple[int, int]]:
    return [(int(a), int(b)) for a, b in re.findall(r'(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})(?!\d)', line)]


def _first_or_none(items: List[float | int]) -> float | int | None:
    return items[0] if items else None


def _best_live_line(lines: List[str], pool: Dict[str, List]) -> float | int | None:
    targeted: List[float] = []
    for line in lines:
        ll = line.lower()
        if any(k in ll for k in ['over', 'under', 'total', 'o/u', 'ou', 'asian']):
            targeted.extend([float(x) for x in re.findall(r'(?<!\d)(\d{2,3}\.\d)(?!\d)', line)])
    targeted = [x for x in targeted if 120 <= x <= 260]
    if targeted:
        return sorted(targeted, reverse=True)[0]
    return _first_or_none(sorted(pool['live_line'], reverse=True))


def _extract_stats_from_lines(lines: List[str]) -> Dict[str, float | int | None]:
    fg_pcts: List[float] = []
    tp_pcts: List[float] = []
    q1_total = None
    q2_total = None
    fta_total = None
    score_pairs: List[Tuple[int, int]] = []

    for line in lines:
        ll = line.lower()
        if any(k in ll for k in STAT_KEYWORDS['fg']):
            fg_pcts.extend(_line_percents(line))
            pairs = _line_made_attempt(line)
            if len(pairs) >= 2 and len(fg_pcts) < 2:
                fg_pcts.extend([round((m / a) * 100, 1) for m, a in pairs[:2] if a])
        if any(k in ll for k in STAT_KEYWORDS['tp']):
            tp_pcts.extend(_line_percents(line))
            pairs = _line_made_attempt(line)
            if len(pairs) >= 2 and len(tp_pcts) < 2:
                tp_pcts.extend([round((m / a) * 100, 1) for m, a in pairs[:2] if a])
        if any(k in ll for k in STAT_KEYWORDS['ft']):
            pairs = _line_made_attempt(line)
            if len(pairs) >= 2:
                fta_total = sum(b for _, b in pairs[:2])
        if any(k in ll for k in STAT_KEYWORDS['q1']):
            pairs = _line_pairs(line)
            if pairs:
                q1_total = pairs[0][0] + pairs[0][1]
        if any(k in ll for k in STAT_KEYWORDS['q2']):
            pairs = _line_pairs(line)
            if pairs:
                q2_total = pairs[0][0] + pairs[0][1]
        score_pairs.extend(_line_pairs(line))

    return {
        'q1_total': q1_total,
        'q2_total': q2_total,
        'ht_fta_total': fta_total,
        'ht_fg_avg_pct': round((fg_pcts[0] + fg_pcts[1]) / 2, 1) if len(fg_pcts) >= 2 else None,
        'ht_3pt_avg_pct': round((tp_pcts[0] + tp_pcts[1]) / 2, 1) if len(tp_pcts) >= 2 else None,
        'ht_lead_abs': abs(score_pairs[0][0] - score_pairs[0][1]) if score_pairs else None,
        'score_pairs_found': len(score_pairs),
    }


def _apply_guven_mixed_pack(lines: List[str], pool: Dict[str, List], notes: List[str], suggestions: Dict[str, float | int | None]):
    stats = _extract_stats_from_lines(lines)
    for key in ['q1_total', 'q2_total', 'ht_fta_total', 'ht_fg_avg_pct', 'ht_3pt_avg_pct', 'ht_lead_abs']:
        if stats.get(key) is not None:
            suggestions[key] = stats[key]
    if suggestions['live_line'] is None:
        suggestions['live_line'] = _best_live_line(lines, pool)
    if suggestions['q1_total'] is None and pool['q_totals']:
        suggestions['q1_total'] = pool['q_totals'][0]
    if suggestions['q2_total'] is None and len(pool['q_totals']) >= 2:
        suggestions['q2_total'] = pool['q_totals'][1]
    if suggestions['ht_total'] is None and suggestions['q1_total'] is not None and suggestions['q2_total'] is not None:
        suggestions['ht_total'] = round(float(suggestions['q1_total']) + float(suggestions['q2_total']), 1)
        notes.append('HT total built from Q1+Q2 in Guven mixed workflow.')
    if suggestions['ht_total'] is None:
        suggestions['ht_total'] = _first_or_none(sorted(pool['ht_total']))
    if suggestions['ht_fta_total'] is None:
        suggestions['ht_fta_total'] = _first_or_none(sorted(pool['fta']))
    if suggestions['ht_lead_abs'] is None:
        suggestions['ht_lead_abs'] = _first_or_none(sorted(pool['lead']))
    notes.append('Guven Custom Mixed Pack: stats + scoreboard + odds akışı için ağırlıklı parser çalıştı.')


def _apply_guven_stats_table(lines: List[str], pool: Dict[str, List], notes: List[str], suggestions: Dict[str, float | int | None]):
    stats = _extract_stats_from_lines(lines)
    for key in ['ht_fta_total', 'ht_fg_avg_pct', 'ht_3pt_avg_pct']:
        if stats.get(key) is not None:
            suggestions[key] = stats[key]
    if suggestions['ht_fta_total'] is None:
        suggestions['ht_fta_total'] = _first_or_none(sorted(pool['fta']))
    if suggestions['ht_fg_avg_pct'] is None and len(pool['percent']) >= 2:
        suggestions['ht_fg_avg_pct'] = round((pool['percent'][0] + pool['percent'][1]) / 2, 1)
    if suggestions['ht_3pt_avg_pct'] is None and len(pool['percent']) >= 4:
        suggestions['ht_3pt_avg_pct'] = round((pool['percent'][2] + pool['percent'][3]) / 2, 1)
    notes.append('Guven Stats Table preset aktif.')


def _apply_guven_scoreboard(lines: List[str], pool: Dict[str, List], notes: List[str], suggestions: Dict[str, float | int | None]):
    stats = _extract_stats_from_lines(lines)
    if stats.get('q1_total') is not None:
        suggestions['q1_total'] = stats['q1_total']
    if stats.get('q2_total') is not None:
        suggestions['q2_total'] = stats['q2_total']
    if stats.get('ht_lead_abs') is not None:
        suggestions['ht_lead_abs'] = stats['ht_lead_abs']
    if suggestions['q1_total'] is None and pool['q_totals']:
        suggestions['q1_total'] = pool['q_totals'][0]
    if suggestions['q2_total'] is None and len(pool['q_totals']) >= 2:
        suggestions['q2_total'] = pool['q_totals'][1]
    if suggestions['ht_total'] is None and suggestions['q1_total'] is not None and suggestions['q2_total'] is not None:
        suggestions['ht_total'] = round(float(suggestions['q1_total']) + float(suggestions['q2_total']), 1)
    if suggestions['ht_total'] is None:
        suggestions['ht_total'] = _first_or_none(sorted(pool['ht_total']))
    if suggestions['ht_lead_abs'] is None:
        suggestions['ht_lead_abs'] = _first_or_none(sorted(pool['lead']))
    notes.append('Guven Scoreboard preset aktif.')


def parse_with_preset(results: List[OCRResult], preset_name: str, candidate_pool: Dict[str, List]) -> PresetParseResult:
    notes: List[str] = []
    suggestions: Dict[str, float | int | None] = {k: None for k in FIELD_ORDER}
    all_text = _normalize_text('\n'.join(r.text for r in results))
    lines = [ln.strip() for ln in all_text.splitlines() if ln.strip()]
    merged_lower = all_text.lower()

    if preset_name == 'Auto detect':
        preset_name = detect_preset([r.text for r in results])
        notes.append(f'Auto-detected preset: {preset_name}')

    if preset_name == 'Guven Custom Mixed Pack':
        _apply_guven_mixed_pack(lines, candidate_pool, notes, suggestions)
    elif preset_name == 'Guven Stats Table':
        _apply_guven_stats_table(lines, candidate_pool, notes, suggestions)
    elif preset_name == 'Guven Scoreboard':
        _apply_guven_scoreboard(lines, candidate_pool, notes, suggestions)
    elif preset_name == 'Flashscore-like':
        stats = _extract_stats_from_lines(lines)
        for key in ['q1_total', 'q2_total', 'ht_fta_total', 'ht_fg_avg_pct', 'ht_3pt_avg_pct', 'ht_lead_abs']:
            if stats.get(key) is not None:
                suggestions[key] = stats[key]
        suggestions['live_line'] = _best_live_line(lines, candidate_pool)
        notes.append('Flashscore-like parser çalıştı.')
    elif preset_name == 'OddsPortal-like':
        suggestions['live_line'] = _best_live_line(lines, candidate_pool)
        if candidate_pool['ht_total']:
            suggestions['ht_total'] = _first_or_none(sorted(candidate_pool['ht_total']))
        if candidate_pool['score_pairs']:
            a, b = candidate_pool['score_pairs'][0]
            suggestions['ht_lead_abs'] = abs(a - b)
        notes.append('OddsPortal-like parser çalıştı.')
    else:
        suggestions['live_line'] = _first_or_none(sorted(candidate_pool['live_line'], reverse=True))
        suggestions['ht_total'] = _first_or_none(sorted(candidate_pool['ht_total']))
        suggestions['ht_fta_total'] = _first_or_none(sorted(candidate_pool['fta']))
        suggestions['ht_lead_abs'] = _first_or_none(sorted(candidate_pool['lead']))
        if len(candidate_pool['percent']) >= 2:
            suggestions['ht_fg_avg_pct'] = round((candidate_pool['percent'][0] + candidate_pool['percent'][1]) / 2, 1)
        if len(candidate_pool['percent']) >= 4:
            suggestions['ht_3pt_avg_pct'] = round((candidate_pool['percent'][2] + candidate_pool['percent'][3]) / 2, 1)
        notes.append('Generic preset active.')

    if suggestions['ht_total'] is None and suggestions['q1_total'] is not None and suggestions['q2_total'] is not None:
        suggestions['ht_total'] = round(float(suggestions['q1_total']) + float(suggestions['q2_total']), 1)
        notes.append('HT total backfilled from Q1 + Q2 totals.')
    if suggestions['q1_total'] is None and candidate_pool['q_totals']:
        suggestions['q1_total'] = _first_or_none(candidate_pool['q_totals'])
    if suggestions['q2_total'] is None and len(candidate_pool['q_totals']) >= 2:
        suggestions['q2_total'] = candidate_pool['q_totals'][1]

    populated = sum(v is not None for v in suggestions.values())
    confidence = 'high' if populated >= 6 else 'medium' if populated >= 4 else 'low'
    if 'oddsportal' in merged_lower and preset_name not in {'OddsPortal-like', 'Guven Custom Mixed Pack'}:
        notes.append('OddsPortal benzeri satırlar da var.')
    if 'flashscore' in merged_lower and preset_name not in {'Flashscore-like', 'Guven Custom Mixed Pack', 'Guven Stats Table', 'Guven Scoreboard'}:
        notes.append('Flashscore benzeri satırlar da var.')
    return PresetParseResult(preset_name=preset_name, confidence=confidence, notes=notes, suggestions=suggestions)


def _classify_layout(text: str) -> str:
    low = _normalize_text(text).lower()
    stat_hits = sum(1 for kw in ['field goals', 'three pointers', 'free throws', 'rebounds', 'assists'] if kw in low)
    odds_hits = sum(1 for kw in ['oddsportal', 'over', 'under', 'opening odds', 'closing odds', 'bookmakers'] if kw in low)
    scoreboard_hits = sum(1 for kw in ['1q', '2q', 'quarter', 'half time', 'halftime', 'current score'] if kw in low)
    if stat_hits >= max(2, odds_hits, scoreboard_hits):
        return 'stats'
    if odds_hits >= max(2, stat_hits, scoreboard_hits):
        return 'odds'
    if scoreboard_hits >= 1 or re.search(r'\b\d{1,3}\s*[-:]\s*\d{1,3}\b', low):
        return 'scoreboard'
    return 'generic'


def _ocr_variants(raw: bytes) -> List[Tuple[str, OCRResult]]:
    return [
        ('threshold_full', run_ocr(raw, 'threshold', 'full')),
        ('sharpen_full', run_ocr(raw, 'sharpen', 'full')),
        ('threshold_top', run_ocr(raw, 'threshold', 'top_half')),
        ('threshold_mid', run_ocr(raw, 'threshold', 'middle_band')),
    ]


def _vote(counter_map: Dict[str, Counter], field: str, value, weight: int) -> None:
    if value is not None:
        counter_map[field][value] += weight


def _pick_best(counter: Counter, field: str):
    if not counter:
        return None, 'low'
    value, score = counter.most_common(1)[0]
    total = sum(counter.values())
    ratio = (score / total) if total else 0
    if ratio >= 0.66 or score >= 5:
        confidence = 'high'
    elif ratio >= 0.4 or score >= 3:
        confidence = 'medium'
    else:
        confidence = 'low'
    if field in {'ht_fta_total', 'ht_lead_abs'} and value is not None:
        return int(round(float(value))), confidence
    if isinstance(value, (int, float)):
        return float(value), confidence
    return value, confidence


def auto_extract_pack(named_uploads: List[Tuple[str, bytes]]) -> AutoPackResult:
    field_votes: Dict[str, Counter] = {k: Counter() for k in FIELD_ORDER}
    field_sources: Dict[str, str] = {k: '' for k in FIELD_ORDER}
    detected_layouts: Dict[str, str] = {}
    raw_texts: Dict[str, str] = {}
    notes: List[str] = []

    for name, raw in named_uploads:
        best_variant_name = 'threshold_full'
        best_score = -1
        best_text = ''
        best_layout = 'generic'
        best_pool: Dict[str, List] | None = None
        best_ocr: OCRResult | None = None
        best_parse: PresetParseResult | None = None

        for variant_name, ocr in _ocr_variants(raw):
            pool = build_candidate_pool([ocr])
            layout = _classify_layout(ocr.text)
            preset = {'stats': 'Guven Stats Table', 'odds': 'OddsPortal-like', 'scoreboard': 'Guven Scoreboard', 'generic': 'Auto detect'}[layout]
            parsed = parse_with_preset([ocr], preset, pool)
            populated = sum(v is not None for v in parsed.suggestions.values())
            score = populated + {'stats': 2, 'odds': 2, 'scoreboard': 2, 'generic': 0}[layout] + min(len(ocr.score_pairs), 2)
            if score > best_score:
                best_score = score
                best_variant_name = variant_name
                best_text = ocr.text
                best_layout = layout
                best_pool = pool
                best_ocr = ocr
                best_parse = parsed

        if not best_pool or not best_ocr or not best_parse:
            continue
        detected_layouts[name] = f'{best_layout} ({best_variant_name})'
        raw_texts[name] = best_text
        notes.append(f'{name}: {detected_layouts[name]}')

        weight = {'stats': 4, 'odds': 4, 'scoreboard': 4, 'generic': 2}[best_layout]
        for field, value in best_parse.suggestions.items():
            _vote(field_votes, field, value, weight)
            if value is not None and not field_sources[field]:
                field_sources[field] = name

        mixed = parse_with_preset([best_ocr], 'Guven Custom Mixed Pack', best_pool)
        for field, value in mixed.suggestions.items():
            _vote(field_votes, field, value, 2)
            if value is not None and not field_sources[field]:
                field_sources[field] = name

        _vote(field_votes, 'live_line', _first_or_none(sorted(best_pool['live_line'], reverse=True)), 1)
        _vote(field_votes, 'ht_total', _first_or_none(sorted(best_pool['ht_total'])), 1)
        _vote(field_votes, 'ht_fta_total', _first_or_none(sorted(best_pool['fta'])), 1)
        _vote(field_votes, 'ht_lead_abs', _first_or_none(sorted(best_pool['lead'])), 1)
        if best_pool['q_totals']:
            _vote(field_votes, 'q1_total', best_pool['q_totals'][0], 1)
        if len(best_pool['q_totals']) >= 2:
            _vote(field_votes, 'q2_total', best_pool['q_totals'][1], 1)
        if len(best_pool['percent']) >= 2:
            _vote(field_votes, 'ht_fg_avg_pct', round((best_pool['percent'][0] + best_pool['percent'][1]) / 2, 1), 1)
        if len(best_pool['percent']) >= 4:
            _vote(field_votes, 'ht_3pt_avg_pct', round((best_pool['percent'][2] + best_pool['percent'][3]) / 2, 1), 1)

    suggestions: Dict[str, float | int | bool | None] = {}
    field_confidence: Dict[str, str] = {}
    for field in FIELD_ORDER:
        value, conf = _pick_best(field_votes[field], field)
        suggestions[field] = value
        field_confidence[field] = conf

    if suggestions.get('ht_total') is None and suggestions.get('q1_total') is not None and suggestions.get('q2_total') is not None:
        suggestions['ht_total'] = round(float(suggestions['q1_total']) + float(suggestions['q2_total']), 1)
        field_confidence['ht_total'] = 'medium'
        notes.append('HT total otomatik olarak Q1 + Q2 toplamından kuruldu.')

    suggestions['control_team_expected'] = bool((suggestions.get('ht_lead_abs') or 0) >= 10)
    notes.append('Control team varsayımı başlangıçta lead >= 10 ise True yapıldı.')
    if suggestions.get('live_line') is None:
        notes.append('Live line bulunamadı; bu alanı manuel doğrulayın.')
    if suggestions.get('ht_fg_avg_pct') is None or suggestions.get('ht_3pt_avg_pct') is None:
        notes.append('FG/3PT yüzdeleri eksikse stats ekranını daha net yükleyin.')

    return AutoPackResult(
        suggestions=suggestions,
        field_confidence=field_confidence,
        field_sources=field_sources,
        detected_layouts=detected_layouts,
        notes=notes,
        raw_texts=raw_texts,
    )
