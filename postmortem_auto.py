from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

from screen_assist import OCRResult, run_ocr


@dataclass
class AutoPostMortemResult:
    suggestions: Dict[str, float | int | bool | None]
    confidence: Dict[str, str]
    raw_texts: Dict[str, str]
    notes: List[str]


def _score_pairs_from_text(text: str) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for a, b in re.findall(r'(?<!\d)(\d{1,3})\s*[-:]\s*(\d{1,3})(?!\d)', text):
        ia, ib = int(a), int(b)
        if 35 <= ia <= 180 and 35 <= ib <= 180:
            pairs.append((ia, ib))
    return pairs


def _find_targeted_lines(text: str, keywords: List[str]) -> List[str]:
    out = []
    for line in text.splitlines():
        ll = line.lower().strip()
        if any(k in ll for k in keywords):
            out.append(line.strip())
    return out


def _pick_final_score(texts: List[str], results: List[OCRResult]) -> Tuple[Tuple[int, int] | None, str]:
    candidates: List[Tuple[int, int]] = []
    targeted: List[Tuple[int, int]] = []
    for txt in texts:
        lines = _find_targeted_lines(txt, ['final', 'full time', 'ft', 'end', 'finished'])
        for line in lines:
            targeted.extend(_score_pairs_from_text(line))
        candidates.extend(_score_pairs_from_text(txt))
    candidates.extend([p for r in results for p in r.score_pairs if 35 <= p[0] <= 180 and 35 <= p[1] <= 180])

    if targeted:
        pair = sorted(targeted, key=lambda x: (x[0] + x[1], max(x), min(x)), reverse=True)[0]
        return pair, 'high'
    if candidates:
        counter = Counter(candidates)
        pair = sorted(counter.items(), key=lambda kv: (kv[1], kv[0][0] + kv[0][1], max(kv[0])), reverse=True)[0][0]
        conf = 'medium' if counter[pair] > 1 else 'low'
        return pair, conf
    return None, 'low'


def _pick_total_line(texts: List[str]) -> Tuple[float | None, str]:
    targeted: List[float] = []
    loose: List[float] = []
    for txt in texts:
        for line in txt.splitlines():
            ll = line.lower()
            vals = [float(x) for x in re.findall(r'(?<!\d)(\d{2,3}\.\d)(?!\d)', line)]
            vals = [v for v in vals if 120 <= v <= 260]
            if not vals:
                continue
            if any(k in ll for k in ['closing', 'closing odds', 'over', 'under', 'total', 'o/u', 'asian']):
                targeted.extend(vals)
            else:
                loose.extend(vals)
    if targeted:
        return sorted(targeted)[0], 'medium'
    if loose:
        return sorted(loose)[0], 'low'
    return None, 'low'


def _detect_ot(texts: List[str]) -> Tuple[bool, str]:
    merged = '\n'.join(texts).lower()
    keywords = ['overtime', 'after ot', 'ot', 'aot']
    if any(k in merged for k in keywords):
        return True, 'high'
    return False, 'medium'


def _detect_failure_reason(went_ot: bool, analysis_decision: str, line_used: float | None, final_total: float | None) -> str:
    if went_ot:
        return 'OT_LOSS'
    if line_used is None or final_total is None:
        return ''
    if analysis_decision in {'LEAN_ALT', 'STRONG_ALT'} and final_total > line_used:
        if final_total - line_used >= 12:
            return 'PACE_WRONG'
        return 'MARKET_CORRECT'
    if analysis_decision == 'PAS' and final_total < line_used:
        return 'bad_pass'
    return ''


def auto_extract_postmortem_pack(named_uploads: List[Tuple[str, bytes]], analysis_row: Dict) -> AutoPostMortemResult:
    notes: List[str] = []
    raw_texts: Dict[str, str] = {}
    ocr_results: List[OCRResult] = []
    for name, data in named_uploads:
        variants = [
            run_ocr(data, preprocess_mode='threshold', crop_mode='full'),
            run_ocr(data, preprocess_mode='enhanced', crop_mode='full'),
            run_ocr(data, preprocess_mode='threshold', crop_mode='top_half'),
        ]
        best = max(variants, key=lambda r: len(r.text))
        raw_texts[name] = best.text
        ocr_results.append(best)

    texts = list(raw_texts.values())
    score_pair, score_conf = _pick_final_score(texts, ocr_results)
    closing_line, line_conf = _pick_total_line(texts)
    went_ot, ot_conf = _detect_ot(texts)

    final_home = score_pair[0] if score_pair else None
    final_away = score_pair[1] if score_pair else None
    final_total = (final_home + final_away) if score_pair else None

    line_used = closing_line if closing_line is not None else analysis_row.get('live_line')
    decision = analysis_row.get('decision', '')
    result_tag = ''
    if final_total is not None and line_used is not None:
        under_hit = final_total < float(line_used)
        if decision in {'LEAN_ALT', 'STRONG_ALT'}:
            result_tag = 'correct' if under_hit else 'wrong'
        elif decision == 'PAS':
            result_tag = 'good_pass' if not under_hit else 'bad_pass'

    failure_reason = _detect_failure_reason(went_ot, decision, line_used, final_total)
    if failure_reason == 'bad_pass':
        failure_reason = ''

    suggestions = {
        'final_home_score': final_home,
        'final_away_score': final_away,
        'final_total': final_total,
        'closing_total_line': closing_line,
        'line_used_for_grading': line_used,
        'went_ot': went_ot,
        'result_tag': result_tag,
        'failure_reason': failure_reason,
    }
    confidence = {
        'final_score': score_conf,
        'closing_total_line': line_conf,
        'went_ot': ot_conf,
    }

    if score_pair:
        notes.append(f'Final score candidate: {final_home}-{final_away}')
    else:
        notes.append('Final score not confidently extracted.')
    if closing_line is not None:
        notes.append(f'Closing total line candidate: {closing_line}')
    else:
        notes.append('Closing line not found; grading fallback is live analysis line.')
    if went_ot:
        notes.append('Overtime keyword detected.')

    return AutoPostMortemResult(
        suggestions=suggestions,
        confidence=confidence,
        raw_texts=raw_texts,
        notes=notes,
    )
