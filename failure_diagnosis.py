from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class FailureDiagnosis:
    result_tag: str
    failure_reason: str
    confidence: str
    extracted_final_stats: Dict[str, float | int | None]
    explanation_lines: List[str]


def _safe_json_loads(val: str | None):
    if not val:
        return []
    try:
        return json.loads(val)
    except Exception:
        return []


def _find_lines(text: str, keywords: List[str]) -> List[str]:
    out = []
    for line in text.splitlines():
        ll = line.lower().strip()
        if any(k in ll for k in keywords):
            out.append(line.strip())
    return out


def _numbers(line: str) -> List[float]:
    out: List[float] = []
    for x in re.findall(r'(?<!\d)(\d{1,3}(?:\.\d)?)(?!\d)', line):
        try:
            out.append(float(x))
        except ValueError:
            pass
    return out


def _extract_pct_lines(texts: List[str], keywords: List[str], low: float = 25.0, high: float = 80.0) -> Tuple[float | None, str]:
    vals: List[float] = []
    for txt in texts:
        for line in _find_lines(txt, keywords):
            vals.extend([v for v in _numbers(line) if low <= v <= high])
    if vals:
        # Prefer average-like values rather than extremes.
        vals_sorted = sorted(vals)
        mid = vals_sorted[len(vals_sorted)//2]
        return round(mid, 1), 'medium'
    return None, 'low'


def _extract_total_fta(texts: List[str]) -> Tuple[int | None, str]:
    vals: List[int] = []
    for txt in texts:
        for line in _find_lines(txt, ['free throw', 'free throws', 'ft', 'fta']):
            nums = [int(v) for v in re.findall(r'(?<!\d)(\d{1,2})(?!\d)', line)]
            nums = [n for n in nums if 0 <= n <= 40]
            if len(nums) >= 2:
                vals.append(nums[0] + nums[1])
            elif len(nums) == 1:
                vals.append(nums[0])
    if vals:
        vals.sort()
        return vals[len(vals)//2], 'medium'
    return None, 'low'


def diagnose_failure(analysis_row: Dict, auto_pm_suggestions: Dict, raw_texts: Dict[str, str]) -> FailureDiagnosis:
    texts = list(raw_texts.values())
    decision = str(analysis_row.get('decision', '')).replace('ALT', 'ALT').strip()
    line_used = auto_pm_suggestions.get('line_used_for_grading') or analysis_row.get('live_line')
    final_total = auto_pm_suggestions.get('final_total')
    final_home = auto_pm_suggestions.get('final_home_score')
    final_away = auto_pm_suggestions.get('final_away_score')
    went_ot = bool(auto_pm_suggestions.get('went_ot'))

    result_tag = auto_pm_suggestions.get('result_tag') or ''
    if not result_tag and final_total is not None and line_used is not None:
        under_hit = float(final_total) < float(line_used)
        if str(decision).upper() in {'LEAN ALT', 'STRONG ALT', 'LEAN_ALT', 'STRONG_ALT'}:
            result_tag = 'correct' if under_hit else 'wrong'
        elif str(decision).upper() == 'PAS':
            result_tag = 'good_pass' if not under_hit else 'bad_pass'

    final_fg_avg, fg_conf = _extract_pct_lines(texts, ['field goal', 'fg'])
    final_3pt_avg, tp_conf = _extract_pct_lines(texts, ['3pt', '3-pt', 'three', '3 point'])
    final_fta_total, fta_conf = _extract_total_fta(texts)

    extracted = {
        'final_fg_avg_pct': final_fg_avg,
        'final_3pt_avg_pct': final_3pt_avg,
        'final_fta_total': final_fta_total,
    }

    explain: List[str] = []
    conf_rank = {'low': 0, 'medium': 1, 'high': 2}
    conf = 'medium'

    if went_ot:
        explain.append('Uzatma tespit edildi; ana failure etiketi OT_LOSS.')
        return FailureDiagnosis(result_tag or 'wrong', 'OT_LOSS', 'high', extracted, explain)

    if final_total is None or line_used is None:
        explain.append('Final total veya grading line eksik olduğu için net diagnosis yapılamadı.')
        return FailureDiagnosis(result_tag or '', auto_pm_suggestions.get('failure_reason', ''), 'low', extracted, explain)

    margin = float(final_total) - float(line_used)
    ht_fg = float(analysis_row.get('ht_fg_avg_pct') or 0)
    ht_3pt = float(analysis_row.get('ht_3pt_avg_pct') or 0)
    ht_fta = int(analysis_row.get('ht_fta_total') or 0)
    ht_lead = int(analysis_row.get('ht_lead_abs') or 0)
    ht_total = float(analysis_row.get('ht_total') or 0)
    live_line = float(analysis_row.get('live_line') or 0)
    flags = set(_safe_json_loads(analysis_row.get('flags_json')))
    modules = _safe_json_loads(analysis_row.get('modules_json'))

    if result_tag in {'correct', 'good_pass'}:
        explain.append('Sonuç model kararı ile uyumlu; failure etiketi gerekmiyor.')
        return FailureDiagnosis(result_tag, '', 'high', extracted, explain)

    # Wrong / bad pass diagnosis.
    if final_fta_total is not None:
        explain.append(f'Final FTA adayı: {final_fta_total} (HT FTA: {ht_fta}).')
    if final_fg_avg is not None:
        explain.append(f'Final FG% adayı: {final_fg_avg} (HT FG%: {ht_fg}).')
    if final_3pt_avg is not None:
        explain.append(f'Final 3PT% adayı: {final_3pt_avg} (HT 3PT%: {ht_3pt}).')
    explain.append(f'Grading margin: {margin:.1f} (final total {final_total} vs line {line_used}).')

    # Priority rules.
    if final_fta_total is not None and (final_fta_total >= max(42, ht_fta + 18)):
        explain.append('Final FTA seviyesi HT tabanına göre aşırı yükselmiş görünüyor.')
        conf = 'medium' if fta_conf == 'medium' else 'low'
        return FailureDiagnosis(result_tag, 'FT_SPIKE', conf, extracted, explain)

    close_final = final_home is not None and final_away is not None and abs(float(final_home) - float(final_away)) <= 6
    if close_final and margin > 0 and (ht_lead <= 4 or 'CLUTCH_FOUL_RISK' in flags):
        explain.append('Maç finalde yakın kapanmış; clutch / son dakika faul etkisi olası.')
        return FailureDiagnosis(result_tag, 'CLUTCH_FAIL', 'medium', extracted, explain)

    if final_fg_avg is not None:
        fg_holds = final_fg_avg >= max(50.0, ht_fg - 1.0)
        fg_jumps = final_fg_avg >= ht_fg + 1.5
        if (ht_fg >= 52 or 'HIGH_PACE_HIGH_EFFICIENCY' in flags or any('FG çok sıcak' in str(m.get('comment','')) for m in modules if isinstance(m, dict))) and (fg_holds or fg_jumps):
            explain.append('Sıcak şut verimi beklenen kadar düşmemiş; FG regress etmemiş olabilir.')
            return FailureDiagnosis(result_tag, 'FG_HOT_CONTINUE', 'medium' if fg_conf == 'medium' else 'low', extracted, explain)

    second_half_total = float(final_total) - ht_total
    if ht_lead >= 15 and second_half_total >= max(78.0, live_line - ht_total + 4):
        explain.append('İlk yarı farkı büyük olmasına rağmen ikinci yarı skor akışı yüksek kalmış; garbage time etkisi olası.')
        return FailureDiagnosis(result_tag, 'GARBAGE_TIME', 'medium', extracted, explain)

    if margin >= 12:
        explain.append('Çizgi belirgin farkla aşılmış; ana okuma hatası daha çok tempo/oyun akışı tarafında görünüyor.')
        return FailureDiagnosis(result_tag, 'PACE_WRONG', 'medium', extracted, explain)

    explain.append('Market çizgisi büyük ölçüde doğruymuş; belirgin tekil failure sinyali zayıf.')
    return FailureDiagnosis(result_tag, 'MARKET_CORRECT', 'low', extracted, explain)
