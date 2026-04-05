from __future__ import annotations

import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

try:
    import streamlit as st
except Exception:  # pragma: no cover
    st = None

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


def _secret(name: str, default: str = "") -> str:
    if os.getenv(name):
        return os.getenv(name, default)
    try:
        if st is not None and name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


@dataclass
class SimilarMatch:
    analysis_id: int
    match: str
    league: str
    similarity: float
    decision: str
    under_probability: int
    final_total: Optional[float] = None
    result_tag: Optional[str] = None
    failure_reason: Optional[str] = None


@dataclass
class AIBrainOutput:
    mode: str
    model_name: str
    under_probability: int
    over_probability: int
    decision: str
    confidence: str
    reasoning: str
    warnings: List[str]
    similar_matches: List[SimilarMatch]
    learning_summary: Dict[str, Any]


def _row_to_dict(row: Any) -> Dict[str, Any]:
    if isinstance(row, dict):
        return row
    return dict(row)


def _safe_json_loads(text: str) -> Optional[dict]:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            return None
    return None


def _norm_diff(a: Optional[float], b: Optional[float], scale: float) -> float:
    if a is None or b is None:
        return 1.0
    return min(abs(float(a) - float(b)) / scale, 1.0)


def _decision_bonus(a: str, b: str) -> float:
    return 0.05 if (a or "") == (b or "") else 0.0


def _build_postmortem_map(postmortems: Iterable[Any]) -> Dict[int, Dict[str, Any]]:
    mapping: Dict[int, Dict[str, Any]] = {}
    for row in postmortems:
        item = _row_to_dict(row)
        analysis_id = int(item.get("analysis_id") or 0)
        if analysis_id:
            mapping[analysis_id] = item
    return mapping


def find_similar_matches(current_input, analyses: Iterable[Any], postmortems: Iterable[Any], limit: int = 8) -> List[SimilarMatch]:
    pm_map = _build_postmortem_map(postmortems)
    current = current_input.__dict__
    scored: List[SimilarMatch] = []
    for row in analyses:
        item = _row_to_dict(row)
        if item.get("match") == current.get("match") and item.get("date") == current.get("date"):
            continue
        score = 1.0
        score -= _norm_diff(current.get("ht_total"), item.get("ht_total"), 18)
        score -= _norm_diff(current.get("live_line"), item.get("live_line"), 22)
        score -= _norm_diff(current.get("ht_fta_total"), item.get("ht_fta_total"), 14)
        score -= _norm_diff(current.get("ht_fg_avg_pct"), item.get("ht_fg_avg_pct"), 12)
        score -= _norm_diff(current.get("ht_3pt_avg_pct"), item.get("ht_3pt_avg_pct"), 14)
        score -= _norm_diff(current.get("ht_lead_abs"), item.get("ht_lead_abs"), 10)
        if (item.get("league") or "").strip().lower() == (current.get("league") or "").strip().lower():
            score += 0.25
        score += _decision_bonus(item.get("decision"), item.get("decision"))
        similarity = round(max(score / 1.25, 0.0) * 100, 1)
        pm = pm_map.get(int(item.get("id") or 0), {})
        scored.append(
            SimilarMatch(
                analysis_id=int(item.get("id") or 0),
                match=str(item.get("match") or ""),
                league=str(item.get("league") or ""),
                similarity=similarity,
                decision=str(item.get("decision") or ""),
                under_probability=int(item.get("under_probability") or 0),
                final_total=pm.get("final_total"),
                result_tag=pm.get("result_tag"),
                failure_reason=pm.get("failure_reason"),
            )
        )
    scored.sort(key=lambda x: x.similarity, reverse=True)
    return scored[:limit]


def summarize_learning(similar_matches: List[SimilarMatch], postmortems: Iterable[Any]) -> Dict[str, Any]:
    pm_rows = [_row_to_dict(r) for r in postmortems]
    failure_counts = Counter([r.get("failure_reason") for r in pm_rows if r.get("failure_reason")])
    result_counts = Counter([r.get("result_tag") for r in pm_rows if r.get("result_tag")])
    sim_failure_counts = Counter([m.failure_reason for m in similar_matches if m.failure_reason])
    sim_result_counts = Counter([m.result_tag for m in similar_matches if m.result_tag])
    return {
        "total_postmortems": len(pm_rows),
        "global_failure_counts": dict(failure_counts.most_common(6)),
        "global_result_counts": dict(result_counts.most_common(6)),
        "similar_failure_counts": dict(sim_failure_counts.most_common(5)),
        "similar_result_counts": dict(sim_result_counts.most_common(5)),
    }


def _heuristic_confidence(similar_matches: List[SimilarMatch], base_result) -> str:
    if base_result.decision == "STRONG ALT" and len(similar_matches) >= 5:
        return "HIGH"
    if base_result.decision in {"STRONG ALT", "LEAN ALT"} and len(similar_matches) >= 3:
        return "MEDIUM"
    return "LOW"


def _heuristic_reasoning(current_input, base_result, learning_summary: Dict[str, Any]) -> tuple[str, List[str], int, str]:
    warnings: List[str] = []
    under = int(base_result.under_probability)
    decision = base_result.decision
    parts: List[str] = [
        f"Rule engine baz skoru {base_result.total_score} ve ilk karar {base_result.decision}."
    ]

    sim_fail = learning_summary.get("similar_failure_counts", {})
    if sim_fail.get("FT_SPIKE", 0) >= 2 and current_input.ht_fta_total >= 20:
        under -= 3
        warnings.append("SIMILAR_FT_SPIKE_PATTERN")
        parts.append("Benzer maçlarda FT patlaması tekrar ettiği için under bir miktar aşağı çekildi.")
    if sim_fail.get("PACE_WRONG", 0) >= 2 and current_input.live_line - current_input.ht_total < 10:
        under -= 2
        warnings.append("SIMILAR_PACE_MISS_PATTERN")
        parts.append("Benzer maçlarda tempo yanlış okuma tekrarı görüldü.")
    if sim_fail.get("FG_HOT_CONTINUE", 0) >= 2 and current_input.ht_fg_avg_pct >= 52:
        under -= 2
        warnings.append("SIMILAR_HOT_FG_CONTINUED")
        parts.append("Sıcak FG'nin düşmediği benzer örnekler bulundu.")

    sim_results = learning_summary.get("similar_result_counts", {})
    if sim_results.get("correct", 0) + sim_results.get("good_pass", 0) >= 3:
        under += 2
        parts.append("Benzer örneklerde model isabeti destekleyici görünüyor.")

    under = max(45, min(68, under))
    if under >= 62:
        decision = "STRONG ALT"
    elif under >= 56:
        decision = "LEAN ALT"
    else:
        decision = "PAS"

    confidence = _heuristic_confidence([], base_result)
    return " ".join(parts), warnings, under, decision


def _build_prompt(current_input, base_result, similar_matches: List[SimilarMatch], learning_summary: Dict[str, Any], rules: Dict[str, Any]) -> str:
    similar_lines = []
    for m in similar_matches:
        similar_lines.append(
            {
                "analysis_id": m.analysis_id,
                "league": m.league,
                "match": m.match,
                "similarity": m.similarity,
                "decision": m.decision,
                "under_probability": m.under_probability,
                "result_tag": m.result_tag,
                "failure_reason": m.failure_reason,
                "final_total": m.final_total,
            }
        )
    prompt = {
        "task": "Evaluate a live basketball under spot for ALT Playbook 5SRS. Use the rule-engine output as baseline, then adjust based on similar historical matches and post-mortem patterns.",
        "current_live_input": current_input.__dict__,
        "rule_engine_output": {
            "total_score": base_result.total_score,
            "under_probability": base_result.under_probability,
            "over_probability": base_result.over_probability,
            "decision": base_result.decision,
            "flags": base_result.flags,
            "modules": [m.__dict__ for m in base_result.modules],
        },
        "similar_matches": similar_lines,
        "learning_summary": learning_summary,
        "active_rules": rules,
        "required_json": {
            "under_probability": "integer 45-70",
            "over_probability": "integer",
            "decision": "PAS | LEAN ALT | STRONG ALT",
            "confidence": "LOW | MEDIUM | HIGH",
            "warnings": ["array of short uppercase tags"],
            "reasoning": "short paragraph in Turkish focused on tempo, FG, FT, market, and what history suggests"
        }
    }
    return json.dumps(prompt, ensure_ascii=False)


def _call_openai(prompt: str) -> Optional[dict]:
    api_key = _secret("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        return None
    model = _secret("OPENAI_MODEL", "gpt-5.4")
    client = OpenAI(api_key=api_key)
    try:
        response = client.responses.create(
            model=model,
            input=[
                {
                    "role": "developer",
                    "content": [
                        {"type": "input_text", "text": "You are the AI decision brain for ALT Playbook 5SRS. Always return valid JSON only."}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt}
                    ],
                },
            ],
            reasoning={"effort": "medium"},
        )
        text = getattr(response, "output_text", "")
        data = _safe_json_loads(text)
        if data is not None:
            data["_model_name"] = model
        return data
    except Exception:
        return None


def analyze_with_ai_brain(current_input, base_result, analyses: Iterable[Any], postmortems: Iterable[Any], rules: Dict[str, Any]) -> AIBrainOutput:
    similar_matches = find_similar_matches(current_input, analyses, postmortems)
    learning_summary = summarize_learning(similar_matches, postmortems)
    prompt = _build_prompt(current_input, base_result, similar_matches, learning_summary, rules)

    ai_data = _call_openai(prompt)
    if ai_data is not None:
        under = int(ai_data.get("under_probability", base_result.under_probability))
        under = max(45, min(70, under))
        decision = str(ai_data.get("decision", base_result.decision)).strip() or base_result.decision
        confidence = str(ai_data.get("confidence", "MEDIUM")).upper()
        warnings = [str(x) for x in ai_data.get("warnings", [])][:8]
        reasoning = str(ai_data.get("reasoning", "")).strip() or "AI beyin kısa açıklama üretemedi; rule-engine sonucu korundu."
        return AIBrainOutput(
            mode="openai",
            model_name=str(ai_data.get("_model_name", _secret("OPENAI_MODEL", "gpt-5.4"))),
            under_probability=under,
            over_probability=100 - under,
            decision=decision,
            confidence=confidence if confidence in {"LOW", "MEDIUM", "HIGH"} else "MEDIUM",
            reasoning=reasoning,
            warnings=warnings,
            similar_matches=similar_matches,
            learning_summary=learning_summary,
        )

    reasoning, warnings, under, decision = _heuristic_reasoning(current_input, base_result, learning_summary)
    return AIBrainOutput(
        mode="heuristic_fallback",
        model_name="local_learning_fallback",
        under_probability=under,
        over_probability=100 - under,
        decision=decision,
        confidence=_heuristic_confidence(similar_matches, base_result),
        reasoning=reasoning,
        warnings=warnings,
        similar_matches=similar_matches,
        learning_summary=learning_summary,
    )


def build_learning_cards(analyses: Iterable[Any], postmortems: Iterable[Any]) -> Dict[str, Any]:
    analysis_rows = [_row_to_dict(r) for r in analyses]
    post_rows = [_row_to_dict(r) for r in postmortems]
    decision_counts = Counter([r.get("decision") for r in analysis_rows if r.get("decision")])
    result_counts = Counter([r.get("result_tag") for r in post_rows if r.get("result_tag")])
    failure_counts = Counter([r.get("failure_reason") for r in post_rows if r.get("failure_reason")])

    hit_base = sum(result_counts.get(x, 0) for x in ["correct", "good_pass"])
    total_pm = len(post_rows)
    hit_rate = round((hit_base / total_pm) * 100, 1) if total_pm else 0.0

    return {
        "analysis_count": len(analysis_rows),
        "postmortem_count": total_pm,
        "hit_rate": hit_rate,
        "decision_counts": dict(decision_counts),
        "result_counts": dict(result_counts),
        "failure_counts": dict(failure_counts.most_common(8)),
    }


def generate_learning_update(analysis_row: Dict[str, Any], postmortem_row: Dict[str, Any], historical_postmortems: Iterable[Any]) -> str:
    failure_counts = Counter([
        _row_to_dict(r).get("failure_reason") for r in historical_postmortems if _row_to_dict(r).get("failure_reason")
    ])
    reason = postmortem_row.get("failure_reason") or "NONE"
    reason_count = failure_counts.get(reason, 0)
    if postmortem_row.get("result_tag") in {"correct", "good_pass"}:
        return f"Bu maç öğrenme havuzuna olumlu örnek olarak eklendi. Sonuç etiketi: {postmortem_row.get('result_tag')}."
    if reason != "NONE":
        return f"Bu maç öğrenme havuzuna '{reason}' örneği olarak eklendi. Bu hata tipi toplam {reason_count} kez görülmüş durumda."
    return "Bu maç öğrenme havuzuna nötr örnek olarak eklendi."
