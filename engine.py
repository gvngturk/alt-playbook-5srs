from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass
class LiveInput:
    date: str
    match: str
    league: str
    q1_total: float
    q2_total: float
    ht_total: float
    live_line: float
    ht_fta_total: int
    ht_lead_abs: int
    ht_fg_avg_pct: float
    ht_3pt_avg_pct: float
    control_team_expected: bool


@dataclass
class ModuleScore:
    name: str
    score: int
    comment: str
    flags: List[str]


@dataclass
class AnalysisResult:
    total_score: int
    under_probability: int
    over_probability: int
    decision: str
    stake_pct: float
    stake_tl: int
    game_state: str
    modules: List[ModuleScore]
    flags: List[str]
    model_version: str = ''

    def to_dict(self) -> Dict:
        data = asdict(self)
        data['modules'] = [asdict(m) for m in self.modules]
        return data


class RuleEngine:
    def __init__(self, rules: Dict | None = None, model_version: str = '') -> None:
        self.rules = rules or {}
        self.model_version = model_version

    def _game_state(self, lead_abs: int) -> str:
        if lead_abs >= 15:
            return 'Blowout'
        if lead_abs <= 4:
            return 'Close'
        return 'Medium'

    def _tempo_score(self, data: LiveInput) -> ModuleScore:
        gap = data.live_line - data.ht_total
        flags: List[str] = []
        score = 0
        parts: List[str] = []
        tempo_rules = self.rules['tempo']
        if gap >= tempo_rules['strong_gap']:
            score += 8
            parts.append(f'market gap güçlü ({gap:.1f})')
        elif gap >= tempo_rules['lean_gap']:
            score += 5
            parts.append(f'market gap orta ({gap:.1f})')
        elif gap >= tempo_rules['weak_gap']:
            score += 2
            parts.append(f'market gap zayıf-orta ({gap:.1f})')
        else:
            parts.append(f'gap zayıf ({gap:.1f})')
            flags.append('NO_MARKET_EDGE')

        if abs(data.q1_total - data.q2_total) <= 5:
            score += 1
            parts.append('ritim dengeli')
        else:
            score -= 1
            parts.append('çeyrek ritmi dengesiz')

        if data.control_team_expected:
            score += 3
            parts.append('control team etkisi var')

        return ModuleScore('Tempo', score, ', '.join(parts), flags)

    def _fg_score(self, data: LiveInput) -> ModuleScore:
        flags: List[str] = []
        score = 0
        parts: List[str] = []
        fg = data.ht_fg_avg_pct
        threes = data.ht_3pt_avg_pct
        fg_rules = self.rules['fg']
        tp_rules = self.rules['three_pt']

        if fg >= fg_rules['hot']:
            score += 6
            parts.append(f'FG çok sıcak ({fg:.1f}%)')
        elif fg >= fg_rules['warm']:
            score += 3
            parts.append(f'FG ılık-sıcak ({fg:.1f}%)')
        else:
            parts.append(f'FG nötr/soğuk ({fg:.1f}%)')

        if threes >= tp_rules['very_high']:
            score += 2
            parts.append(f'3PT çok yüksek ({threes:.1f}%)')
        elif threes >= tp_rules['high']:
            score += 1
            parts.append(f'3PT yüksek ({threes:.1f}%)')

        if data.live_line >= 180 and fg >= fg_rules['hot'] and data.ht_total >= 90:
            score -= 5
            flags.append('HIGH_PACE_HIGH_EFFICIENCY')
            parts.append('yüksek tempo + yüksek verim tuzağı')

        return ModuleScore('FG', score, ', '.join(parts), flags)

    def _ft_score(self, data: LiveInput) -> ModuleScore:
        flags: List[str] = []
        score = 0
        parts: List[str] = []
        fta = data.ht_fta_total
        state = self._game_state(data.ht_lead_abs)
        ft_rules = self.rules['ft']

        if fta < ft_rules['warning']:
            score += 2
            parts.append(f'FT baskısı düşük ({fta})')
        elif fta < ft_rules['danger']:
            score -= 2
            parts.append(f'FT baskısı orta ({fta})')
        else:
            score -= 6
            parts.append(f'FT baskısı yüksek ({fta})')
            flags.append('FT_PRESSURE')

        if state == 'Close' and fta >= ft_rules['warning']:
            score -= 3
            parts.append('close game + FT cezası')
            flags.append('CLUTCH_FOUL_RISK')

        return ModuleScore('FT', score, ', '.join(parts), flags)

    def _market_score(self, data: LiveInput) -> ModuleScore:
        flags: List[str] = []
        gap = data.live_line - data.ht_total
        score = 0
        parts: List[str] = []
        if gap >= 14:
            score += 5
            parts.append('line hâlâ şişkin')
        elif gap >= 9:
            score += 2
            parts.append('market orta değer bırakmış')
        else:
            score -= 4
            parts.append('market büyük ölçüde adjust etmiş')
            flags.append('NO_MARKET_EDGE')

        if data.ht_total <= 86 and gap < 9:
            score -= 3
            parts.append('fake low score trap riski')
            flags.append('FAKE_LOW_SCORE_TRAP')

        return ModuleScore('Market', score, ', '.join(parts), flags)

    def _state_score(self, data: LiveInput) -> ModuleScore:
        flags: List[str] = []
        score = 0
        parts: List[str] = []
        state = self._game_state(data.ht_lead_abs)
        if state == 'Blowout':
            score += 2
            parts.append('kontrollü fark')
            if data.control_team_expected:
                score += 2
                parts.append('favori tempoyu kesebilir')
        elif state == 'Close':
            score -= 2
            parts.append('yakın maç')
            flags.append('CLOSE_GAME')
        else:
            parts.append('orta fark')

        return ModuleScore('Game State', score, ', '.join(parts), flags)

    def _risk_adjustment(self, data: LiveInput) -> ModuleScore:
        flags: List[str] = []
        score = 0
        parts: List[str] = []
        state = self._game_state(data.ht_lead_abs)
        if state == 'Close':
            score -= 2
            parts.append('OT/clutch taban riski')
        if data.live_line >= 180 and data.ht_total >= 93:
            score -= 2
            parts.append('yüksek line + yüksek HT total')
            flags.append('HIGH_LINE')
        if data.live_line >= 180 and data.ht_fg_avg_pct >= self.rules['fg']['hot'] and data.ht_total >= 90:
            score -= 6
            parts.append('high pace + high FG PAS filtresi')
            flags.append('HIGH_PACE_HIGH_EFFICIENCY')
        return ModuleScore('Risk', score, ', '.join(parts) if parts else 'ek ceza yok', flags)

    def analyze(self, data: LiveInput, bankroll_tl: int = 10000) -> AnalysisResult:
        modules = [
            self._tempo_score(data),
            self._fg_score(data),
            self._ft_score(data),
            self._market_score(data),
            self._state_score(data),
            self._risk_adjustment(data),
        ]
        total_score = sum(m.score for m in modules)
        flags = sorted({flag for m in modules for flag in m.flags})
        strong_th = self.rules['thresholds']['strong_alt']
        lean_th = self.rules['thresholds']['lean_alt']

        if ('HIGH_PACE_HIGH_EFFICIENCY' in flags and data.live_line >= 180) or ('NO_MARKET_EDGE' in flags and total_score < strong_th):
            decision = 'PAS'
        elif total_score >= strong_th:
            decision = 'STRONG ALT'
        elif total_score >= lean_th:
            decision = 'LEAN ALT'
        else:
            decision = 'PAS'

        if total_score >= 20:
            under_probability = 66
        elif total_score >= 18:
            under_probability = 63
        elif total_score >= 15:
            under_probability = 60
        elif total_score >= 12:
            under_probability = 57
        elif total_score >= 9:
            under_probability = 52
        else:
            under_probability = 49
        over_probability = 100 - under_probability

        if decision == 'PAS':
            stake_pct = 0.0
        elif decision == 'STRONG ALT':
            stake_pct = 1.0 if total_score >= 21 else 0.5
        else:
            stake_pct = 0.5 if total_score >= 15 else 0.25

        if data.live_line >= 180 and data.ht_fg_avg_pct >= self.rules['fg']['hot']:
            stake_pct = min(stake_pct, 0.5)
        if data.ht_fta_total >= self.rules['ft']['danger'] or 'CLUTCH_FOUL_RISK' in flags:
            stake_pct = min(stake_pct, 0.25)
        if decision == 'PAS':
            stake_pct = 0.0

        stake_tl = int(round(bankroll_tl * (stake_pct / 100.0), 0))
        return AnalysisResult(
            total_score=total_score,
            under_probability=under_probability,
            over_probability=over_probability,
            decision=decision,
            stake_pct=stake_pct,
            stake_tl=stake_tl,
            game_state=self._game_state(data.ht_lead_abs),
            modules=modules,
            flags=flags,
            model_version=self.model_version,
        )
