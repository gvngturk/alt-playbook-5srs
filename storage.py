from __future__ import annotations

import json
import os
import sqlite3
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

try:
    import streamlit as st
except Exception:  # pragma: no cover
    st = None

try:
    from supabase import Client, create_client
except Exception:  # pragma: no cover
    Client = None
    create_client = None

DB_PATH = Path(__file__).resolve().parent / 'alt_playbook.db'

DEFAULT_RULES: Dict[str, Any] = {
    'tempo': {'strong_gap': 14, 'lean_gap': 9, 'weak_gap': 5},
    'fg': {'hot': 52.0, 'warm': 48.0, 'neutral_floor': 47.0},
    'three_pt': {'high': 40.0, 'very_high': 45.0},
    'ft': {'low': 19, 'warning': 20, 'danger': 26},
    'stake': {'pass': 0.00, 'lean_low': 0.25, 'lean_high': 0.50, 'strong_low': 0.50, 'strong_high': 1.00},
    'thresholds': {'strong_alt': 18, 'lean_alt': 12},
}


def _secret(name: str, default: str = '') -> str:
    if os.getenv(name):
        return os.getenv(name, default)
    try:
        if st is not None and name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


def _row_get(row: Any, key: str):
    if isinstance(row, dict):
        return row.get(key)
    return row[key]


class SQLiteBackend:
    def __init__(self, path: Path):
        self.path = path

    def get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self.get_conn() as conn:
            conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    date TEXT,
                    match TEXT,
                    league TEXT,
                    q1_total REAL,
                    q2_total REAL,
                    ht_total REAL,
                    live_line REAL,
                    ht_fta_total INTEGER,
                    ht_lead_abs INTEGER,
                    ht_fg_avg_pct REAL,
                    ht_3pt_avg_pct REAL,
                    control_team_expected INTEGER,
                    total_score INTEGER,
                    under_probability INTEGER,
                    over_probability INTEGER,
                    decision TEXT,
                    stake_pct REAL,
                    stake_tl INTEGER,
                    game_state TEXT,
                    model_version TEXT,
                    flags_json TEXT,
                    modules_json TEXT
                )
                '''
            )
            conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS postmortems (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id INTEGER,
                    final_total REAL,
                    final_home_score REAL,
                    final_away_score REAL,
                    result_tag TEXT,
                    failure_reason TEXT,
                    notes TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                '''
            )
            conn.execute(
                '''
                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_name TEXT UNIQUE,
                    rules_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    notes TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                '''
            )
            conn.commit()
        self._seed_default_version()

    def _seed_default_version(self) -> None:
        with self.get_conn() as conn:
            existing = conn.execute('SELECT COUNT(*) AS c FROM model_versions').fetchone()['c']
            if existing == 0:
                conn.execute(
                    'INSERT INTO model_versions (version_name, rules_json, status, notes) VALUES (?, ?, ?, ?)',
                    ('v2.7 LOCKED', json.dumps(DEFAULT_RULES, ensure_ascii=False), 'active_locked', 'Initial seeded locked version'),
                )
                conn.commit()

    def save_analysis(self, payload: Dict[str, Any]) -> int:
        with self.get_conn() as conn:
            cur = conn.execute(
                '''
                INSERT INTO analyses (
                    date, match, league, q1_total, q2_total, ht_total, live_line,
                    ht_fta_total, ht_lead_abs, ht_fg_avg_pct, ht_3pt_avg_pct,
                    control_team_expected, total_score, under_probability,
                    over_probability, decision, stake_pct, stake_tl, game_state,
                    model_version, flags_json, modules_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''',
                (
                    payload['date'], payload['match'], payload['league'], payload['q1_total'], payload['q2_total'],
                    payload['ht_total'], payload['live_line'], payload['ht_fta_total'], payload['ht_lead_abs'],
                    payload['ht_fg_avg_pct'], payload['ht_3pt_avg_pct'], int(payload['control_team_expected']),
                    payload['total_score'], payload['under_probability'], payload['over_probability'], payload['decision'],
                    payload['stake_pct'], payload['stake_tl'], payload['game_state'], payload.get('model_version', ''),
                    json.dumps(payload['flags'], ensure_ascii=False), json.dumps(payload['modules'], ensure_ascii=False),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def load_analyses(self, limit: int = 200):
        with self.get_conn() as conn:
            return conn.execute('SELECT * FROM analyses ORDER BY id DESC LIMIT ?', (limit,)).fetchall()

    def save_postmortem(self, analysis_id: int, final_total: float, final_home_score: float, final_away_score: float, result_tag: str, failure_reason: str, notes: str) -> None:
        with self.get_conn() as conn:
            conn.execute(
                'INSERT INTO postmortems (analysis_id, final_total, final_home_score, final_away_score, result_tag, failure_reason, notes) VALUES (?, ?, ?, ?, ?, ?, ?)',
                (analysis_id, final_total, final_home_score, final_away_score, result_tag, failure_reason, notes),
            )
            conn.commit()

    def load_postmortems(self, limit: int = 200):
        with self.get_conn() as conn:
            return conn.execute('SELECT * FROM postmortems ORDER BY id DESC LIMIT ?', (limit,)).fetchall()

    def load_versions(self):
        with self.get_conn() as conn:
            return conn.execute('SELECT * FROM model_versions ORDER BY id DESC').fetchall()

    def get_version(self, version_name: str):
        with self.get_conn() as conn:
            return conn.execute('SELECT * FROM model_versions WHERE version_name = ?', (version_name,)).fetchone()

    def get_active_version(self):
        with self.get_conn() as conn:
            row = conn.execute("SELECT * FROM model_versions WHERE status IN ('active_locked','active_test') ORDER BY id DESC LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError('No active version found.')
            return row

    def create_version(self, version_name: str, rules: Dict[str, Any], status: str, notes: str = '') -> None:
        with self.get_conn() as conn:
            conn.execute('INSERT INTO model_versions (version_name, rules_json, status, notes) VALUES (?, ?, ?, ?)', (version_name, json.dumps(rules, ensure_ascii=False), status, notes))
            conn.commit()

    def update_version_rules(self, version_name: str, rules: Dict[str, Any], notes: str = '') -> None:
        row = self.get_version(version_name)
        if row is None:
            raise ValueError('Version not found.')
        if row['status'] == 'active_locked':
            raise ValueError('Locked version cannot be edited. Clone it first.')
        with self.get_conn() as conn:
            conn.execute('UPDATE model_versions SET rules_json = ?, notes = ?, updated_at = CURRENT_TIMESTAMP WHERE version_name = ?', (json.dumps(rules, ensure_ascii=False), notes, version_name))
            conn.commit()

    def set_active_version(self, version_name: str) -> None:
        row = self.get_version(version_name)
        if row is None:
            raise ValueError('Version not found.')
        with self.get_conn() as conn:
            conn.execute("UPDATE model_versions SET status = CASE WHEN status='active_locked' THEN 'archived_locked' WHEN status='active_test' THEN 'archived_test' ELSE status END")
            new_status = 'active_locked' if 'LOCKED' in version_name.upper() else 'active_test'
            conn.execute('UPDATE model_versions SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE version_name = ?', (new_status, version_name))
            conn.commit()

    def export_bundle(self):
        with self.get_conn() as conn:
            analyses = [dict(r) for r in conn.execute('SELECT * FROM analyses ORDER BY id DESC').fetchall()]
            postmortems = [dict(r) for r in conn.execute('SELECT * FROM postmortems ORDER BY id DESC').fetchall()]
            versions = [dict(r) for r in conn.execute('SELECT * FROM model_versions ORDER BY id DESC').fetchall()]
        return {'analyses': analyses, 'postmortems': postmortems, 'model_versions': versions}


class SupabaseBackend:
    def __init__(self, url: str, key: str):
        if create_client is None:
            raise RuntimeError('supabase package is not installed.')
        self.client: Client = create_client(url, key)

    def init_db(self) -> None:
        existing = self.client.table('model_versions').select('id', count='exact').limit(1).execute()
        if (getattr(existing, 'count', 0) or 0) == 0:
            self.client.table('model_versions').insert({
                'version_name': 'v2.7 LOCKED',
                'rules_json': json.dumps(DEFAULT_RULES, ensure_ascii=False),
                'status': 'active_locked',
                'notes': 'Initial seeded locked version',
            }).execute()

    def save_analysis(self, payload: Dict[str, Any]) -> int:
        data = payload.copy()
        data['control_team_expected'] = bool(data['control_team_expected'])
        data['flags_json'] = json.dumps(data.pop('flags', []), ensure_ascii=False)
        data['modules_json'] = json.dumps(data.pop('modules', []), ensure_ascii=False)
        resp = self.client.table('analyses').insert(data).execute()
        return int(resp.data[0]['id'])

    def load_analyses(self, limit: int = 200):
        return self.client.table('analyses').select('*').order('id', desc=True).limit(limit).execute().data or []

    def save_postmortem(self, analysis_id: int, final_total: float, final_home_score: float, final_away_score: float, result_tag: str, failure_reason: str, notes: str) -> None:
        self.client.table('postmortems').insert({
            'analysis_id': analysis_id,
            'final_total': final_total,
            'final_home_score': final_home_score,
            'final_away_score': final_away_score,
            'result_tag': result_tag,
            'failure_reason': failure_reason,
            'notes': notes,
        }).execute()

    def load_postmortems(self, limit: int = 200):
        return self.client.table('postmortems').select('*').order('id', desc=True).limit(limit).execute().data or []

    def load_versions(self):
        return self.client.table('model_versions').select('*').order('id', desc=True).execute().data or []

    def get_version(self, version_name: str):
        data = self.client.table('model_versions').select('*').eq('version_name', version_name).limit(1).execute().data
        return data[0] if data else None

    def get_active_version(self):
        data = self.client.table('model_versions').select('*').in_('status', ['active_locked', 'active_test']).order('id', desc=True).limit(1).execute().data
        if not data:
            raise RuntimeError('No active version found.')
        return data[0]

    def create_version(self, version_name: str, rules: Dict[str, Any], status: str, notes: str = '') -> None:
        self.client.table('model_versions').insert({'version_name': version_name, 'rules_json': json.dumps(rules, ensure_ascii=False), 'status': status, 'notes': notes}).execute()

    def update_version_rules(self, version_name: str, rules: Dict[str, Any], notes: str = '') -> None:
        row = self.get_version(version_name)
        if row is None:
            raise ValueError('Version not found.')
        if row['status'] == 'active_locked':
            raise ValueError('Locked version cannot be edited. Clone it first.')
        self.client.table('model_versions').update({'rules_json': json.dumps(rules, ensure_ascii=False), 'notes': notes}).eq('version_name', version_name).execute()

    def set_active_version(self, version_name: str) -> None:
        row = self.get_version(version_name)
        if row is None:
            raise ValueError('Version not found.')
        versions = self.load_versions()
        for v in versions:
            if v['status'] == 'active_locked':
                self.client.table('model_versions').update({'status': 'archived_locked'}).eq('id', v['id']).execute()
            elif v['status'] == 'active_test':
                self.client.table('model_versions').update({'status': 'archived_test'}).eq('id', v['id']).execute()
        new_status = 'active_locked' if 'LOCKED' in version_name.upper() else 'active_test'
        self.client.table('model_versions').update({'status': new_status}).eq('version_name', version_name).execute()

    def export_bundle(self):
        return {'analyses': self.load_analyses(5000), 'postmortems': self.load_postmortems(5000), 'model_versions': self.load_versions()}


_BACKEND = None


def _backend():
    global _BACKEND
    if _BACKEND is None:
        url = _secret('SUPABASE_URL')
        key = _secret('SUPABASE_KEY')
        if url and key and create_client is not None:
            _BACKEND = SupabaseBackend(url, key)
        else:
            _BACKEND = SQLiteBackend(DB_PATH)
    return _BACKEND


def init_db() -> None:
    _backend().init_db()


def save_analysis(payload: Dict[str, Any]) -> int:
    return _backend().save_analysis(payload)


def load_analyses(limit: int = 200):
    return _backend().load_analyses(limit)


def save_postmortem(analysis_id: int, final_total: float, final_home_score: float, final_away_score: float, result_tag: str, failure_reason: str, notes: str) -> None:
    _backend().save_postmortem(analysis_id, final_total, final_home_score, final_away_score, result_tag, failure_reason, notes)


def load_postmortems(limit: int = 200):
    return _backend().load_postmortems(limit)


def load_versions():
    return _backend().load_versions()


def get_version(version_name: str):
    return _backend().get_version(version_name)


def get_active_version():
    return _backend().get_active_version()


def create_version(version_name: str, rules: Dict[str, Any], status: str, notes: str = '') -> None:
    _backend().create_version(version_name, rules, status, notes)


def update_version_rules(version_name: str, rules: Dict[str, Any], notes: str = '') -> None:
    _backend().update_version_rules(version_name, rules, notes)


def set_active_version(version_name: str) -> None:
    _backend().set_active_version(version_name)


def clone_version(source_version: str, new_version_name: str, status: str = 'testing', notes: str = '') -> None:
    row = get_version(source_version)
    if row is None:
        raise ValueError('Source version not found.')
    create_version(new_version_name, json.loads(_row_get(row, 'rules_json')), status, notes)


def get_rules_for_version(version_name: str) -> Dict[str, Any]:
    row = get_version(version_name)
    if row is None:
        raise ValueError('Version not found.')
    return json.loads(_row_get(row, 'rules_json'))


def get_active_rules() -> Dict[str, Any]:
    return json.loads(_row_get(get_active_version(), 'rules_json'))


def export_bundle() -> Dict[str, List[Dict[str, Any]]]:
    return _backend().export_bundle()


def deep_copy_default_rules() -> Dict[str, Any]:
    return deepcopy(DEFAULT_RULES)
