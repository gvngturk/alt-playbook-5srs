from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import streamlit as st

from engine import LiveInput, RuleEngine
from screen_assist import AutoPackResult, auto_extract_pack, build_candidate_pool, parse_with_preset, run_ocr
from exporter import export_bundle_to_excel
from importer import WorkbookImporter, WORKBOOK_NAME
from postmortem_auto import auto_extract_postmortem_pack
from failure_diagnosis import diagnose_failure
from ai_vision import extract_with_ai_if_available
from ai_brain import analyze_with_ai_brain, build_learning_cards, generate_learning_update
from storage import (
    DEFAULT_RULES,
    clone_version,
    create_version,
    export_bundle,
    get_active_rules,
    get_active_version,
    get_rules_for_version,
    get_version,
    init_db,
    load_analyses,
    load_postmortems,
    load_versions,
    save_analysis,
    save_postmortem,
    set_active_version,
    update_version_rules,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WORKBOOK = BASE_DIR / WORKBOOK_NAME
EXPORT_DIR = BASE_DIR / 'exports'

st.set_page_config(page_title='ALT Playbook 5SRS Mobile Web', page_icon='🏀', layout='wide', initial_sidebar_state='collapsed')
init_db()


@st.cache_data
def load_workbook_data(path_str: str):
    importer = WorkbookImporter(path_str)
    sheets = importer.load_sheets()
    metrics = importer.dashboard_metrics()
    return sheets, metrics


def _row_to_dict(row):
    if isinstance(row, dict):
        return row
    return dict(row)


def build_live_input() -> LiveInput:
    defaults = st.session_state.get('live_defaults', {})
    today_default = pd.to_datetime(defaults.get('date')).date() if defaults.get('date') else None
    today = st.date_input('Date', value=today_default) if today_default else st.date_input('Date')
    col1, col2, col3 = st.columns(3)
    with col1:
        match = st.text_input('Match', value=defaults.get('match', ''), placeholder='Virtus vs Valencia')
        league = st.text_input('League', value=defaults.get('league', ''), placeholder='EuroLeague')
        q1_total = st.number_input('Q1 Total', min_value=0.0, max_value=80.0, value=float(defaults.get('q1_total', 43.0)), step=1.0)
        q2_total = st.number_input('Q2 Total', min_value=0.0, max_value=80.0, value=float(defaults.get('q2_total', 44.0)), step=1.0)
    with col2:
        ht_total = st.number_input('HT Total', min_value=0.0, max_value=140.0, value=float(defaults.get('ht_total', 87.0)), step=0.5)
        live_line = st.number_input('Live Line', min_value=100.0, max_value=260.0, value=float(defaults.get('live_line', 180.5)), step=0.5)
        ht_fta_total = st.number_input('HT FTA Total', min_value=0, max_value=60, value=int(defaults.get('ht_fta_total', 18)), step=1)
        ht_lead_abs = st.number_input('HT Lead (abs)', min_value=0, max_value=50, value=int(defaults.get('ht_lead_abs', 1)), step=1)
    with col3:
        ht_fg_avg_pct = st.number_input('HT FG% Avg', min_value=0.0, max_value=100.0, value=float(defaults.get('ht_fg_avg_pct', 49.0)), step=0.1)
        ht_3pt_avg_pct = st.number_input('HT 3PT% Avg', min_value=0.0, max_value=100.0, value=float(defaults.get('ht_3pt_avg_pct', 36.0)), step=0.1)
        control_team_expected = st.checkbox('Control Team Expected?', value=bool(defaults.get('control_team_expected', False)))
    return LiveInput(
        date=str(today),
        match=match,
        league=league,
        q1_total=q1_total,
        q2_total=q2_total,
        ht_total=ht_total,
        live_line=live_line,
        ht_fta_total=int(ht_fta_total),
        ht_lead_abs=int(ht_lead_abs),
        ht_fg_avg_pct=ht_fg_avg_pct,
        ht_3pt_avg_pct=ht_3pt_avg_pct,
        control_team_expected=control_team_expected,
    )


def show_analysis(result):
    a, b, c, d = st.columns(4)
    a.metric('Under %', result.under_probability)
    b.metric('Over %', result.over_probability)
    c.metric('Decision', result.decision)
    d.metric('Score', result.total_score)

    e, f, g, h = st.columns(4)
    e.metric('Stake %', result.stake_pct)
    f.metric('Stake TL', result.stake_tl)
    g.metric('Game State', result.game_state)
    h.metric('Model Version', result.model_version)

    module_df = pd.DataFrame([
        {'Module': m.name, 'Score': m.score, 'Comment': m.comment, 'Flags': ', '.join(m.flags)}
        for m in result.modules
    ])
    st.subheader('Module breakdown')
    st.dataframe(module_df, use_container_width=True, hide_index=True)
    st.subheader('Flags')
    st.write(', '.join(result.flags) if result.flags else 'No major red flags.')


def _autofill_to_live_defaults(auto_result: AutoPackResult, match: str, league: str):
    live_defaults = {k: v for k, v in auto_result.suggestions.items() if v is not None and k != 'control_team_expected'}
    live_defaults['control_team_expected'] = bool(auto_result.suggestions.get('control_team_expected', False))
    if match:
        live_defaults['match'] = match
    if league:
        live_defaults['league'] = league
    st.session_state['live_defaults'] = live_defaults


def _build_live_input_from_auto(match: str, league: str, suggestions: dict) -> LiveInput:
    return LiveInput(
        date=str(pd.Timestamp.today().date()),
        match=match,
        league=league,
        q1_total=float(suggestions.get('q1_total') or 0),
        q2_total=float(suggestions.get('q2_total') or 0),
        ht_total=float(suggestions.get('ht_total') or 0),
        live_line=float(suggestions.get('live_line') or 0),
        ht_fta_total=int(suggestions.get('ht_fta_total') or 0),
        ht_lead_abs=int(suggestions.get('ht_lead_abs') or 0),
        ht_fg_avg_pct=float(suggestions.get('ht_fg_avg_pct') or 0),
        ht_3pt_avg_pct=float(suggestions.get('ht_3pt_avg_pct') or 0),
        control_team_expected=bool(suggestions.get('control_team_expected', False)),
    )


def _show_ai_brain(ai_output):
    st.subheader('AI Brain')
    a1, a2, a3, a4 = st.columns(4)
    a1.metric('AI Under %', ai_output.under_probability)
    a2.metric('AI Over %', ai_output.over_probability)
    a3.metric('AI Decision', ai_output.decision)
    a4.metric('AI Confidence', ai_output.confidence)
    st.caption(f"Mode: {ai_output.mode} | Model: {ai_output.model_name}")
    st.write(ai_output.reasoning)
    if ai_output.warnings:
        st.write('Warnings: ' + ', '.join(ai_output.warnings))
    if ai_output.similar_matches:
        st.write('Most similar historical matches')
        st.dataframe(pd.DataFrame([m.__dict__ for m in ai_output.similar_matches]), use_container_width=True, hide_index=True)
    with st.expander('Learning summary'):
        st.json(ai_output.learning_summary)


def page_live_analysis():
    st.header('Live Analysis')
    active_version = get_active_version()
    st.info(f"Aktif model: {active_version['version_name']} ({active_version['status']})")
    bankroll = st.number_input('Bankroll TL', min_value=1000, max_value=1000000, value=10000, step=500)
    ai_enabled = st.toggle('Use AI Brain on top of rule engine', value=True)
    live_input = build_live_input()
    analyze = st.button('Analyze', type='primary')
    if analyze:
        if not live_input.match.strip() or not live_input.league.strip():
            st.error('Match ve League alanlarını doldurun.')
            return
        engine = RuleEngine(get_active_rules(), model_version=active_version['version_name'])
        result = engine.analyze(live_input, bankroll_tl=int(bankroll))
        show_analysis(result)

        ai_output = None
        if ai_enabled:
            ai_output = analyze_with_ai_brain(
                live_input,
                result,
                load_analyses(800),
                load_postmortems(800),
                get_active_rules(),
            )
            _show_ai_brain(ai_output)

        payload = {**live_input.__dict__, **result.to_dict()}
        if ai_output is not None:
            payload['flags'] = list(dict.fromkeys((payload.get('flags') or []) + [f"AI_MODE:{ai_output.mode}"] + ai_output.warnings))
            payload['modules'] = list(payload.get('modules') or []) + [{
                'name': 'AI Brain',
                'score': 0,
                'comment': ai_output.reasoning,
                'flags': ai_output.warnings,
            }]
        analysis_id = save_analysis(payload)
        st.success(f'Analysis auto-saved. ID: {analysis_id}')
        st.session_state['last_analysis_id'] = analysis_id


def page_database():
    st.header('Saved Analyses')
    analyses = load_analyses(500)
    if analyses:
        df = pd.DataFrame([_row_to_dict(r) for r in analyses])
        st.dataframe(df, use_container_width=True)
    else:
        st.write('Henüz kayıt yok.')


def page_postmortem():
    st.header('Post-Mortem + Automatic Failure Diagnosis')
    analyses = load_analyses(500)
    if not analyses:
        st.write('Önce analiz kaydı oluşturun.')
        return

    analysis_rows = [_row_to_dict(r) for r in analyses]
    analysis_options = {f"#{r['id']} | {r['match']} | {r['decision']} | {r['created_at']}": r['id'] for r in analysis_rows}
    selected_label = st.selectbox('Select analysis', list(analysis_options.keys()))
    analysis_id = analysis_options[selected_label]
    selected_analysis = next(r for r in analysis_rows if r['id'] == analysis_id)

    st.caption(f"Grading reference line: {selected_analysis.get('live_line')} | Decision: {selected_analysis.get('decision')}")

    st.subheader('Automatic post-mortem intake')
    uploads = st.file_uploader(
        'Final scoreboard / final stats / OddsPortal closing screenshots',
        type=['png', 'jpg', 'jpeg', 'webp'],
        accept_multiple_files=True,
        key='pm_uploads',
    )
    auto_pm = None
    if uploads and st.button('Run automatic post-mortem extraction'):
        named_uploads = [(u.name, u.getvalue()) for u in uploads]
        auto_pm = auto_extract_postmortem_pack(named_uploads, selected_analysis)
        st.session_state['auto_postmortem'] = auto_pm
    elif 'auto_postmortem' in st.session_state:
        auto_pm = st.session_state['auto_postmortem']

    defaults = {
        'final_home_score': 80.0,
        'final_away_score': 75.0,
        'final_total': 155.0,
        'result_tag': 'correct',
        'failure_reason': '',
        'notes': '',
    }
    if auto_pm:
        st.success('Automatic extraction completed.')
        st.json(auto_pm.suggestions)
        st.json(auto_pm.confidence)
        for note in auto_pm.notes:
            st.write(f'- {note}')
        with st.expander('Raw OCR text'):
            for name, txt in auto_pm.raw_texts.items():
                st.markdown(f'**{name}**')
                st.text(txt[:4000])

        diagnosis = diagnose_failure(selected_analysis, auto_pm.suggestions, auto_pm.raw_texts)
        st.subheader('Automatic failure diagnosis')
        d1, d2, d3 = st.columns(3)
        d1.metric('Suggested result tag', diagnosis.result_tag or '-')
        d2.metric('Suggested failure reason', diagnosis.failure_reason or '-')
        d3.metric('Diagnosis confidence', diagnosis.confidence)
        st.write('Extracted final stats')
        st.json(diagnosis.extracted_final_stats)
        st.write('Diagnosis notes')
        for line in diagnosis.explanation_lines:
            st.write(f'- {line}')

        defaults.update({k: v for k, v in auto_pm.suggestions.items() if v not in (None, '')})
        if diagnosis.result_tag:
            defaults['result_tag'] = diagnosis.result_tag
        if diagnosis.failure_reason:
            defaults['failure_reason'] = diagnosis.failure_reason
        note_chunks = list(auto_pm.notes) + ['[Auto Diagnosis]'] + diagnosis.explanation_lines
        defaults['notes'] = '\n'.join(note_chunks)

    c1, c2, c3 = st.columns(3)
    with c1:
        final_home = st.number_input('Final Home Score', min_value=0.0, max_value=200.0, value=float(defaults.get('final_home_score', 80.0)), step=1.0)
    with c2:
        final_away = st.number_input('Final Away Score', min_value=0.0, max_value=200.0, value=float(defaults.get('final_away_score', 75.0)), step=1.0)
    with c3:
        final_total = st.number_input('Final Total', min_value=0.0, max_value=300.0, value=float(defaults.get('final_total', 155.0)), step=1.0)

    result_options = ['correct', 'wrong', 'bad_pass', 'good_pass']
    reason_options = ['', 'FG_HOT_CONTINUE', 'FT_SPIKE', 'CLUTCH_FAIL', 'OT_LOSS', 'PACE_WRONG', 'MARKET_CORRECT', 'GARBAGE_TIME']
    result_default = defaults.get('result_tag', 'correct')
    reason_default = defaults.get('failure_reason', '')

    result_tag = st.selectbox('Result Tag', result_options, index=result_options.index(result_default) if result_default in result_options else 0)
    failure_reason = st.selectbox(
        'Failure Reason',
        reason_options,
        index=reason_options.index(reason_default) if reason_default in reason_options else 0,
    )
    notes = st.text_area('Notes', value=str(defaults.get('notes', '')))
    if st.button('Save post-mortem'):
        save_postmortem(analysis_id, final_total, final_home, final_away, result_tag, failure_reason, notes)
        learning_note = generate_learning_update(selected_analysis, {
            'analysis_id': analysis_id,
            'final_total': final_total,
            'final_home_score': final_home,
            'final_away_score': final_away,
            'result_tag': result_tag,
            'failure_reason': failure_reason,
            'notes': notes,
        }, load_postmortems(800))
        st.success('Post-mortem saved.')
        st.info(learning_note)

    st.subheader('Saved post-mortems')
    pm = load_postmortems(200)
    if pm:
        st.dataframe(pd.DataFrame([_row_to_dict(r) for r in pm]), use_container_width=True)


def page_learning_center():
    st.header('Learning Center')
    analyses = load_analyses(1000)
    postmortems = load_postmortems(1000)
    cards = build_learning_cards(analyses, postmortems)
    c1, c2, c3 = st.columns(3)
    c1.metric('Analyses', cards['analysis_count'])
    c2.metric('Post-mortems', cards['postmortem_count'])
    c3.metric('Hit Rate %', cards['hit_rate'])
    st.subheader('Decision distribution')
    st.json(cards['decision_counts'])
    st.subheader('Result distribution')
    st.json(cards['result_counts'])
    st.subheader('Top failure reasons')
    st.json(cards['failure_counts'])



def page_workbook():
    st.header('Workbook Preview')
    workbook_path = st.text_input('Workbook path', value=str(DEFAULT_WORKBOOK))
    if st.button('Load workbook'):
        try:
            sheets, metrics = load_workbook_data(workbook_path)
            st.subheader('Dashboard metrics')
            st.json(metrics)
            for sheet_name, df in sheets.items():
                st.subheader(sheet_name)
                st.dataframe(df.head(30), use_container_width=True)
        except Exception as exc:
            st.error(str(exc))


def page_versions_and_rules():
    st.header('Rule Editor + Version Manager')
    versions = load_versions()
    vdf = pd.DataFrame([_row_to_dict(r) for r in versions])
    st.subheader('All versions')
    st.dataframe(vdf, use_container_width=True, hide_index=True)

    active = get_active_version()
    st.success(f"Active version: {active['version_name']} ({active['status']})")

    st.subheader('Create new version')
    col1, col2 = st.columns(2)
    with col1:
        source_version = st.selectbox('Clone from', [r['version_name'] for r in versions], key='clone_source')
        new_version_name = st.text_input('New version name', placeholder='v2.8 TEST')
    with col2:
        new_status = st.selectbox('New version status', ['testing', 'archived_test'])
        clone_notes = st.text_input('Clone notes')
    if st.button('Clone version'):
        try:
            clone_version(source_version, new_version_name, new_status, clone_notes)
            st.success('Version cloned.')
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    st.subheader('Edit rules')
    editable_versions = [r['version_name'] for r in versions if r['status'] != 'active_locked']
    if not editable_versions:
        st.info('Editable version yok. Locked sürümü clone edin.')
        return

    selected_version = st.selectbox('Select editable version', editable_versions)
    selected_row = get_version(selected_version)
    rules = json.loads(selected_row['rules_json'])
    st.caption(f"Status: {selected_row['status']}")

    rules = deepcopy(rules)
    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        rules['tempo']['strong_gap'] = st.number_input('tempo.strong_gap', value=float(rules['tempo']['strong_gap']), step=1.0)
        rules['tempo']['lean_gap'] = st.number_input('tempo.lean_gap', value=float(rules['tempo']['lean_gap']), step=1.0)
        rules['tempo']['weak_gap'] = st.number_input('tempo.weak_gap', value=float(rules['tempo']['weak_gap']), step=1.0)
        rules['fg']['hot'] = st.number_input('fg.hot', value=float(rules['fg']['hot']), step=0.5)
        rules['fg']['warm'] = st.number_input('fg.warm', value=float(rules['fg']['warm']), step=0.5)
    with rc2:
        rules['three_pt']['high'] = st.number_input('three_pt.high', value=float(rules['three_pt']['high']), step=0.5)
        rules['three_pt']['very_high'] = st.number_input('three_pt.very_high', value=float(rules['three_pt']['very_high']), step=0.5)
        rules['ft']['warning'] = st.number_input('ft.warning', value=int(rules['ft']['warning']), step=1)
        rules['ft']['danger'] = st.number_input('ft.danger', value=int(rules['ft']['danger']), step=1)
        rules['thresholds']['lean_alt'] = st.number_input('thresholds.lean_alt', value=int(rules['thresholds']['lean_alt']), step=1)
    with rc3:
        rules['thresholds']['strong_alt'] = st.number_input('thresholds.strong_alt', value=int(rules['thresholds']['strong_alt']), step=1)
        rules['stake']['lean_low'] = st.number_input('stake.lean_low', value=float(rules['stake']['lean_low']), step=0.05)
        rules['stake']['lean_high'] = st.number_input('stake.lean_high', value=float(rules['stake']['lean_high']), step=0.05)
        rules['stake']['strong_low'] = st.number_input('stake.strong_low', value=float(rules['stake']['strong_low']), step=0.05)
        rules['stake']['strong_high'] = st.number_input('stake.strong_high', value=float(rules['stake']['strong_high']), step=0.05)

    notes = st.text_area('Version notes', value=selected_row['notes'] or '')
    st.code(json.dumps(rules, ensure_ascii=False, indent=2), language='json')

    csave, cactive = st.columns(2)
    with csave:
        if st.button('Save rule changes'):
            try:
                update_version_rules(selected_version, rules, notes)
                st.success('Rules updated.')
            except Exception as exc:
                st.error(str(exc))
    with cactive:
        if st.button('Set as active version'):
            try:
                set_active_version(selected_version)
                st.success('Active version changed.')
                st.rerun()
            except Exception as exc:
                st.error(str(exc))




def _select_candidate(label, options, key, allow_manual=True, default_index=0):
    labels = ['Manual / none'] + [str(x) for x in options]
    selected = st.selectbox(label, labels, index=min(default_index, len(labels)-1), key=key)
    if selected == 'Manual / none':
        return None
    try:
        return float(selected)
    except ValueError:
        return None


def page_screenshot_assist():
    st.header('Screenshot Assist (controlled)')
    st.caption('Bu modül OCR ile sadece aday değerler çıkarır. Kör auto-fill yoktur. Guven Custom presetleri, sizin sık attığınız scoreboard + stats + odds ekran akışına göre ağırlıklandırılmış yardımcı parserlardır.')
    uploads = st.file_uploader('Upload one or more screenshots', type=['png', 'jpg', 'jpeg', 'webp'], accept_multiple_files=True)
    cpa, cpb, cpc = st.columns(3)
    with cpa:
        preprocess_mode = st.selectbox('OCR preprocess', ['threshold', 'sharpen', 'grayscale', 'invert_threshold'])
    with cpb:
        crop_mode = st.selectbox('Crop preset', ['full', 'top_half', 'bottom_half', 'middle_band', 'top_third', 'bottom_third'])
    with cpc:
        parser_preset = st.selectbox('Preset parser', ['Auto detect', 'Guven Custom Mixed Pack', 'Guven Scoreboard', 'Guven Stats Table', 'Flashscore-like', 'OddsPortal-like', 'Generic'])

    if not uploads:
        st.info('Ekran görüntülerini yükleyin. Ardından OCR adaylarını kontrol edip Live Analysis formuna aktarın.')
        return

    results = []
    with st.spinner('OCR running...'):
        for up in uploads:
            raw = up.read()
            results.append((up.name, raw, run_ocr(raw, preprocess_mode=preprocess_mode, crop_mode=crop_mode)))

    for name, raw, res in results:
        st.subheader(name)
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.image(raw, use_container_width=True)
        with c2:
            st.text_area(f'Raw OCR text — {name}', value=res.text, height=220, key=f'ocr_{name}')
            st.write({
                'decimals': res.decimals[:20],
                'integers': res.integers[:30],
                'percents': res.percents[:20],
                'score_pairs': res.score_pairs[:10],
            })

    pool = build_candidate_pool([r for _, _, r in results])
    preset_result = parse_with_preset([r for _, _, r in results], parser_preset, pool)

    st.subheader('Preset parser result')
    st.caption('Guven Custom Mixed Pack: scoreboard + stat table + odds ekranlarını birlikte yorumlar. Guven Scoreboard: quarter/lead odaklıdır. Guven Stats Table: FG/3PT/FT satırlarını öne alır.')
    p1, p2 = st.columns([1, 2])
    with p1:
        st.metric('Preset used', preset_result.preset_name)
        st.metric('Confidence', preset_result.confidence)
    with p2:
        st.write('Preset notes')
        for note in preset_result.notes:
            st.write(f'- {note}')
        if not preset_result.notes:
            st.write('No preset-specific note.')
    st.json(preset_result.suggestions)

    st.subheader('Candidate mapping')
    st.caption('Öneri mantığı: live line için 120–260, HT total için 60–120, FTA için 0–40, skor çifti farkından lead. Preset sonuçları sadece başlangıç önerisidir.')

    c1, c2, c3 = st.columns(3)
    with c1:
        q1_sel = _select_candidate('Q1 total candidate', pool['q_totals'], 'ss_q1')
        q2_sel = _select_candidate('Q2 total candidate', pool['q_totals'], 'ss_q2')
        ht_total_sel = _select_candidate('HT total candidate', pool['ht_total'], 'ss_ht_total')
        live_line_sel = _select_candidate('Live line candidate', pool['live_line'], 'ss_live_line')
    with c2:
        fta_sel = _select_candidate('HT FTA candidate', pool['fta'], 'ss_fta')
        lead_sel = _select_candidate('HT lead candidate', pool['lead'], 'ss_lead')
        fg1 = _select_candidate('FG% team 1', pool['percent'], 'ss_fg1')
        fg2 = _select_candidate('FG% team 2', pool['percent'], 'ss_fg2')
    with c3:
        tp1 = _select_candidate('3PT% team 1', pool['percent'], 'ss_tp1')
        tp2 = _select_candidate('3PT% team 2', pool['percent'], 'ss_tp2')
        score_pair = st.selectbox('Score pair candidate', ['Manual / none'] + [f'{a}-{b}' for a, b in pool['score_pairs']], key='ss_score_pair')
        control_team = st.checkbox('Control Team Expected?', value=False, key='ss_control_team')

    computed_ht = round((q1_sel or 0) + (q2_sel or 0), 1) if (q1_sel is not None and q2_sel is not None) else None
    computed_fg = round(((fg1 or 0) + (fg2 or 0)) / 2, 1) if (fg1 is not None and fg2 is not None) else None
    computed_tp = round(((tp1 or 0) + (tp2 or 0)) / 2, 1) if (tp1 is not None and tp2 is not None) else None

    suggestions = {
        'q1_total': q1_sel if q1_sel is not None else preset_result.suggestions.get('q1_total'),
        'q2_total': q2_sel if q2_sel is not None else preset_result.suggestions.get('q2_total'),
        'ht_total': ht_total_sel if ht_total_sel is not None else (preset_result.suggestions.get('ht_total') if preset_result.suggestions.get('ht_total') is not None else computed_ht),
        'live_line': live_line_sel if live_line_sel is not None else preset_result.suggestions.get('live_line'),
        'ht_fta_total': int(fta_sel) if fta_sel is not None else preset_result.suggestions.get('ht_fta_total'),
        'ht_lead_abs': int(lead_sel) if lead_sel is not None else preset_result.suggestions.get('ht_lead_abs'),
        'ht_fg_avg_pct': computed_fg if computed_fg is not None else preset_result.suggestions.get('ht_fg_avg_pct'),
        'ht_3pt_avg_pct': computed_tp if computed_tp is not None else preset_result.suggestions.get('ht_3pt_avg_pct'),
        'control_team_expected': control_team,
    }
    st.write('Resolved suggestions', suggestions)

    match = st.text_input('Match name (manual)', value=st.session_state.get('live_defaults', {}).get('match', ''))
    league = st.text_input('League (manual)', value=st.session_state.get('live_defaults', {}).get('league', ''))

    if score_pair != 'Manual / none' and suggestions['ht_lead_abs'] is None:
        a, b = map(int, score_pair.split('-'))
        suggestions['ht_lead_abs'] = abs(a - b)

    if st.button('Send verified suggestions to Live Analysis'):
        live_defaults = {k: v for k, v in suggestions.items() if v is not None}
        live_defaults['match'] = match
        live_defaults['league'] = league
        st.session_state['live_defaults'] = live_defaults
        st.success('Değerler Live Analysis formuna aktarıldı. Lütfen son kontrolü orada yapın.')


def page_auto_intake():
    st.header('Auto Intake')
    st.caption("Bu modül sizin tipik workflow'unuza göre screenshot paketini otomatik ayrıştırır: scoreboard + stats + odds. Çıkan alanlar doğrudan analize gönderilebilir. Aykırı layout'larda yine manuel kontrol gerekir.")
    uploads = st.file_uploader('Upload screenshot pack', type=['png', 'jpg', 'jpeg', 'webp'], accept_multiple_files=True, key='auto_pack_upload')
    col1, col2 = st.columns(2)
    with col1:
        match = st.text_input('Match', value=st.session_state.get('live_defaults', {}).get('match', ''), key='auto_match')
    with col2:
        league = st.text_input('League', value=st.session_state.get('live_defaults', {}).get('league', ''), key='auto_league')
    bankroll = st.number_input('Bankroll TL', min_value=1000, max_value=1000000, value=10000, step=500, key='auto_bankroll')

    if not uploads:
        st.info('Scoreboard + stats + odds ekranlarını birlikte yükleyin.')
        return

    named_uploads = [(up.name, up.read()) for up in uploads]
    if st.button('Run full auto extraction', type='primary'):
        with st.spinner('Auto pack parsing...'):
            auto_result = auto_extract_pack(named_uploads)
        st.session_state['auto_pack_result'] = auto_result

    auto_result = st.session_state.get('auto_pack_result')
    if not auto_result:
        return

    st.subheader('Detected layouts')
    st.json(auto_result.detected_layouts)

    conf_rows = []
    for field, value in auto_result.suggestions.items():
        if field == 'control_team_expected':
            continue
        conf_rows.append({
            'Field': field,
            'Value': value,
            'Confidence': auto_result.field_confidence.get(field, 'low'),
            'Source': auto_result.field_sources.get(field, ''),
        })
    st.dataframe(pd.DataFrame(conf_rows), use_container_width=True, hide_index=True)

    st.subheader('Auto notes')
    for note in auto_result.notes:
        st.write(f'- {note}')

    with st.expander('Raw OCR texts'):
        for name, raw_text in auto_result.raw_texts.items():
            st.text_area(name, value=raw_text, height=180, key=f'raw_{name}')

    detected = auto_result.suggestions
    critical_missing = [k for k in ['ht_total', 'live_line', 'ht_fta_total', 'ht_lead_abs', 'ht_fg_avg_pct'] if detected.get(k) in (None, 0)]
    if critical_missing:
        st.warning('Manuel kontrol önerilen alanlar: ' + ', '.join(critical_missing))

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button('Send auto fields to Live Analysis'):
            _autofill_to_live_defaults(auto_result, match, league)
            st.success('Auto alanlar Live Analysis formuna gönderildi.')
    with c2:
        ready = bool(match.strip() and league.strip() and not critical_missing)
        if st.button('Run automatic analysis now'):
            if not match.strip() or not league.strip():
                st.error('Match ve League girin.')
            elif critical_missing:
                st.error('Kritik alanlar eksik. Otomatik analiz için önce bunlar dolu olmalı.')
            else:
                live_input = _build_live_input_from_auto(match.strip(), league.strip(), detected)
                active_version = get_active_version()
                engine = RuleEngine(get_active_rules(), model_version=active_version['version_name'])
                result = engine.analyze(live_input, bankroll_tl=int(bankroll))
                st.session_state['last_auto_analysis'] = (live_input, result)
                show_analysis(result)
    with c3:
        if st.button('Save automatic analysis'):
            payload = st.session_state.get('last_auto_analysis')
            if not payload:
                st.error('Önce otomatik analizi çalıştırın.')
            else:
                live_input, result = payload
                data = {**live_input.__dict__, **result.to_dict()}
                analysis_id = save_analysis(data)
                st.success(f'Automatic analysis saved. ID: {analysis_id}')

    payload = st.session_state.get('last_auto_analysis')
    if payload:
        st.subheader('Last automatic analysis')
        _, result = payload
        show_analysis(result)


def page_export():
    st.header('Export Center')
    bundle = export_bundle()
    analyses_count = len(bundle['analyses'])
    pm_count = len(bundle['postmortems'])
    versions_count = len(bundle['model_versions'])
    c1, c2, c3 = st.columns(3)
    c1.metric('Analyses', analyses_count)
    c2.metric('Post-mortems', pm_count)
    c3.metric('Versions', versions_count)

    if st.button('Build Excel export'):
        output = export_bundle_to_excel(bundle, EXPORT_DIR / 'alt_playbook_export_v2.xlsx')
        st.success(f'Export hazır: {output.name}')
        with open(output, 'rb') as f:
            st.download_button('Download Excel export', data=f.read(), file_name=output.name)


def page_dashboard():
    st.header('Dashboard')
    analyses = pd.DataFrame([dict(r) for r in load_analyses(1000)])
    if analyses.empty:
        st.write('Henüz veri yok.')
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Total Analyses', len(analyses))
    c2.metric('PAS %', round((analyses['decision'].eq('PAS').mean() * 100), 1))
    c3.metric('LEAN %', round((analyses['decision'].eq('LEAN ALT').mean() * 100), 1))
    c4.metric('STRONG %', round((analyses['decision'].eq('STRONG ALT').mean() * 100), 1))

    st.subheader('Decision distribution')
    st.bar_chart(analyses['decision'].value_counts())

    if 'model_version' in analyses.columns:
        st.subheader('Version usage')
        st.bar_chart(analyses['model_version'].fillna('unknown').value_counts())



def page_infra():
    import os
    st.header('Cloud + Storage Status')
    has_supabase = bool(os.getenv('SUPABASE_URL')) or ('SUPABASE_URL' in getattr(st, 'secrets', {}))
    has_ai = bool(os.getenv('OPENAI_API_KEY')) or ('OPENAI_API_KEY' in getattr(st, 'secrets', {}))
    a, b = st.columns(2)
    a.metric('Supabase backend', 'Ready' if has_supabase else 'SQLite fallback')
    b.metric('Vision adapter', 'Key detected' if has_ai else 'Deterministic fallback')
    st.caption('Supabase secrets varsa kalıcı cloud storage kullanılır. Yoksa SQLite ile devam eder.')
    st.code('SUPABASE_URL\nSUPABASE_KEY\nOPENAI_API_KEY', language='bash')


def page_ai_intake():
    st.header('AI-assisted Intake')
    uploads = st.file_uploader('Upload screenshots for AI-assisted extraction', type=['png', 'jpg', 'jpeg', 'webp'], accept_multiple_files=True, key='ai_uploads')
    if not uploads:
        st.info('Scoreboard + stats + odds ekranlarını birlikte yükleyin.')
        return
    preset = st.selectbox('Preset', ['Auto detect', 'Guven Custom Mixed Pack', 'Flashscore-like', 'OddsPortal-like', 'Generic'])
    if st.button('Run AI-assisted extraction'):
        named_uploads = [(u.name, u.getvalue()) for u in uploads]
        result = extract_with_ai_if_available(named_uploads, preset=preset)
        st.metric('Provider', result.provider)
        st.json(result.suggestions)
        for note in result.notes:
            st.write(f'- {note}')
        st.session_state['live_defaults'] = {k: v for k, v in result.suggestions.items() if v is not None}
        st.success('Öneriler Live Analysis varsayılanlarına aktarıldı.')

pages = {
    'Auto Intake': page_auto_intake,
    'AI-assisted Intake': page_ai_intake,
    'Cloud + Storage': page_infra,
    'Live Analysis': page_live_analysis,
    'Learning Center': page_learning_center,
    'Dashboard': page_dashboard,
    'Saved Analyses': page_database,
    'Post-Mortem': page_postmortem,
    'Workbook Preview': page_workbook,
    'Screenshot Assist': page_screenshot_assist,
    'Rules + Versions': page_versions_and_rules,
    'Export Center': page_export,
}



def inject_mobile_css():
    st.markdown("""
    <style>
    .block-container {padding-top: 0.8rem; padding-bottom: 4.5rem; padding-left: 0.8rem; padding-right: 0.8rem; max-width: 1200px;}
    h1, h2, h3 {letter-spacing: -0.02em;}
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.18);
        border-radius: 14px;
        padding: 0.7rem 0.8rem;
        background: rgba(250,250,250,0.02);
    }
    .stButton > button, .stDownloadButton > button {width: 100%; border-radius: 12px; min-height: 2.8rem; font-weight: 600;}
    div[data-testid="stHorizontalBlock"] > div {align-self: stretch;}
    @media (max-width: 768px) {
        .block-container {padding-left: 0.55rem; padding-right: 0.55rem; padding-top: 0.6rem;}
        div[data-testid="stMetric"] {padding: 0.65rem;}
        h1 {font-size: 1.55rem;}
        h2 {font-size: 1.25rem;}
        h3 {font-size: 1.05rem;}
    }
    </style>
    """, unsafe_allow_html=True)


def render_header():
    active_version = get_active_version()
    st.title('ALT Playbook 5SRS Mobile Web')
    top1, top2 = st.columns([1.2, 1])
    with top1:
        st.caption('Mobil odaklı canlı analiz + post-mortem çalışma paneli')
    with top2:
        st.caption(f"Aktif sürüm: {active_version['version_name']} ({active_version['status']})")


def render_navigation():
    options = list(pages.keys())
    icon_map = {
        'Auto Intake': '📥',
        'Live Analysis': '🎯',
        'Learning Center': '🧠',
        'Dashboard': '📊',
        'Saved Analyses': '🗂️',
        'Post-Mortem': '🧪',
        'Workbook Preview': '📘',
        'Screenshot Assist': '🖼️',
        'Rules + Versions': '⚙️',
        'Export Center': '⬇️',
    }
    pretty = [f"{icon_map.get(x, '•')} {x}" for x in options]
    current = st.session_state.get('nav_page', pretty[0])
    selected = st.selectbox('Bölüm', pretty, index=pretty.index(current) if current in pretty else 0)
    st.session_state['nav_page'] = selected
    page_name = options[pretty.index(selected)]
    return page_name


inject_mobile_css()
render_header()
selected_page = render_navigation()
pages[selected_page]()
