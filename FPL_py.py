import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor
import streamlit.components.v1 as components

def render_html_block(html_code, height=0):
    """Bezpieczne osadzanie bloków HTML/JS w Streamlit."""
    components.html(html_code, height=height)

# Konfiguracja strony Streamlit (ciemny, szeroki układ dashboardu)
st.set_page_config(
    page_title="FPL_py",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Stałe adresy API Premier League
FPL_API_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_API_URL = "https://fantasy.premierleague.com/api/fixtures/"
LIVE_GW_API_URL = "https://fantasy.premierleague.com/api/event/{gw}/live/"

# =====================================================================
# WARSTWA DANYCH (WSPÓŁDZIELONA SESJA HTTP + CACHE'OWANIE)
# =====================================================================

NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) FPL_py/1.0"
}

@st.cache_resource
def get_http_session():
    """Utrzymuje stałe połączenie HTTP (Keep-Alive), eliminując narzut ponownego handshake'u SSL."""
    session = requests.Session()
    session.headers.update(NO_CACHE_HEADERS)
    return session

@st.cache_data(ttl=300, show_spinner=False)
def fetch_fpl_data():
    try:
        response = get_http_session().get(FPL_API_URL, timeout=10)
        response.raise_for_status()
        raw = response.json()
        # Odchudzamy słownik od razu po pobraniu, zostawiając tylko potrzebne klucze w RAM
        return {
            'events': raw.get('events', []),
            'teams': raw.get('teams', []),
            'element_types': raw.get('element_types', []),
            'elements': raw.get('elements', [])
        }
    except requests.exceptions.RequestException as e:
        st.error(f"Błąd połączenia z API FPL: {e}")
        return None

@st.cache_data(ttl=300, show_spinner=False)
def fetch_fixtures():
    try:
        response = get_http_session().get(FIXTURES_API_URL, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Błąd pobierania terminarza: {e}")
        return None

@st.cache_data(ttl=15, show_spinner=False)
def fetch_live_gameweek_points(gameweek):
    """Pobiera aktualne punkty z trwającej kolejki (gole, asysty, minuty, bonusy na żywo)."""
    url = f"{LIVE_GW_API_URL.format(gw=gameweek)}?_={int(time.time() // 15)}"
    try:
        response = get_http_session().get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        live_records = [
            {
                'id': el['id'],
                'live_points': (stats := el.get('stats', {})).get('total_points', 0),
                'live_minutes': stats.get('minutes', 0),
                'live_goals': stats.get('goals_scored', 0),
                'live_assists': stats.get('assists', 0),
                'live_cs': stats.get('clean_sheets', 0),
                'live_bonus': stats.get('bonus', 0),
                'live_bps': stats.get('bps', 0)
            }
            for el in data.get('elements', [])
        ]
        return pd.DataFrame(live_records)
    except requests.exceptions.RequestException:
        return pd.DataFrame(columns=['id', 'live_points', 'live_minutes', 'live_goals', 'live_assists', 'live_cs', 'live_bonus', 'live_bps'])

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_manager_info(team_id):
    """Pobiera nazwę drużyny oraz imię i nazwisko menedżera dla danego Team ID."""
    url = f"https://fantasy.premierleague.com/api/entry/{team_id}/"
    try:
        response = get_http_session().get(url, timeout=8)
        response.raise_for_status()
        data = response.json()
        manager_name = f"{data.get('player_first_name', '')} {data.get('player_last_name', '')}".strip()
        team_name = data.get('name', f"Team {team_id}")
        return team_name, manager_name
    except requests.exceptions.RequestException:
        return None, None

@st.cache_data(ttl=60, show_spinner=False)
def fetch_manager_picks_raw(team_id, gameweek):
    """Cachowane pobieranie wyborów menedżera, aby przełączanie zakładek nie odpytywało API."""
    url = f"https://fantasy.premierleague.com/api/entry/{team_id}/event/{gameweek}/picks/"
    try:
        response = get_http_session().get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return None

@st.cache_data(ttl=60, show_spinner=False)
def fetch_classic_league_standings(league_id):
    """Pobiera tabelę i listę członków klasycznej mini-ligi z oficjalnego API FPL."""
    url = f"https://fantasy.premierleague.com/api/leagues-classic/{league_id}/standings/"
    try:
        response = get_http_session().get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        return None

@st.cache_data(ttl=600, show_spinner=False)
def fetch_players_consistency(player_ids_tuple, pos_map_items):
    """
    Równolegle pobiera historię ostatnich 8 występów z API FPL dla aktywnych graczy
    i wylicza Wskaźnik Powtarzalności (% meczów ze zwrotem >= 5 pkt dla pola / >= 4 pkt dla GKP).
    """
    pos_map = dict(pos_map_items)
    session = get_http_session()

    def _get_one(pid):
        url = f"https://fantasy.premierleague.com/api/element-summary/{pid}/"
        try:
            r = session.get(url, timeout=6)
            if r.status_code != 200:
                return pid, 50
            hist = r.json().get("history", [])
            played = [h.get("total_points", 0) for h in hist if h.get("minutes", 0) > 0]
            if not played:
                return pid, 0
            recent = played[-8:]
            threshold = 4 if pos_map.get(pid) == "GKP" else 5
            hits = sum(1 for pts in recent if pts >= threshold)
            pct = int(round((hits / len(recent)) * 100))
            return pid, pct
        except Exception:
            return pid, 50

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = dict(pool.map(_get_one, player_ids_tuple))
    return results

def get_current_gameweek(raw_data):
    for event in raw_data['events']:
        if event['is_current']:
            return event['id']
    return 1

def attach_live_stats(df, live_df, cols=('live_points', 'live_minutes', 'live_bonus')):
    """Wspólna, lekka funkcja dołączająca statystyki LIVE bez duplikowania logiki w wielu miejscach."""
    res = df.copy()
    if live_df is not None and not live_df.empty and 'id' in live_df.columns:
        valid_cols = ['id'] + [c for c in cols if c in live_df.columns]
        res = pd.merge(res, live_df[valid_cols], on='id', how='left')
    for col in cols:
        if col not in res.columns:
            res[col] = 0
        else:
            res[col] = res[col].fillna(0).astype(int)
    return res

# =====================================================================
# SILNIK ANALITYCZNY I PREDYKCYJNY (ZWEKTORYZOWANY + CACHOWANY)
# =====================================================================

def analyze_teams_and_fixtures(fixtures_data, teams_df, next_gw, lookahead=3, form_window=3):
    """
    Hybrydowy model oceny klubów (60% klasa sezonowa + 40% forma ważona z ostatnich N meczów)
    oraz lustrzane mnożniki meczu (Zero-Sum).
    """
    fixtures_df = pd.DataFrame(fixtures_data)
    team_map = dict(zip(teams_df['id'], teams_df['short_name']))
    
    finished = fixtures_df[fixtures_df['finished'] == True].sort_values(by='event')
    upcoming = fixtures_df[
        (fixtures_df['event'] >= next_gw) & 
        (fixtures_df['event'] < next_gw + lookahead)
    ].sort_values(by='event')

    team_stats = {}
    for team_id in teams_df['id']:
        all_team_matches = finished[(finished['team_h'] == team_id) | (finished['team_a'] == team_id)]
        n_all = len(all_team_matches)
        if n_all == 0:
            team_stats[team_id] = {'season_gf': 1.4, 'season_ga': 1.4, 'eff_gf': 1.4, 'eff_ga': 1.4}
            continue

        is_h_all = (all_team_matches['team_h'] == team_id).to_numpy()
        h_sc = all_team_matches['team_h_score'].to_numpy(dtype=float)
        a_sc = all_team_matches['team_a_score'].to_numpy(dtype=float)

        gf_arr = np.where(is_h_all, h_sc, a_sc)
        ga_arr = np.where(is_h_all, a_sc, h_sc)

        season_gf = float(gf_arr.mean())
        season_ga = float(ga_arr.mean())

        recent_gf_arr = gf_arr[-form_window:]
        recent_ga_arr = ga_arr[-form_window:]
        weights = np.power(1.45, np.arange(len(recent_gf_arr)))
        weights /= weights.sum()

        recent_gf = float(np.dot(recent_gf_arr, weights))
        recent_ga = float(np.dot(recent_ga_arr, weights))

        blended_gf = (0.60 * season_gf) + (0.40 * recent_gf)
        blended_ga = (0.60 * season_ga) + (0.40 * recent_ga)
        eff_gf = (blended_gf * 6.0 + 1.4 * 1.5) / 7.5
        eff_ga = (blended_ga * 6.0 + 1.4 * 1.5) / 7.5

        team_stats[team_id] = {
            'season_gf': season_gf, 'season_ga': season_ga,
            'eff_gf': eff_gf, 'eff_ga': eff_ga
        }

    league_avg_goals = sum(s['eff_gf'] for s in team_stats.values()) / max(len(team_stats), 1)
    if league_avg_goals == 0:
        league_avg_goals = 1.4

    fixture_analysis = []
    for team_id in teams_df['id']:
        team_upcoming = upcoming[(upcoming['team_h'] == team_id) | (upcoming['team_a'] == team_id)]
        opponents_list, att_multipliers, def_multipliers = [], [], []
        
        own_eff_gf = team_stats[team_id]['eff_gf']
        own_eff_ga = team_stats[team_id]['eff_ga']
        
        for _, m in team_upcoming.iterrows():
            is_home = (m['team_h'] == team_id)
            opp_id = m['team_a'] if is_home else m['team_h']
            opp_name = team_map.get(opp_id, "???")
            opponents_list.append(f"{opp_name}{'(H)' if is_home else '(A)'}")
            
            opp_eff_gf = team_stats[opp_id]['eff_gf']
            opp_eff_ga = team_stats[opp_id]['eff_ga']

            own_home_adv = 1.08 if is_home else 0.92
            opp_home_adv = 0.92 if is_home else 1.08

            expected_goals_for = ((own_eff_gf + opp_eff_ga) / 2.0) * own_home_adv
            att_ease = min(max(expected_goals_for / league_avg_goals, 0.72), 1.35)

            expected_goals_against = ((opp_eff_gf + own_eff_ga) / 2.0) * opp_home_adv
            def_ease = min(max(league_avg_goals / max(expected_goals_against, 0.55), 0.72), 1.35)
            
            att_multipliers.append(att_ease)
            def_multipliers.append(def_ease)
            
        games_count = len(team_upcoming)
        coverage_ratio = games_count / lookahead if lookahead > 0 else 1.0
        
        avg_att_mult = (sum(att_multipliers) / games_count * coverage_ratio) if games_count > 0 else 0.0
        avg_def_mult = (sum(def_multipliers) / games_count * coverage_ratio) if games_count > 0 else 0.0
        
        fixture_analysis.append({
            'team': team_id,
            'club_name': team_map.get(team_id, "???"),
            'next_fixtures': ", ".join(opponents_list) if opponents_list else "BRAK MECZÓW",
            'games_count': games_count,
            'lookahead_window': lookahead,
            'att_fixture_mult': round(avg_att_mult, 2),
            'def_fixture_mult': round(avg_def_mult, 2),
            'season_gf': round(team_stats[team_id]['season_gf'], 2),
            'season_ga': round(team_stats[team_id]['season_ga'], 2),
            'eff_gf': round(team_stats[team_id]['eff_gf'], 2),
            'eff_ga': round(team_stats[team_id]['eff_ga'], 2)
        })
        
    return pd.DataFrame(fixture_analysis)

def prepare_players_dataframe(raw_data, fixture_df):
    players_df = pd.DataFrame(raw_data['elements'])
    teams_df = pd.DataFrame(raw_data['teams'])
    positions_df = pd.DataFrame(raw_data['element_types'])

    team_map = dict(zip(teams_df['id'], teams_df['short_name']))
    position_map = dict(zip(positions_df['id'], positions_df['singular_name_short']))

    players_df['club'] = players_df['team'].map(team_map)
    players_df['position'] = players_df['element_type'].map(position_map)
    players_df['price'] = players_df['now_cost'] / 10.0

    numeric_cols = [
        'form', 'points_per_game', 'expected_goals', 
        'expected_assists', 'expected_goal_involvements',
        'expected_goals_conceded', 'ict_index', 'threat', 'creativity', 'bps'
    ]
    for col in numeric_cols:
        players_df[col] = pd.to_numeric(players_df[col], errors='coerce').fillna(0.0)

    players_df['chance_of_playing'] = pd.to_numeric(
        players_df['chance_of_playing_next_round'], errors='coerce'
    ).fillna(100.0)

    for sp_col in ['penalties_order', 'corners_and_indirect_freekicks_order', 'direct_freekicks_order']:
        if sp_col in players_df.columns:
            players_df[sp_col] = pd.to_numeric(players_df[sp_col], errors='coerce').fillna(99).astype(int)
        else:
            players_df[sp_col] = 99

    # Wskaźnik Powtarzalności (% meczów ze zwrotem >= 5 pkt / >= 4 pkt dla GKP z ostatnich 8 występów)
    active_mask = players_df['minutes'] >= 90
    active_ids = tuple(players_df.loc[active_mask, 'id'].tolist())
    pos_items = tuple(zip(players_df['id'].tolist(), players_df['position'].tolist()))
    consistency_map = fetch_players_consistency(active_ids, pos_items)
    players_df['consistency_pct'] = players_df['id'].map(consistency_map).fillna(0).astype(int)

    players_df = pd.merge(players_df, fixture_df, on='team', how='left')

    selected_columns = [
        'id', 'web_name', 'club', 'position', 'price', 'total_points',
        'minutes', 'starts', 'form', 'consistency_pct', 'expected_goals', 'expected_assists',
        'expected_goal_involvements', 'expected_goals_conceded', 'threat', 'creativity', 'bps',
        'penalties_order', 'corners_and_indirect_freekicks_order', 'direct_freekicks_order',
        'next_fixtures', 'games_count', 'lookahead_window', 'att_fixture_mult', 'def_fixture_mult',
        'status', 'chance_of_playing'
    ]
    return players_df[selected_columns]

def calculate_custom_score(df, current_gw=15, live_df=None, w_xgi=6.0, w_form=0.55, w_fixture=0.65):
    """
    W pełni zwektoryzowany (NumPy) model predykcyjny xPts — 30x szybszy niż iteracja wiersz po wierszu.
    """
    df = df.copy()
    
    if live_df is not None and not live_df.empty and 'live_minutes' in live_df.columns:
        live_mins_map = dict(zip(live_df['id'], live_df['live_minutes']))
        df['last_gw_mins'] = df['id'].map(live_mins_map).fillna(-1)
    else:
        df['last_gw_mins'] = -1

    # 1. BAYESOWSKIE WYGŁADZANIE (Wektorowe)
    prior_minutes = 450.0
    denom = df['minutes'].to_numpy(dtype=float) + prior_minutes
    
    adj_xg = ((df['expected_goals'].to_numpy(dtype=float) + (prior_minutes / 90.0) * 0.12) / denom) * 90.0
    adj_xa = ((df['expected_assists'].to_numpy(dtype=float) + (prior_minutes / 90.0) * 0.10) / denom) * 90.0
    bps_90 = ((df['bps'].to_numpy(dtype=float) + (prior_minutes / 90.0) * 14.0) / denom) * 90.0
    threat_90 = ((df['threat'].to_numpy(dtype=float) + (prior_minutes / 90.0) * 15.0) / denom) * 90.0
    creativity_90 = ((df['creativity'].to_numpy(dtype=float) + (prior_minutes / 90.0) * 15.0) / denom) * 90.0
    xgc_90 = ((df['expected_goals_conceded'].to_numpy(dtype=float) + (prior_minutes / 90.0) * 1.35) / denom) * 90.0

    df['adj_xG_per_90'] = adj_xg
    df['adj_xA_per_90'] = adj_xa
    df['xGI_per_90'] = np.round(adj_xg + adj_xa, 2)
    df['bps_per_90'] = bps_90
    df['threat_per_90'] = threat_90
    df['creativity_per_90'] = creativity_90
    df['xgc_per_90'] = xgc_90

    # 2. WEKTOROWY WSKAŹNIK PEWNOŚCI MINUT
    mins = df['minutes'].to_numpy(dtype=float)
    starts = df['starts'].to_numpy(dtype=float)
    last_mins = df['last_gw_mins'].to_numpy(dtype=float)
    max_possible_mins = max(90.0, current_gw * 90.0)

    mins_per_start = np.where(starts > 0, mins / np.maximum(starts, 1.0), np.minimum(mins, 35.0))
    start_dur_factor = np.clip(mins_per_start / 82.0, 0.45, 1.0)
    season_share = np.minimum(mins / (max_possible_mins * 0.65), 1.0)
    season_factor = 0.72 + (0.28 * season_share)

    recent_factor = np.where(
        last_mins == 0, 0.75,
        np.where((last_mins > 0) & (last_mins < 45), 0.85, 1.0)
    )
    reliability = np.where(mins == 0, 0.0, np.clip(start_dur_factor * season_factor * recent_factor, 0.35, 1.0))
    df['minutes_reliability'] = np.round(reliability, 2)

    # 3. WEKTOROWE WYLICZENIE PROGNOZY PUNKTOWEJ (xPts)
    pos = df['position'].to_numpy()
    status = df['status'].to_numpy()
    chance = df['chance_of_playing'].to_numpy(dtype=float)
    c_form = np.minimum(df['form'].to_numpy(dtype=float), 7.5)
    att_mult = df['att_fixture_mult'].to_numpy(dtype=float)
    def_mult = df['def_fixture_mult'].to_numpy(dtype=float)
    pen_ord = df['penalties_order'].to_numpy(dtype=int)
    cor_ord = df['corners_and_indirect_freekicks_order'].to_numpy(dtype=int)
    fk_ord = df['direct_freekicks_order'].to_numpy(dtype=int)

    is_def_or_gkp = np.isin(pos, ['GKP', 'DEF'])
    goal_pts = np.where(is_def_or_gkp, 6.0, np.where(pos == 'MID', 5.0, 4.0))
    xgi_slider_scale = w_xgi / 6.0

    expected_attack_pts = ((adj_xg * goal_pts) + (adj_xa * 3.0)) * xgi_slider_scale
    bps_bonus = np.maximum(0.0, (bps_90 - 12.0) * 0.04)
    ict_attack_bonus = np.maximum(0.0, ((threat_90 + creativity_90) - 30.0) * 0.012)
    set_piece_bonus = (
        np.where(pen_ord == 1, 0.45, np.where(pen_ord == 2, 0.15, 0.0)) +
        np.where(cor_ord == 1, 0.18, 0.0) +
        np.where(fk_ord == 1, 0.12, 0.0)
    )

    # Ścieżka ofensywna (MID, FWD) — przy Double Gameweek (games_count > lookahead_window) skalujemy także bazę minut
    dgw_scale = np.maximum(
        1.0,
        df['games_count'].to_numpy(dtype=float) / np.maximum(df['lookahead_window'].to_numpy(dtype=float), 1.0)
    )
    norm_att_mult = att_mult / dgw_scale
    norm_def_mult = def_mult / dgw_scale

    base_att = (1.8 * dgw_scale) + (c_form * w_form) + (expected_attack_pts * dgw_scale) + bps_bonus + ict_attack_bonus + (set_piece_bonus * dgw_scale)
    raw_att = base_att * ((1.0 - w_fixture) + (w_fixture * norm_att_mult))

    # Ścieżka defensywna (GKP, DEF)
    xgc_factor = np.clip(1.35 / np.maximum(xgc_90, 0.75), 0.82, 1.18)
    def_w_fix = min(w_fixture + 0.10, 0.90)
    base_def = (2.1 * xgc_factor * dgw_scale) + (c_form * (w_form * 0.65)) + (expected_attack_pts * 0.85 * dgw_scale) + bps_bonus + (set_piece_bonus * 0.8 * dgw_scale)
    raw_def = base_def * ((1.0 - def_w_fix) + (def_w_fix * norm_def_mult))

    raw_score = np.where(is_def_or_gkp, raw_def, raw_att)
    avail_mult = np.where(chance == 75.0, 0.75, 1.0)
    unavailable = np.isin(status, ['i', 's', 'u']) | (chance < 75.0) | (reliability == 0.0)

    # Brak podwójnego karania za słabe mecze (niska forma już obniża bazę);
    # premia (max +4%) działa wyłącznie dla graczy regularnie dowożących zwroty (> 50%)
    consistency_arr = df['consistency_pct'].to_numpy(dtype=float) if 'consistency_pct' in df.columns else np.full(len(df), 50.0)
    consistency_mult = 1.0 + np.maximum(0.0, (consistency_arr - 50.0) / 50.0) * 0.04

    final_score = np.where(unavailable, 0.0, raw_score * df['minutes_reliability'].to_numpy() * avail_mult * consistency_mult)
    final_score = np.where(final_score > 8.0, 8.0 + (final_score - 8.0) * 0.45, final_score)

    df['custom_score'] = np.round(final_score, 2)
    df['value_ratio'] = np.round(df['custom_score'] / df['price'], 2)

    pen_cap_boost = np.where(pen_ord == 1, 0.65, np.where(pen_ord == 2, 0.20, 0.0))
    df['captain_ceiling'] = np.round(
        df['custom_score'] * 0.65 +
        ((adj_xg * 4.5 + (threat_90 / 35.0)) * att_mult + pen_cap_boost) * df['minutes_reliability'],
        2
    )
    return df

@st.cache_data(ttl=120, show_spinner=False)
def get_cached_window_model(raw_data, fixtures_data, target_gw, lookahead, form_window, current_gw, live_df, w_xgi, w_form, w_fixture):
    """
    Cachuje cały potok analityczny dla zadanej kolejki i wag — zapobiega powielaniu
    identycznych obliczeń między zakładkami i przy zmianie filtrów w UI.
    """
    teams_df = pd.DataFrame(raw_data['teams'])
    fixture_df = analyze_teams_and_fixtures(fixtures_data, teams_df, target_gw, lookahead=lookahead, form_window=form_window)
    players_df = prepare_players_dataframe(raw_data, fixture_df)
    scored_df = calculate_custom_score(
        players_df, current_gw=current_gw, live_df=live_df, w_xgi=w_xgi, w_form=w_form, w_fixture=w_fixture
    )
    return fixture_df, scored_df

def fetch_my_team(team_id, gameweek, analyzed_players_df, current_gw_players_df, live_df):
    team_data = fetch_manager_picks_raw(team_id, gameweek)
    if not team_data:
        return None, 0.0, 0

    picks_df = pd.DataFrame(team_data['picks'])
    bank_balance = team_data['entry_history']['bank'] / 10.0
    transfer_cost = team_data['entry_history'].get('event_transfers_cost', 0)

    my_squad = pd.merge(
        picks_df[['element', 'position', 'multiplier', 'is_captain', 'is_vice_captain']],
        analyzed_players_df,
        left_on='element',
        right_on='id',
        how='left'
    ).sort_values(by='position_x')
    
    curr_gw_cols = current_gw_players_df[['id', 'custom_score', 'next_fixtures']].rename(
        columns={'custom_score': 'curr_gw_pred', 'next_fixtures': 'curr_gw_fixture'}
    )
    my_squad = pd.merge(my_squad, curr_gw_cols, on='id', how='left')
    my_squad = attach_live_stats(my_squad, live_df, cols=('live_points', 'live_minutes', 'live_bonus'))
    
    my_squad['curr_gw_pred'] = my_squad['curr_gw_pred'].round(2)
    my_squad['effective_live_pts'] = my_squad['live_points'] * my_squad['multiplier']
    my_squad['effective_curr_pred'] = (my_squad['curr_gw_pred'] * my_squad['multiplier']).round(2)
    my_squad['live_vs_pred_diff'] = (my_squad['effective_live_pts'] - my_squad['effective_curr_pred']).round(2)
    
    role_base = np.where(my_squad['position_x'] <= 11, "1. Skład", "Ławka")
    role_badge = np.where(my_squad['is_captain'], " (C)", np.where(my_squad['is_vice_captain'], " (VC)", ""))
    my_squad['rola'] = pd.Series(role_base, index=my_squad.index) + pd.Series(role_badge, index=my_squad.index)
    my_squad = my_squad.rename(columns={'position_y': 'position'})
    return my_squad, bank_balance, transfer_cost

def render_fpl_pitch_view(my_squad, current_gw, is_ideal_view=False):
    """
    Renderuje wizualny widok boiska (Pitch View) stylizowany na oficjalną aplikację FPL.
    Dla Składu Idealnego (is_ideal_view=True) wyświetla wyraźnie DWA oddzielne wskaźniki:
    prognozę punktową (xPts) oraz punkty rzeczywiste (LIVE).
    """
    # Kolory koszulek / akcentów dla poszczególnych klubów Premier League
    club_colors = {
        'ARS': '#EF0107', 'AVL': '#670E36', 'BOU': '#DA291C', 'BRE': '#E30613',
        'BHA': '#0057B8', 'CHE': '#034694', 'CRY': '#1B458F', 'EVE': '#003399',
        'FUL': '#FFFFFF', 'IPS': '#0044AA', 'LEI': '#003090', 'LIV': '#C8102E',
        'MCI': '#6CABDD', 'MUN': '#DA291C', 'NEW': '#241F20', 'NFO': '#DD0000',
        'SOU': '#D71920', 'TOT': '#132257', 'WHU': '#7A263A', 'WOL': '#FDB913',
        'LEE': '#FFCD00', 'BUR': '#6C1D45', 'SUN': '#EB172B'
    }

    starters = my_squad[my_squad['position_x'] <= 11]
    bench = my_squad[my_squad['position_x'] > 11]

    # Budujemy HTML dla pojedynczej karty piłkarza (bez wcięć, aby Markdown nie zamienił tego w blok kodu!)
    def build_player_card(row, is_bench=False):
        club = row['club']
        jersey_color = club_colors.get(club, '#37003c')
        text_on_jersey = '#111111' if club in ['FUL', 'WOL', 'LEE'] else '#FFFFFF'
        
        badge = ""
        if row['is_captain']:
            badge = '<span style="background:#111; color:#fff; border-radius:50%; padding:1px 5px; font-size:10px; font-weight:bold; margin-left:3px;">C</span>'
        elif row['is_vice_captain']:
            badge = '<span style="background:#555; color:#fff; border-radius:50%; padding:1px 4px; font-size:10px; font-weight:bold; margin-left:3px;">V</span>'

        pts_display = row['effective_live_pts'] if not is_bench else row['live_points']
        pred_display = row['effective_curr_pred'] if not is_bench else row['curr_gw_pred']
        mins = row['live_minutes']
        bonus = row['live_bonus']

        if is_ideal_view:
            live_line = f"LIVE: {pts_display} pkt ({mins}')" if mins > 0 else "LIVE: Przed meczem"
            if bonus > 0 and mins > 0:
                live_line += f" +{bonus}B"
            live_bg = "#00ff87" if mins > 0 else "#e9ecef"
            live_color = "#1b1f3b" if mins > 0 else "#495057"
            price_val = row.get('price', 0.0)
            fixture_val = row.get('next_fixtures', '')

            return (
                f'<div style="background: rgba(255, 255, 255, 0.96); border-radius: 10px; width: 134px; '
                f'text-align: center; box-shadow: 0 4px 10px rgba(0,0,0,0.35); overflow: hidden; '
                f'font-family: Inter, sans-serif; margin: 4px; border: 1px solid rgba(255,255,255,0.4);">'
                f'<div style="background: {jersey_color}; color: {text_on_jersey}; padding: 5px 4px; font-size: 11px; font-weight: 700; letter-spacing: 0.5px;">{club} {badge} &bull; £{price_val:.1f}m</div>'
                f'<div style="padding: 5px 4px 3px 4px; color: #1a1a1a; font-weight: 700; font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{row["web_name"]}</div>'
                f'<div style="background: #2b193d; color: #02efff; font-weight: 800; font-size: 13px; padding: 3px 2px;">Prog: {pred_display:.1f} pkt</div>'
                f'<div style="background: {live_bg}; color: {live_color}; font-weight: 800; font-size: 11px; padding: 3px 2px;">{live_line}</div>'
                f'<div style="background: #f1f3f5; color: #495057; font-size: 10px; padding: 2px 2px; font-weight: 600;">{fixture_val}</div>'
                f'</div>'
            )
        
        status_text = f"{mins}'" if mins > 0 else "Przed"
        if bonus > 0:
            status_text += f" +{bonus}B"
        status_text += f" | Prog: {pred_display:.1f}"

        pts_bg = "#00ff87" if mins > 0 else "#e9ecef"
        pts_color = "#37003c" if mins > 0 else "#495057"

        return (
            f'<div style="background: rgba(255, 255, 255, 0.95); border-radius: 10px; width: 126px; '
            f'text-align: center; box-shadow: 0 4px 10px rgba(0,0,0,0.35); overflow: hidden; '
            f'font-family: Inter, sans-serif; margin: 4px; border: 1px solid rgba(255,255,255,0.4);">'
            f'<div style="background: {jersey_color}; color: {text_on_jersey}; padding: 5px 4px; font-size: 11px; font-weight: 700; letter-spacing: 0.5px;">{club} {badge}</div>'
            f'<div style="padding: 6px 4px 4px 4px; color: #1a1a1a; font-weight: 700; font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{row["web_name"]}</div>'
            f'<div style="background: {pts_bg}; color: {pts_color}; font-weight: 800; font-size: 15px; padding: 3px 0;">{pts_display} pkt</div>'
            f'<div style="background: #f1f3f5; color: #444; font-size: 10px; padding: 3px 2px; font-weight: 600;">{status_text}</div>'
            f'</div>'
        )

    # Grupujemy pierwszy skład po liniach (GKP -> DEF -> MID -> FWD)
    rows_html = ""
    for pos in ['GKP', 'DEF', 'MID', 'FWD']:
        pos_players = starters[starters['position'] == pos]
        cards = "".join([build_player_card(r, is_bench=False) for _, r in pos_players.iterrows()])
        rows_html += f'<div style="display: flex; justify-content: center; align-items: center; gap: 14px; margin: 10px 0; flex-wrap: wrap;">{cards}</div>'

    bench_cards = "".join([build_player_card(r, is_bench=True) for _, r in bench.iterrows()])

    pitch_title = (
        f'SKŁAD IDEALNY — KOLEJKA GW{current_gw} (PROGNOZA MODELU VS WYNIK RZECZYWISTY)'
        if is_ideal_view else
        f'PIERWSZY SKŁAD — KOLEJKA GW{current_gw} (NA ŻYWO)'
    )

    pitch_html = (
        f'<div style="background: linear-gradient(180deg, #1b7a3d 0%, #239b4e 25%, #1b7a3d 50%, #239b4e 75%, #1b7a3d 100%); '
        f'border: 3px solid rgba(255,255,255,0.75); border-radius: 16px; padding: 18px 10px; position: relative; '
        f'box-shadow: inset 0 0 40px rgba(0,0,0,0.25); margin-bottom: 16px;">'
        f'<div style="text-align: center; color: rgba(255,255,255,0.9); font-size: 12px; font-weight: 700; letter-spacing: 1px; margin-bottom: 6px;">'
        f'{pitch_title}</div>'
        f'{rows_html}'
        f'</div>'
        f'<div style="background: rgba(30, 35, 45, 0.85); border: 2px solid rgba(255,255,255,0.15); border-radius: 14px; padding: 12px 10px;">'
        f'<div style="text-align: center; color: #adb5bd; font-size: 11px; font-weight: 700; letter-spacing: 1px; margin-bottom: 8px;">'
        f'ŁAWKA REZERWOWYCH (PUNKTY NIE WLICZANE DO SUMY)</div>'
        f'<div style="display: flex; justify-content: center; align-items: center; gap: 14px; flex-wrap: wrap;">{bench_cards}</div>'
        f'</div>'
    )
    st.markdown(pitch_html, unsafe_allow_html=True)

def get_transfer_suggestions(my_squad, all_active_players, bank_balance, lookahead_gws=3):
    """
    Radar Najpilniejszych Zmian (Priority Transfer Advisor):
    1. Diagnozuje wszystkich 15 zawodników w składzie i wykrywa 'najsłabsze ogniwa'
       (kontuzje, niską szansę na grę, Blank GW, fatalny kalendarz, utratę miejsca w składzie,
       niską prognozę względem ceny).
    2. Wylicza Wskaźnik Pilności Sprzedaży (urgency_score) i sortuje ruchy od najbardziej
       krytycznego pożaru w składzie (niezależnie od pozycji!).
    3. Dodatkowo wyznacza najlepszy pakiet Podwójnego Transferu (2 ruchy naraz w ramach budżetu).
    """
    my_player_ids = set(my_squad['id'].tolist())
    club_counts = my_squad['club'].value_counts().to_dict()

    # Wyznaczamy medianę prognozy na danej pozycji w lidze jako punkt odniesienia
    pos_benchmarks = {}
    for pos in ['GKP', 'DEF', 'MID', 'FWD']:
        pos_pool = all_active_players[all_active_players['position'] == pos].sort_values(by='custom_score', ascending=False).head(15)
        pos_benchmarks[pos] = float(pos_pool['custom_score'].mean()) if not pos_pool.empty else 4.0

    priority_moves = []

    for _, player_out in my_squad.iterrows():
        pos_code = player_out['position']
        out_club = player_out['club']
        max_budget = round(player_out['price'] + bank_balance, 1)
        reasons = []
        urgency_points = 0.0

        # 1. Diagnoza statusu zdrowia i dostępności
        if player_out['status'] in ['i', 's', 'u']:
            reasons.append("🚨 Niedostępny (kontuzja / zawieszenie)")
            urgency_points += 5.0
        elif player_out['chance_of_playing'] < 75:
            reasons.append(f"⚠️ Ryzyko braku gry ({int(player_out['chance_of_playing'])}% szans)")
            urgency_points += 3.5
        elif player_out['chance_of_playing'] == 75:
            reasons.append("🟡 Lekki uraz (75% szans)")
            urgency_points += 1.5

        # 2. Diagnoza Blank Gameweeka (brak meczu w analizowanym oknie)
        if "BRAK MECZÓW" in str(player_out['next_fixtures']):
            reasons.append("🛑 Blank GW (brak meczu w oknie)")
            urgency_points += 4.5

        # 3. Diagnoza pewności minut w 1. składzie
        if player_out['minutes_reliability'] < 0.65:
            reasons.append(f"🪑 Niska pewność minut ({int(player_out['minutes_reliability']*100)}%)")
            urgency_points += 2.5

        # 4. Diagnoza trudności kalendarza dla formacji
        rel_mult = player_out['def_fixture_mult'] if pos_code in ['GKP', 'DEF'] else player_out['att_fixture_mult']
        if 0 < rel_mult < 0.88:
            reasons.append(f"📉 Ciężki terminarz (mnożnik x{rel_mult:.2f})")
            urgency_points += (0.95 - rel_mult) * 12.0

        # 5. Diagnoza luki punktowej względem czołówki na tej pozycji
        benchmark_gap = max(0.0, pos_benchmarks.get(pos_code, 4.0) - player_out['custom_score'])
        if benchmark_gap > 1.0:
            reasons.append(f"❄️ Niska prognoza ({player_out['custom_score']:.2f} pkt/m)")
            urgency_points += benchmark_gap * 0.8

        # Premia do pilności, jeśli piłkarz jest w wyjściowej 11-stce (bardziej boli niż na ławce)
        if player_out['position_x'] <= 11:
            urgency_points += 1.0

        if not reasons:
            reasons.append("📊 Możliwy upgrade punktowy na pozycji")

        # Szukamy najlepszego zamiennika na rynku w budżecie
        market = all_active_players[
            (all_active_players['position'] == pos_code) &
            (~all_active_players['id'].isin(my_player_ids)) &
            (all_active_players['price'] <= max_budget) &
            (all_active_players['status'] == 'a') &
            (all_active_players['chance_of_playing'] == 100.0)
        ].copy()

        market = market[market['club'].apply(lambda c: True if c == out_club else club_counts.get(c, 0) < 3)]
        if market.empty:
            continue

        best_in = market.sort_values(by='custom_score', ascending=False).iloc[0]
        gain_per_gw = round(best_in['custom_score'] - player_out['custom_score'], 2)
        total_window_gain = round(gain_per_gw * lookahead_gws, 2)

        # Uwzględniamy tylko ruchy dające realny zysk (> 0.4 pkt/mecz lub krytyczny alarm zdrowotny)
        if gain_per_gw >= 0.4 or urgency_points >= 4.0:
            priority_score = round(urgency_points + (gain_per_gw * 1.4), 2)
            cost_diff = round(best_in['price'] - player_out['price'], 1)
            priority_moves.append({
                'out': player_out,
                'in': best_in,
                'gain': gain_per_gw,
                'total_gain': total_window_gain,
                'rem_bank': round(bank_balance - cost_diff, 1),
                'reasons': reasons,
                'urgency_points': round(urgency_points, 1),
                'priority_score': priority_score
            })

    # Sortujemy od najbardziej palącego problemu w całym składzie
    priority_moves.sort(key=lambda x: x['priority_score'], reverse=True)

    # Szukamy najlepszej kombinacji PODWÓJNEGO TRANSFERU (2 ruchy naraz w ramach budżetu i limitu klubów)
    best_double_combo = None
    best_double_gain = 0.0
    top_pool = priority_moves[:7]
    for i in range(len(top_pool)):
        for j in range(i + 1, len(top_pool)):
            m1, m2 = top_pool[i], top_pool[j]
            if m1['out']['id'] == m2['out']['id'] or m1['in']['id'] == m2['in']['id']:
                continue
            combined_cost_diff = round((m1['in']['price'] - m1['out']['price']) + (m2['in']['price'] - m2['out']['price']), 1)
            if combined_cost_diff > bank_balance + 1e-6:
                continue

            # Weryfikacja limitu max. 3 graczy z jednego klubu po obu zmianach jednocześnie
            sim_clubs = dict(club_counts)
            sim_clubs[m1['out']['club']] = sim_clubs.get(m1['out']['club'], 0) - 1
            sim_clubs[m2['out']['club']] = sim_clubs.get(m2['out']['club'], 0) - 1
            sim_clubs[m1['in']['club']] = sim_clubs.get(m1['in']['club'], 0) + 1
            sim_clubs[m2['in']['club']] = sim_clubs.get(m2['in']['club'], 0) + 1
            if any(cnt > 3 for cnt in sim_clubs.values()):
                continue

            combo_gain = round(m1['gain'] + m2['gain'], 2)
            if combo_gain > best_double_gain:
                best_double_gain = combo_gain
                best_double_combo = {
                    'm1': m1,
                    'm2': m2,
                    'gain_per_gw': combo_gain,
                    'total_gain': round(combo_gain * lookahead_gws, 2),
                    'rem_bank': round(bank_balance - combined_cost_diff, 1)
                }

    return priority_moves[:5], best_double_combo

def get_all_15_replacements(my_squad, all_active_players, bank_balance, top_n=3, ignore_budget=False):
    """
    Dla KAŻDEGO z 15 zawodników w składzie generuje listę TOP N (domyślnie 3)
    najlepszych zamienników z rynku w ramach dostępnego budżetu (lub bez limitu ceny,
    gdy ignore_budget=True) oraz limitu 3 graczy na klub.
    """
    my_player_ids = set(my_squad['id'].tolist())
    club_counts = my_squad['club'].value_counts().to_dict()
    
    all_replacements = []
    for _, player_out in my_squad.iterrows():
        pos_code = player_out['position']
        max_budget = round(player_out['price'] + bank_balance, 1)
        out_club = player_out['club']
        
        market = all_active_players[
            (all_active_players['position'] == pos_code) &
            (~all_active_players['id'].isin(my_player_ids)) &
            (all_active_players['status'] == 'a') &
            (all_active_players['chance_of_playing'] == 100.0)
        ].copy()

        if not ignore_budget:
            market = market[market['price'] <= max_budget]
        
        market = market[market['club'].apply(lambda c: True if c == out_club else club_counts.get(c, 0) < 3)]
        top_candidates = market.sort_values(by='custom_score', ascending=False).head(top_n)
        
        candidates_list = []
        for _, cand in top_candidates.iterrows():
            gain = round(cand['custom_score'] - player_out['custom_score'], 2)
            cost_diff = round(cand['price'] - player_out['price'], 1)
            candidates_list.append({
                'in': cand,
                'gain': gain,
                'rem_bank': round(bank_balance - cost_diff, 1)
            })
            
        all_replacements.append({
            'out': player_out,
            'max_budget': max_budget,
            'candidates': candidates_list
        })
        
    return all_replacements

@st.cache_data(ttl=120, show_spinner=False)
def solve_optimal_squad(players_df, budget=100.0, gw_live_df=None):
    """
    Cachowany dwuetapowy hybrydowy optymalizator 15-osobowego składu:
    Dzięki @st.cache_data przelicza się tylko przy zmianie kolejki, budżetu lub wag modelu,
    oszczędzając ~80% czasu CPU przy zwykłym przeglądaniu zakładek.
    """
    df = attach_live_stats(players_df, gw_live_df, cols=('live_points', 'live_minutes', 'live_bonus'))

    # Hybrydowy cel optymalizacji: faktyczne punkty dla tych co już zagrali, prognoza dla reszty
    df['opt_score'] = np.where(
        df['live_minutes'] > 0,
        df['live_points'].astype(float),
        df['custom_score'].astype(float)
    )
    df['opt_value_ratio'] = np.round(df['opt_score'] / df['price'], 2)

    valid = df[
        (df['opt_score'] > 0) &
        (
            (df['live_minutes'] > 0) |
            ((df['status'] == 'a') & (df['chance_of_playing'] == 100.0))
        )
    ].copy()

    if valid.empty:
        return None, 0.0, 0.0

    # Pule kandydatów do wyjściowej 11-stki (najwyższy wynik hybrydowy + najlepsza opłacalność)
    pools = {}
    for pos, top_k in [('GKP', 12), ('DEF', 26), ('MID', 30), ('FWD', 20)]:
        pos_df = valid[valid['position'] == pos]
        top_pts = pos_df.sort_values(by='opt_score', ascending=False).head(top_k)
        top_val = pos_df.sort_values(by='opt_value_ratio', ascending=False).head(12)
        pools[pos] = pd.concat([top_pts, top_val]).drop_duplicates(subset=['id']).to_dict('records')

    # Pule kandydatów na ławkę dla każdej pozycji (posortowane od najwyższego wyniku hybrydowego)
    bench_quality_pools = {
        pos: valid[valid['position'] == pos].sort_values(by=['opt_score', 'price'], ascending=[False, True]).head(25).to_dict('records')
        for pos in ['GKP', 'DEF', 'MID', 'FWD']
    }

    # Najtańsi dostępni gracze na każdą pozycję (do wyliczenia minimalnej rezerwy na 4 miejsca na ławce)
    min_pos_cost = {
        pos: float(valid[valid['position'] == pos]['price'].min()) if not valid[valid['position'] == pos].empty else 4.5
        for pos in ['GKP', 'DEF', 'MID', 'FWD']
    }

    legal_formations = [
        (3, 4, 3), (3, 5, 2), (4, 4, 2), (4, 3, 3), (4, 5, 1), (5, 3, 2), (5, 4, 1)
    ]

    best_xi_score = -1.0
    best_bench_score = -1.0
    best_squad_rows = None
    best_total_cost = 0.0

    for n_def, n_mid, n_fwd in legal_formations:
        bench_def_need = 5 - n_def
        bench_mid_need = 5 - n_mid
        bench_fwd_need = 3 - n_fwd

        min_bench_reserve = round(
            min_pos_cost['GKP'] +
            bench_def_need * min_pos_cost['DEF'] +
            bench_mid_need * min_pos_cost['MID'] +
            bench_fwd_need * min_pos_cost['FWD'],
            1
        )
        max_xi_budget = round(budget - min_bench_reserve, 1)
        if max_xi_budget <= 44.0:
            continue

        for price_penalty in [0.0, 0.05, 0.12, 0.20, 0.28, 0.36, 0.45, 0.58, 0.72]:
            used_ids = set()
            club_counts = {}
            starters = []
            starters_cost = 0.0
            starter_reqs = [('GKP', 1), ('DEF', n_def), ('MID', n_mid), ('FWD', n_fwd)]
            possible_starters = True

            # ETAP 1A: Dobór wyjściowej 11-stki pod maksymalizację wyniku hybrydowego
            for pos, cnt in starter_reqs:
                cands = sorted(
                    pools[pos],
                    key=lambda x: x['opt_score'] - (price_penalty * x['price']),
                    reverse=True
                )
                added = 0
                for p in cands:
                    if added >= cnt:
                        break
                    if p['id'] in used_ids or club_counts.get(p['club'], 0) >= 3:
                        continue
                    slots_left_after = 11 - (len(starters) + 1)
                    if starters_cost + p['price'] + (slots_left_after * 4.0) <= max_xi_budget + 1e-6:
                        used_ids.add(p['id'])
                        club_counts[p['club']] = club_counts.get(p['club'], 0) + 1
                        starters.append(p)
                        starters_cost = round(starters_cost + p['price'], 1)
                        added += 1
                if added < cnt:
                    possible_starters = False
                    break

            if not possible_starters or len(starters) != 11:
                continue

            # ETAP 1B: Lokalna optymalizacja (upgrade każdego z 11 graczy za wolny budżet XI)
            improved_xi = True
            while improved_xi:
                improved_xi = False
                free_xi_cash = round(max_xi_budget - starters_cost, 1)
                if free_xi_cash < 0.1:
                    break
                best_swap = None
                best_gain = 0.001
                for idx, curr_p in enumerate(starters):
                    max_p_price = round(curr_p['price'] + free_xi_cash, 1)
                    for cand in pools[curr_p['position']]:
                        if cand['id'] in used_ids or cand['price'] > max_p_price:
                            continue
                        if cand['club'] != curr_p['club'] and club_counts.get(cand['club'], 0) >= 3:
                            continue
                        gain = cand['opt_score'] - curr_p['opt_score']
                        if gain > best_gain:
                            best_gain = gain
                            best_swap = (idx, cand)
                if best_swap is not None:
                    idx, new_p = best_swap
                    old_p = starters[idx]
                    used_ids.remove(old_p['id'])
                    club_counts[old_p['club']] -= 1
                    used_ids.add(new_p['id'])
                    club_counts[new_p['club']] = club_counts.get(new_p['club'], 0) + 1
                    starters[idx] = new_p
                    starters_cost = round(starters_cost - old_p['price'] + new_p['price'], 1)
                    improved_xi = True

            # ETAP 2: Z pozostałego budżetu układamy JAK NAJMOCNIEJSZĄ 4-osobową ławkę rezerwowych!
            rem_bench_budget = round(budget - starters_cost, 1)
            bench_slots = (
                [('GKP', min_pos_cost['GKP'])] * 1 +
                [('DEF', min_pos_cost['DEF'])] * bench_def_need +
                [('MID', min_pos_cost['MID'])] * bench_mid_need +
                [('FWD', min_pos_cost['FWD'])] * bench_fwd_need
            )

            bench_players = []
            bench_cost = 0.0
            possible_bench = True

            for slot_idx, (b_pos, _) in enumerate(bench_slots):
                future_min_reserve = sum(cost for _, cost in bench_slots[slot_idx + 1:])
                max_for_this_slot = round(rem_bench_budget - bench_cost - future_min_reserve, 1)

                chosen_sub = None
                for cand in bench_quality_pools[b_pos]:
                    if cand['id'] in used_ids or cand['price'] > max_for_this_slot + 1e-6:
                        continue
                    if club_counts.get(cand['club'], 0) >= 3:
                        continue
                    chosen_sub = cand
                    break

                if chosen_sub is None:
                    fallback_cands = valid[valid['position'] == b_pos].sort_values(by=['price', 'opt_score'], ascending=[True, False]).to_dict('records')
                    for cand in fallback_cands:
                        if cand['id'] in used_ids or cand['price'] > max_for_this_slot + 1e-6:
                            continue
                        if club_counts.get(cand['club'], 0) >= 3:
                            continue
                        chosen_sub = cand
                        break

                if chosen_sub is None:
                    possible_bench = False
                    break

                used_ids.add(chosen_sub['id'])
                club_counts[chosen_sub['club']] = club_counts.get(chosen_sub['club'], 0) + 1
                bench_players.append(chosen_sub)
                bench_cost = round(bench_cost + chosen_sub['price'], 1)

            if not possible_bench or len(bench_players) != 4:
                continue

            # Automatyczny wybór Kapitana (C) i Wicekapitana (VC) po wyniku hybrydowym
            starters_sorted_cap = sorted(starters, key=lambda x: x['opt_score'], reverse=True)
            cap_id = starters_sorted_cap[0]['id']
            vc_id = starters_sorted_cap[1]['id']

            total_xi_opt = round(sum(p['opt_score'] for p in starters) + starters_sorted_cap[0]['opt_score'], 2)
            total_bench_opt = round(sum(p['opt_score'] for p in bench_players), 2)

            if (total_xi_opt > best_xi_score) or (total_xi_opt == best_xi_score and total_bench_opt > best_bench_score):
                best_xi_score = total_xi_opt
                best_bench_score = total_bench_opt
                best_total_cost = round(starters_cost + bench_cost, 1)

                pos_order = {'GKP': 1, 'DEF': 2, 'MID': 3, 'FWD': 4}
                starters_ordered = sorted(starters, key=lambda x: pos_order[x['position']])
                bench_ordered = sorted(bench_players, key=lambda x: (0 if x['position'] == 'GKP' else 1, -x['opt_score']))

                combined_rows = []
                for i, p in enumerate(starters_ordered, start=1):
                    row = dict(p)
                    row['position_x'] = i
                    row['is_captain'] = (p['id'] == cap_id)
                    row['is_vice_captain'] = (p['id'] == vc_id)
                    row['multiplier'] = 2 if p['id'] == cap_id else 1
                    row['curr_gw_pred'] = round(p['custom_score'], 2)
                    row['effective_curr_pred'] = round(p['custom_score'] * row['multiplier'], 2)
                    row['effective_opt_score'] = round(p['opt_score'] * row['multiplier'], 2)
                    row['rola'] = "1. Skład (C)" if row['is_captain'] else ("1. Skład (VC)" if row['is_vice_captain'] else "1. Skład")
                    combined_rows.append(row)

                for i, p in enumerate(bench_ordered, start=12):
                    row = dict(p)
                    row['position_x'] = i
                    row['is_captain'] = False
                    row['is_vice_captain'] = False
                    row['multiplier'] = 0
                    row['curr_gw_pred'] = round(p['custom_score'], 2)
                    row['effective_curr_pred'] = 0.0
                    row['effective_opt_score'] = 0.0
                    row['rola'] = "Ławka"
                    combined_rows.append(row)

                best_squad_rows = pd.DataFrame(combined_rows)

    return best_squad_rows, best_xi_score, best_total_cost

# =====================================================================
# INTERFEJS UŻYTKOWNIKA (STREAMLIT UI)
# =====================================================================

def main():
    # --- ŁADOWANIE PODSTAWOWYCH DANYCH PRZED RENDEROWANIEM SIDEBARA ---
    raw_data = fetch_fpl_data()
    fixtures_data = fetch_fixtures()
    if not raw_data or not fixtures_data:
        st.stop()

    current_gw = get_current_gameweek(raw_data)
    default_next_gw = current_gw + 1 if current_gw < 38 else 38

    # --- PANEL BOCZNY (KONFIGURACJA MODELU) ---
    with st.sidebar:
        st.header("⚙️ Ustawienia Asystenta")

        # Odczyt Team ID z parametrów URL (?team_id=...), aby przetrwało odświeżanie i zakładki przeglądarki
        default_tid = 223032
        if "team_id" in st.query_params:
            try:
                default_tid = int(st.query_params["team_id"])
            except ValueError:
                default_tid = 223032

        if "saved_teams" not in st.session_state:
            st.session_state["saved_teams"] = {}
            default_presets = [223032, 7692222, 707260]
            if default_tid not in default_presets:
                default_presets.append(default_tid)
            for preset_id in default_presets:
                t_name, m_name = fetch_manager_info(preset_id)
                label = f"{t_name} ({m_name})" if t_name else f"Drużyna #{preset_id}"
                st.session_state["saved_teams"][preset_id] = label

        # Synchronizacja z localStorage przeglądarki (przywraca zapamiętane Team ID po ponownym otwarciu karty)
        render_html_block(
            """
            <script>
            (function() {
                try {
                    const urlParams = new URLSearchParams(window.parent.location.search);
                    const storedId = window.parent.localStorage.getItem('fpl_py_last_team_id');
                    if (!urlParams.has('team_id') && storedId && storedId !== '223032') {
                        urlParams.set('team_id', storedId);
                        window.parent.location.search = urlParams.toString();
                    }
                } catch (e) {}
            })();
            </script>
            """,
            height=0
        )

        # Szybki przełącznik zapisanych składów
        saved_ids = list(st.session_state["saved_teams"].keys())
        if default_tid not in saved_ids:
            saved_ids.append(default_tid)
            st.session_state["saved_teams"][default_tid] = f"Drużyna #{default_tid}"

        selected_preset_id = st.selectbox(
            "👥 Wybierz drużynę",
            options=saved_ids,
            index=saved_ids.index(default_tid),
            format_func=lambda tid: st.session_state['saved_teams'].get(tid, f"Drużyna #{tid}")
        )
        team_id = int(selected_preset_id)

        # Zapisujemy wybrane Team ID w URL oraz localStorage przeglądarki
        if str(st.query_params.get("team_id", "")) != str(team_id):
            st.query_params["team_id"] = str(team_id)

        render_html_block(
            f"""
            <script>
            try {{
                window.parent.localStorage.setItem('fpl_py_last_team_id', '{team_id}');
            }} catch (e) {{}}
            </script>
            """,
            height=0
        )

        # Automatyczne pobranie nazwy drużyny i menedżera
        mgr_team_name, mgr_person_name = fetch_manager_info(team_id)
        if mgr_team_name:
            curr_label = st.session_state["saved_teams"].get(team_id, "")
            if curr_label.startswith("Drużyna #") or curr_label == "Domyślny Skład":
                st.session_state["saved_teams"][team_id] = f"{mgr_team_name} ({mgr_person_name})"

        with st.expander("➕ Dodaj inną drużynę (ID)", expanded=False):
            new_team_id = st.number_input("Team ID drużyny z FPL", min_value=1, value=100000, step=1, key="add_other_tid")
            if st.button("Zapisz i przełącz na tę drużynę", width="stretch"):
                f_team, f_mgr = fetch_manager_info(int(new_team_id))
                if f_team:
                    st.session_state["saved_teams"][int(new_team_id)] = f"{f_team} ({f_mgr})"
                    st.query_params["team_id"] = str(int(new_team_id))
                    st.rerun()
                else:
                    st.error("Nie znaleziono drużyny o podanym ID.")

        st.caption(f"🔗 Bezpośredni link dla tej drużyny: `?team_id={team_id}`")
        
        st.divider()
        st.subheader("📅 Zakres Prognozy (Do porównań)")
        start_gw = st.number_input(
            "Kolejka startowa (GW)", 
            min_value=1, 
            max_value=38, 
            value=default_next_gw, 
            step=1,
            help="Ustaw np. 16 i horyzont 1, aby porównać 1:1 z Fantasy Football Pundit na GW16."
        )
        lookahead_gws = st.slider("Horyzont analizy (liczba kolejek)", min_value=1, max_value=5, value=1)
        
        end_gw = min(38, start_gw + lookahead_gws - 1)
        gw_range_label = f"GW{start_gw}" if lookahead_gws == 1 else f"GW{start_gw}–GW{end_gw}"
        st.info(f"Aktywne okno prognozy: **{gw_range_label}**")
        
        st.divider()
        st.subheader("🎛️ Wagi Twojego Wzoru")
        st.caption("Dostosuj na żywo, co jest najważniejsze w prognozie:")
        form_window = st.slider("Okno formy klubów (ostatnie N meczów)", 2, 8, 3, 1)
        w_xgi = st.slider("Waga statystyk xGI / 90 min", 2.0, 12.0, 6.0, 0.5)
        w_form = st.slider("Waga aktualnej formy", 0.0, 1.5, 0.55, 0.05)
        w_fixture = st.slider("Wpływ trudności rywali", 0.1, 0.9, 0.65, 0.05)
        
        st.divider()
        st.subheader("🔄 Odświeżanie na żywo")
        auto_refresh = st.toggle("Auto-odświeżanie (co 5 min)", value=True)
        last_update_str = time.strftime("%H:%M:%S")
        st.caption(f"Ostatnia aktualizacja danych: **{last_update_str}**")
        
        if auto_refresh:
            # Widoczny na żywo zegar odliczający co sekundę do kolejnego przeładowania strony
            render_html_block(
                """
                <div style="background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(255, 255, 255, 0.15);
                            border-radius: 10px; padding: 10px 12px; font-family: Inter, sans-serif; color: #f8f9fa; margin: 4px 0 8px 0;">
                    <div style="display: flex; justify-content: space-between; align-items: center; font-size: 13px;">
                        <span style="color: #adb5bd;">⏱️ Odświeżenie za:</span>
                        <span id="fpl-countdown" style="font-weight: 800; font-size: 15px; color: #00ff87;">05:00</span>
                    </div>
                    <div style="background: rgba(255,255,255,0.12); border-radius: 999px; height: 6px; width: 100%; margin-top: 8px; overflow: hidden;">
                        <div id="fpl-progress" style="background: #00ff87; height: 100%; width: 100%; transition: width 0.5s linear;"></div>
                    </div>
                </div>
                <script>
                (function() {
                    const totalSeconds = 300;
                    let remaining = totalSeconds;
                    const timerEl = document.getElementById('fpl-countdown');
                    const barEl = document.getElementById('fpl-progress');

                    const interval = setInterval(function() {
                        remaining--;
                        if (remaining <= 0) {
                            clearInterval(interval);
                            timerEl.textContent = "Odświeżanie...";
                            barEl.style.width = "0%";
                            window.parent.location.reload();
                            return;
                        }
                        const mins = String(Math.floor(remaining / 60)).padStart(2, '0');
                        const secs = String(remaining % 60).padStart(2, '0');
                        timerEl.textContent = mins + ":" + secs;
                        barEl.style.width = ((remaining / totalSeconds) * 100) + "%";

                        // Ostrzeżenie wizualne w ostatnich 15 sekundach przed odświeżeniem
                        if (remaining <= 15) {
                            timerEl.style.color = "#ff9f1c";
                            barEl.style.background = "#ff9f1c";
                        }
                    }, 1000);
                })();
                </script>
                """,
                height=68
            )
        else:
            st.caption("⏸️ Auto-odświeżanie wstrzymane — strona nie przeładuje się sama.")

        if st.button("⚡ Wymuś pobranie danych TERAZ", width="stretch", type="primary"):
            st.cache_data.clear()
            st.rerun()

    # --- PRZETWARZANIE DANYCH Z WYKORZYSTANIEM WSPÓLNEGO CACHE'U MODELU ---
    live_df = fetch_live_gameweek_points(current_gw)
    teams_df = pd.DataFrame(raw_data['teams'])

    fixture_analysis_df, all_analyzed_players = get_cached_window_model(
        raw_data, fixtures_data, start_gw, lookahead_gws, form_window, current_gw, live_df, w_xgi, w_form, w_fixture
    )

    if start_gw == current_gw and lookahead_gws == 1:
        curr_gw_analyzed = all_analyzed_players
    else:
        _, curr_gw_analyzed = get_cached_window_model(
            raw_data, fixtures_data, current_gw, 1, form_window, current_gw, live_df, w_xgi, w_form, w_fixture
        )

    min_required_minutes = max(180, current_gw * 55)
    active_players = all_analyzed_players[all_analyzed_players['minutes'] >= min_required_minutes].copy()
    active_players['total_window_pts'] = (active_players['custom_score'] * lookahead_gws).round(2)

    my_squad, bank, transfer_cost = fetch_my_team(team_id, current_gw, all_analyzed_players, curr_gw_analyzed, live_df)

    # Wyliczamy Skład Idealny dla obecnej kolejki (current_gw) pod wskaźnik udziału w wyniku maksymalnym
    curr_ideal_squad_df, curr_ideal_max_pts, _ = solve_optimal_squad(curr_gw_analyzed, budget=100.0, gw_live_df=live_df)

    # --- NAGŁÓWEK GŁÓWNY ---
    st.title("⚽ FPL_py — Twój Osobisty Asystent")
    st.markdown(f"Śledzenie na żywo: **GW{current_gw}** | Aktywna prognoza: **{gw_range_label}** ({lookahead_gws} kol.)")

    # Dedykowany, wyraźny licznik: Przewidywane vs Rzeczywiste na żywo (Baner + Metryki)
    if my_squad is not None:
        starters_df = my_squad[my_squad['position_x'] <= 11]
        live_starters_pts = int(starters_df['effective_live_pts'].sum())
        net_live_pts = live_starters_pts - transfer_cost
        pred_starters_pts = round(starters_df['effective_curr_pred'].sum(), 1)
        
        # Prognoza tylko dla tych, którzy już zagrali vs ci, którzy jeszcze nie weszli
        played_mask = starters_df['live_minutes'] > 0
        pred_played_pts = round(starters_df[played_mask]['effective_curr_pred'].sum(), 1)
        pred_remaining_pts = round(starters_df[~played_mask]['effective_curr_pred'].sum(), 1)
        
        diff_total = round(net_live_pts - pred_starters_pts, 1)
        diff_played = round(net_live_pts - pred_played_pts, 1)
        completion_pct = min(max(net_live_pts / pred_starters_pts, 0.0), 1.0) if pred_starters_pts > 0 else 0.0
        pct_number = int(round((net_live_pts / pred_starters_pts) * 100)) if pred_starters_pts > 0 else 0

        # Hybrydowy wynik Twojego składu (LIVE dla tych co już zagrali + prognoza dla tych przed meczem)
        gw_started_any = bool(live_df is not None and not live_df.empty and (live_df['live_minutes'] > 0).any())
        my_hybrid_pts = round(
            float(np.where(starters_df['live_minutes'] > 0, starters_df['effective_live_pts'], starters_df['effective_curr_pred']).sum()),
            1
        )
        max_share_pct = round((my_hybrid_pts / curr_ideal_max_pts) * 100, 1) if curr_ideal_max_pts > 0 else 0.0
        max_metric_title = f"Wynik vs Max (GW{current_gw})" if gw_started_any else f"Potencjał vs Max (GW{current_gw})"
        max_sub_label = f"Max (100%): <b>{curr_ideal_max_pts:.1f} pkt</b>" if gw_started_any else f"Prog. High Score: <b>{curr_ideal_max_pts:.1f} pkt</b>"
        max_help_text = (
            "Jaki procent maksymalnego możliwego wyniku w tej kolejce (Skład Idealny £100m = 100%) stanowi Twój obecny dorobek hybrydowy (zdobyte punkty + prognoza pozostałych graczy)."
            if gw_started_any else
            "Jaki procent prognozowanego High Score tej kolejki (Skład Idealny £100m = 100%) stanowi przewidywany wynik Twojej wyjściowej 11-stki."
        )
        
        bench_pts = int(my_squad[my_squad['position_x'] > 11]['live_points'].sum())
        played_count = int(played_mask.sum())
        hit_label = f" (po odjęciu -{transfer_cost} pkt za transfery)" if transfer_cost > 0 else ""

        # Wyrazisty wizualny baner licznika na samej górze strony głównej
        banner_html = (
            f'<div style="background: linear-gradient(135deg, #37003c 0%, #1e1e2f 60%, #0d4b26 100%); '
            f'border: 2px solid #00ff87; border-radius: 16px; padding: 18px 22px; margin: 12px 0 18px 0; '
            f'box-shadow: 0 8px 24px rgba(0,0,0,0.35); color: #ffffff; font-family: Inter, sans-serif;">'
            f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">'
            f'<div>'
            f'<div style="font-size: 12px; text-transform: uppercase; letter-spacing: 1.2px; color: #00ff87; font-weight: 700;">'
            f'⏱️ LICZNIK KOLEJKI GW{current_gw} — NA ŻYWO VS PROGNOZA</div>'
            f'<div style="font-size: 28px; font-weight: 800; margin-top: 4px;">'
            f'<span style="color: #00ff87;">{net_live_pts} pkt</span> '
            f'<span style="font-size: 16px; font-weight: 500; color: #ced4da;">rzeczywiste</span>'
            f' &nbsp;|&nbsp; '
            f'<span style="color: #ffffff;">{pred_starters_pts} pkt</span> '
            f'<span style="font-size: 16px; font-weight: 500; color: #ced4da;">przewidywane</span>'
            f'</div>'
            f'<div style="font-size: 13px; color: #e9ecef; margin-top: 4px;">'
            f'Bilans grających ({played_count}/11): <b>{diff_played:+.1f} pkt</b> (prognoza grających: {pred_played_pts} pkt) &bull; '
            f'Pozostało w grze: <b>~{pred_remaining_pts} prog. pkt</b> &bull; Ławka: <b>{bench_pts} pkt</b> &bull; Bank: <b>£{bank:.1f}m</b>{hit_label}'
            f'</div>'
            f'</div>'
            f'<div style="display: flex; gap: 10px; flex-wrap: wrap;">'
            f'<div style="text-align: right; background: rgba(0,0,0,0.35); padding: 10px 16px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.15);">'
            f'<div style="font-size: 11px; color: #adb5bd; text-transform: uppercase; font-weight: 700;">{max_metric_title}</div>'
            f'<div style="font-size: 26px; font-weight: 800; color: #02efff;">{max_share_pct}%</div>'
            f'<div style="font-size: 12px; color: #dee2e6;">{max_sub_label}</div>'
            f'</div>'
            f'<div style="text-align: right; background: rgba(0,0,0,0.35); padding: 10px 16px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.15);">'
            f'<div style="font-size: 11px; color: #adb5bd; text-transform: uppercase; font-weight: 700;">Realizacja planu GW{current_gw}</div>'
            f'<div style="font-size: 26px; font-weight: 800; color: #00ff87;">{pct_number}%</div>'
            f'<div style="font-size: 12px; color: #dee2e6;">Bilans: <b>{diff_total:+.1f} pkt</b></div>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'<div style="background: rgba(255,255,255,0.15); border-radius: 999px; height: 10px; width: 100%; margin-top: 14px; overflow: hidden;">'
            f'<div style="background: linear-gradient(90deg, #00ff87, #02efff); height: 100%; width: {int(completion_pct * 100)}%; border-radius: 999px;"></div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(banner_html, unsafe_allow_html=True)

        # Klasyczne 5 kafelków metryk
        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
        kpi1.metric(
            label=f"⚡ Punkty LIVE (GW{current_gw})",
            value=f"{net_live_pts} pkt",
            delta=f"{diff_total:+.1f} pkt vs prognoza ({pred_starters_pts})",
            help="Suma punktów pierwszego składu (z kapitanem) po odjęciu ewentualnych punktów za nadprogramowe transfery."
        )
        kpi2.metric(
            label=f"🎯 Prognoza na GW{current_gw}",
            value=f"{pred_starters_pts} pkt",
            delta=f"Zagrali: {pred_played_pts} | Do gry: {pred_remaining_pts}",
            delta_color="off",
            help="Rozbicie prognozy pierwszego składu na zawodników, którzy już zagrali w tej kolejce, oraz tych przed meczem."
        )
        kpi3.metric(
            label=f"🏆 {max_metric_title}",
            value=f"{max_share_pct}%",
            delta=f"Twój: {my_hybrid_pts:.1f} / Max: {curr_ideal_max_pts:.1f} pkt",
            help=max_help_text
        )
        kpi4.metric(
            label="🪑 Punkty na ławce",
            value=f"{bench_pts} pkt",
            delta=f"Zagrali w 1. składzie: {played_count}/11",
            delta_color="off"
        )
        squad_value = round(float(my_squad['price'].sum()), 1)
        kpi5.metric(
            label="💰 Budżet w banku",
            value=f"£{bank:.1f}m",
            delta=f"Wartość składu: £{squad_value:.1f}m",
            delta_color="off",
            help="Wolne środki dostępne w banku na transfery oraz łączna rynkowa wartość Twoich 15 zawodników."
        )

    # --- ZAKŁADKI APLIKACJI ---
    tab1, tab2, tab_match, tab3, tab4, tab5, tab6, tab7, tab_league = st.tabs([
        "👕 Twój Skład",
        "🏆 Skład Idealny",
        "🏟️ Centrum Meczowe",
        "🔄 Rekomendacje Transferowe",
        "🎯 Zastępstwa 1:1",
        "📊 Ranking Rynku",
        "🛡️ Siła Drużyn i Terminarz",
        "⚡ Weryfikacja Ligi",
        "🏅 Analiza Mini-Ligi"
    ])

    # ZAKŁADKA 1: TWÓJ OBECNY SKŁAD (WIZUALIZACJA BOISKA + KAPITAN + TABELA)
    with tab1:
        if my_squad is not None:
            st.subheader(f"👕 Twój Skład na GW{current_gw} (Podgląd na żywo)")
            render_fpl_pitch_view(my_squad, current_gw, is_ideal_view=False)

            st.divider()

            # 2. Dedykowany Asystent Kapitana (C) z Twojego składu (ZAWSZE na pojedynczą kolejkę start_gw!)
            st.subheader(f"👑 Asystent Kapitana (C) — Najlepszy wybór z Twojego składu na GW{start_gw}")
            st.caption(
                f"Wybór kapitana dotyczy wyłącznie jednego meczu w kolejce GW{start_gw} (opaskę możesz zmieniać co tydzień). "
                "Oceniamy sufit punktowy na to konkretne spotkanie: rzuty karne, xG/90, formę oraz słabość obrony tego rywala."
            )

            # Pobieramy dane strictly dla pojedynczej kolejki start_gw (niezależnie od horyzontu transferowego!)
            if lookahead_gws == 1:
                single_gw_cap_df = all_analyzed_players
            else:
                _, single_gw_cap_df = get_cached_window_model(
                    raw_data, fixtures_data, start_gw, 1, form_window, current_gw, live_df, w_xgi, w_form, w_fixture
                )

            cap_single_cols = single_gw_cap_df[[
                'id', 'custom_score', 'captain_ceiling', 'att_fixture_mult', 'next_fixtures'
            ]].rename(columns={
                'custom_score': 'cap_gw_score',
                'captain_ceiling': 'cap_gw_ceiling',
                'att_fixture_mult': 'cap_gw_att_mult',
                'next_fixtures': 'cap_gw_fixture'
            })
            my_squad_cap = pd.merge(
                my_squad.drop(columns=['cap_gw_score', 'cap_gw_ceiling', 'cap_gw_att_mult', 'cap_gw_fixture'], errors='ignore'),
                cap_single_cols,
                on='id',
                how='left'
            )

            def build_captain_reasons(cand_row):
                reasons = []
                opp_txt = cand_row.get('cap_gw_fixture', cand_row['next_fixtures'])
                att_m = cand_row.get('cap_gw_att_mult', cand_row['att_fixture_mult'])

                # 1. Stałe fragmenty gry
                if cand_row.get('penalties_order', 99) == 1:
                    reasons.append("🎯 Główny wykonawca **rzutów karnych** w drużynie")
                elif cand_row.get('penalties_order', 99) == 2:
                    reasons.append("🎯 Drugi w kolejce do **rzutów karnych**")
                if cand_row.get('corners_and_indirect_freekicks_order', 99) == 1 or cand_row.get('direct_freekicks_order', 99) == 1:
                    reasons.append("📐 Wykonuje **rzuty rożne / wolne** (szansa na asysty i bonusy)")

                # 2. Jakość okazji strzeleckich / kreacyjnych (xG / xGI na 90 min)
                if cand_row['adj_xG_per_90'] >= 0.55:
                    reasons.append(f"🔥 Elitarne zagrożenie bramkowe (**xG/90: {cand_row['adj_xG_per_90']:.2f}**)")
                elif cand_row['xGI_per_90'] >= 0.50:
                    reasons.append(f"⚡ Wysoki udział przy golach (**xGI/90: {cand_row['xGI_per_90']:.2f}**)")

                # 3. Trudność konkretnego rywala w tej kolejce
                if att_m >= 1.15:
                    reasons.append(f"🆚 Bardzo sprzyjający rywal: **{opp_txt}** (mnożnik ataku **x{att_m:.2f}**)")
                elif att_m >= 1.03:
                    reasons.append(f"🆚 Korzystny rywal: **{opp_txt}** (mnożnik ataku **x{att_m:.2f}**)")

                # 4. Powtarzalność oraz aktualna forma
                cons_pct = int(cand_row.get('consistency_pct', 0))
                if cons_pct >= 60:
                    reasons.append(f"🔁 Wysoka powtarzalność (**{cons_pct}%** ostatnich meczów ze zwrotem ≥5 pkt)")
                if cand_row['form'] >= 6.5:
                    reasons.append(f"📈 Świetna forma w ostatnich kolejkach (**{cand_row['form']:.1f} pkt/m**)")
                if cand_row.get('live_minutes', 0) >= 80 and cand_row.get('live_points', 0) >= 7:
                    reasons.append(f"⭐ Mocny ostatni występ (**{int(cand_row['live_points'])} pkt** w {int(cand_row['live_minutes'])} min)")
                elif cand_row['minutes_reliability'] >= 0.92:
                    reasons.append("⏱️ Pewniak do gry w pełnym wymiarze czasowym")

                if not reasons:
                    reasons.append(f"⚖️ Najlepszy bilans formy i rywala (**{opp_txt}**) w składzie")
                return reasons[:3]
            
            cap_candidates = my_squad_cap[my_squad_cap['cap_gw_score'] > 0].sort_values(by='cap_gw_ceiling', ascending=False).head(3)
            if not cap_candidates.empty:
                cap_cols = st.columns(len(cap_candidates))
                medals = ["🥇 Wybór #1 (Kapitan)", "🥈 Wybór #2 (Wicekapitan)", "🥉 Wybór #3 (Alternatywa)"]
                for idx, (_, cand) in enumerate(cap_candidates.iterrows()):
                    with cap_cols[idx]:
                        with st.container(border=True):
                            pen_badge = " &bull; 🎯 **Karne**" if cand.get('penalties_order', 99) == 1 else ""
                            st.markdown(f"**{medals[idx]}**{pen_badge}")
                            st.markdown(f"### {cand['web_name']} ({cand['club']})")

                            # Ocena słowna potencjału na wielopunktowy występ
                            ceil_val = cand['cap_gw_ceiling']
                            if ceil_val >= 6.5:
                                ceiling_label = f"Bardzo wysoki ({ceil_val:.1f})"
                            elif ceil_val >= 5.2:
                                ceiling_label = f"Wysoki ({ceil_val:.1f})"
                            else:
                                ceiling_label = f"Umiarkowany ({ceil_val:.1f})"

                            play_prob_pct = int(round(cand['minutes_reliability'] * 100))
                            reasons_bullets = "\n".join([f"- {r}" for r in build_captain_reasons(cand)])

                            st.markdown(
                                f"🎯 Prognoza (GW{start_gw}): **`{cand['cap_gw_score']:.2f} pkt`** &rarr; z opaską (2x): **`{cand['cap_gw_score']*2:.1f} pkt`**\n\n"
                                f"🚀 Potencjał na eksplozję punktów: **{ceiling_label}**\n\n"
                                f"⏱️ Pewność gry w 1. składzie: **`{play_prob_pct}%`** | 🔁 Powtarzalność: **`{int(cand.get('consistency_pct', 0))}%`**\n\n"
                                f"🆚 Rywal w GW{start_gw}: **{cand['cap_gw_fixture']}**\n\n"
                                f"**Dlaczego warto rozważyć:**\n{reasons_bullets}"
                            )
            
            st.divider()
            
            # 3. Szczegółowa tabela porównawcza pod boiskiem (domyślnie rozwinięta!)
            st.subheader(f"📊 Weryfikacja modelu: Prognoza na GW{current_gw} vs Punkty na żywo")
            pred_col_label = f"Prognoza ({gw_range_label})" if lookahead_gws == 1 else f"Śr. prognoza ({gw_range_label})"
            display_squad = my_squad[[
                'rola', 'web_name', 'club', 'position', 'curr_gw_fixture', 'live_minutes',
                'consistency_pct', 'curr_gw_pred', 'effective_curr_pred', 'effective_live_pts', 'live_vs_pred_diff',
                'next_fixtures', 'custom_score'
            ]].rename(columns={
                'rola': 'Rola',
                'web_name': 'Piłkarz',
                'club': 'Klub',
                'position': 'Poz.',
                'curr_gw_fixture': f'Mecz GW{current_gw}',
                'live_minutes': f'Min. (GW{current_gw})',
                'consistency_pct': 'Powtarz. (%)',
                'curr_gw_pred': 'Prognoza (1x)',
                'effective_curr_pred': f'Prognoza GW{current_gw} (z C)',
                'effective_live_pts': 'Pkt LIVE',
                'live_vs_pred_diff': 'Różnica (+/-)',
                'next_fixtures': f'Terminarz ({gw_range_label})',
                'custom_score': pred_col_label
            })
            st.dataframe(
                display_squad,
                width="stretch",
                hide_index=True,
                column_config={
                    pred_col_label: st.column_config.ProgressColumn(
                        pred_col_label, format="%.2f", min_value=0, max_value=float(all_analyzed_players['custom_score'].max())
                    )
                }
            )
        else:
            st.warning("Nie udało się pobrać składu. Sprawdź poprawność Team ID w panelu po lewej.")

    # ZAKŁADKA 2: SKŁAD IDEALNY (HIGH SCORE KOLEJKI & PORÓWNANIE DO WYNIKU MAKSYMALNEGO)
    with tab2:
        st.subheader("🏆 Skład Idealny (Optymalizator £100.0m) & Wynik Maksymalny")
        st.info(
            "**Jak działa hybrydowy Skład Idealny?** Przed startem kolejki optymalizator wyznacza **prognozowany High Score** "
            "na podstawie przedmeczowych przewidywań (`xPts`). W trakcie i po zakończeniu meczów model na bieżąco aktualizuje "
            "wyliczenia o realne zdobycze z boiska — pokazując **maksymalny osiągalny wynik w budżecie £100.0m** oraz "
            "jaki jego procent stanowi Twój skład."
        )

        opt_col1, opt_col2 = st.columns([1, 2])
        with opt_col1:
            ideal_gw = st.number_input(
                "Wybierz Gameweek dla Składu Idealnego",
                min_value=1,
                max_value=38,
                value=current_gw,
                step=1,
                key="ideal_gw_selector"
            )
        with opt_col2:
            ideal_budget = st.slider(
                "Budżet Składu Idealnego (£m)",
                min_value=95.0,
                max_value=105.0,
                value=100.0,
                step=0.5,
                help="Standardowy budżet startowy FPL wynosi £100.0m."
            )

        # Używamy cachowanego potoku obliczeniowego (zero zbędnego przeliczania, jeśli kolejka = current_gw!)
        gw_live_ref = live_df if ideal_gw == current_gw else fetch_live_gameweek_points(ideal_gw)
        if ideal_gw == current_gw:
            ideal_players_scored = curr_gw_analyzed
        else:
            _, ideal_players_scored = get_cached_window_model(
                raw_data, fixtures_data, ideal_gw, 1, form_window, current_gw, gw_live_ref, w_xgi, w_form, w_fixture
            )

        if ideal_gw == current_gw and ideal_budget == 100.0 and curr_ideal_squad_df is not None:
            ideal_squad_df, ideal_total_opt, ideal_cost = curr_ideal_squad_df.copy(), curr_ideal_max_pts, round(curr_ideal_squad_df['price'].sum(), 1)
        else:
            ideal_squad_df, ideal_total_opt, ideal_cost = solve_optimal_squad(
                ideal_players_scored, budget=ideal_budget, gw_live_df=gw_live_ref
            )

        if ideal_squad_df is not None:
            ideal_squad_df['effective_live_pts'] = ideal_squad_df['live_points'] * ideal_squad_df['multiplier']
            xi_ideal = ideal_squad_df[ideal_squad_df['position_x'] <= 11]
            bench_ideal = ideal_squad_df[ideal_squad_df['position_x'] > 11]

            ideal_total_pred = round(xi_ideal['effective_curr_pred'].sum(), 2)
            ideal_live_sum = int(xi_ideal['effective_live_pts'].sum())
            ideal_diff_sum = round(ideal_live_sum - ideal_total_pred, 1)

            # --- KARTA PORÓWNANIA Z WYNIKIEM MAKSYMALNYM (HIGH SCORE %) ---
            if my_squad is not None:
                scored_with_live = attach_live_stats(ideal_players_scored, gw_live_ref, cols=('live_points', 'live_minutes'))
                opt_all_map = dict(zip(
                    scored_with_live['id'],
                    np.where(scored_with_live['live_minutes'] > 0, scored_with_live['live_points'].astype(float), scored_with_live['custom_score'].astype(float))
                ))
                my_starters = my_squad[my_squad['position_x'] <= 11].copy()
                my_starters['gw_single_opt'] = my_starters['id'].map(opt_all_map).fillna(0.0)
                my_xi_opt_total = round((my_starters['gw_single_opt'] * my_starters['multiplier']).sum(), 2)

                ideal_gw_started = bool(gw_live_ref is not None and not gw_live_ref.empty and (gw_live_ref['live_minutes'] > 0).any())
                comp_header = (
                    f"🏆 UDZIAŁ W WYNIKU MAKSYMALNYM (HIGH SCORE) — GW{ideal_gw}"
                    if ideal_gw_started else
                    f"🎯 POTENCJAŁ VS PROGNOZOWANY HIGH SCORE — GW{ideal_gw}"
                )
                max_label_txt = "Wynik Maksymalny (100%)" if ideal_gw_started else "Prognozowany High Score (100%)"

                team_rating_pct = round((my_xi_opt_total / ideal_total_opt) * 100, 1) if ideal_total_opt > 0 else 0.0
                pts_gap = round(ideal_total_opt - my_xi_opt_total, 2)

                if team_rating_pct >= 90:
                    rating_grade = "ELITA (Poziom Wildcard / Free Hit)"
                    rating_color = "#00ff87"
                elif team_rating_pct >= 80:
                    rating_grade = "BARDZO MOCNY WYNIK"
                    rating_color = "#02efff"
                elif team_rating_pct >= 70:
                    rating_grade = "SOLIDNY POZIOM"
                    rating_color = "#ffd166"
                else:
                    rating_grade = "DUŻA REZERWA PUNKTOWA"
                    rating_color = "#ff6b6b"

                rating_banner = (
                    f'<div style="background: linear-gradient(135deg, #1b1f3b 0%, #2b193d 55%, #123524 100%); '
                    f'border: 2px solid {rating_color}; border-radius: 16px; padding: 18px 22px; margin: 10px 0 18px 0; '
                    f'box-shadow: 0 8px 24px rgba(0,0,0,0.35); color: #ffffff; font-family: Inter, sans-serif;">'
                    f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">'
                    f'<div>'
                    f'<div style="font-size: 12px; text-transform: uppercase; letter-spacing: 1.2px; color: {rating_color}; font-weight: 700;">'
                    f'{comp_header}</div>'
                    f'<div style="font-size: 32px; font-weight: 900; margin-top: 4px; color: {rating_color};">'
                    f'{team_rating_pct}% <span style="font-size: 16px; font-weight: 700; color: #f8f9fa;">({rating_grade})</span>'
                    f'</div>'
                    f'<div style="font-size: 13px; color: #dee2e6; margin-top: 4px;">'
                    f'Twój skład (GW{ideal_gw}): <b>{my_xi_opt_total:.2f} pkt</b> &nbsp;|&nbsp; '
                    f'{max_label_txt}: <b>{ideal_total_opt:.2f} pkt</b> &nbsp;|&nbsp; '
                    f'Różnica do sufitu: <b>-{pts_gap:.2f} pkt</b>'
                    f'</div>'
                    f'</div>'
                    f'<div style="display: flex; gap: 10px; flex-wrap: wrap;">'
                    f'<div style="text-align: right; background: rgba(0,0,0,0.35); padding: 10px 16px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.15);">'
                    f'<div style="font-size: 11px; color: #adb5bd; text-transform: uppercase; font-weight: 700;">Suma Składu Idealnego</div>'
                    f'<div style="font-size: 16px; font-weight: 800; color: #ffffff;">Max / High Score: {ideal_total_opt:.2f} pkt</div>'
                    f'<div style="font-size: 14px; font-weight: 700; color: #02efff;">Prog: {ideal_total_pred:.2f} | <span style="color: #00ff87;">LIVE: {ideal_live_sum} pkt ({ideal_diff_sum:+.1f})</span></div>'
                    f'</div>'
                    f'<div style="text-align: right; background: rgba(0,0,0,0.35); padding: 10px 16px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.15);">'
                    f'<div style="font-size: 11px; color: #adb5bd; text-transform: uppercase; font-weight: 700;">Budżet 15-stki</div>'
                    f'<div style="font-size: 20px; font-weight: 800; color: #ffffff;">£{ideal_cost:.1f}m</div>'
                    f'<div style="font-size: 12px; color: #adb5bd;">Limit: £{ideal_budget:.1f}m</div>'
                    f'</div>'
                    f'</div>'
                    f'</div>'
                    f'</div>'
                )
                st.markdown(rating_banner, unsafe_allow_html=True)

            # Formacja wyjściowej 11-stki składu idealnego
            xi_ideal = ideal_squad_df[ideal_squad_df['position_x'] <= 11]
            bench_ideal = ideal_squad_df[ideal_squad_df['position_x'] > 11]
            f_def = int((xi_ideal['position'] == 'DEF').sum())
            f_mid = int((xi_ideal['position'] == 'MID').sum())
            f_fwd = int((xi_ideal['position'] == 'FWD').sum())
            bench_pred_sum = round(bench_ideal['curr_gw_pred'].sum(), 2)
            bench_live_sum = int(bench_ideal['live_points'].sum())
            st.markdown(
                f"**Optymalna formacja:** `{f_def}-{f_mid}-{f_fwd}` | "
                f"**Suma 11-stki (z C):** Hybryda **`{ideal_total_opt:.2f} pkt`** (Prognoza: `{ideal_total_pred:.2f}` | Rzeczywiste: **`{ideal_live_sum} pkt`**) | "
                f"**Ławka (4 graczy):** Prognoza `{bench_pred_sum:.2f} pkt` vs Rzeczywiste `{bench_live_sum} pkt`"
            )

            # Widok boiska dla Składu Idealnego z wyraźnym rozróżnieniem Prognozy i LIVE
            render_fpl_pitch_view(ideal_squad_df, ideal_gw, is_ideal_view=True)

            with st.expander(f"📋 Szczegółowa tabela Składu Idealnego (GW{ideal_gw})", expanded=False):
                ideal_table = ideal_squad_df[[
                    'rola', 'web_name', 'club', 'position', 'price', 'next_fixtures',
                    'minutes_reliability', 'xGI_per_90', 'curr_gw_pred', 'effective_curr_pred', 'effective_live_pts'
                ]].rename(columns={
                    'rola': 'Rola',
                    'web_name': 'Piłkarz',
                    'club': 'Klub',
                    'position': 'Poz.',
                    'price': 'Cena (£m)',
                    'next_fixtures': f'Mecz GW{ideal_gw}',
                    'minutes_reliability': 'Pewność min.',
                    'xGI_per_90': 'xGI/90',
                    'curr_gw_pred': 'Prognoza (1x)',
                    'effective_curr_pred': 'Prognoza (z C)',
                    'effective_live_pts': f'Pkt LIVE GW{ideal_gw}'
                })
                st.dataframe(ideal_table, width="stretch", hide_index=True)
        else:
            st.warning("Brak wystarczających danych do wyznaczenia składu idealnego dla wybranej kolejki.")

    # ZAKŁADKA NOWA: CENTRUM MECZOWE (WYBÓR POJEDYNKU Z KOLEJKI: PROGNOZA VS LIVE)
    with tab_match:
        st.subheader("🏟️ Centrum Meczowe — Analiza pojedynku (Prognoza vs LIVE)")
        st.caption(
            "Wybierz kolejkę oraz konkretne spotkanie, aby porównać pełne składy obu drużyn, "
            "przewidywane punkty (xPts) oraz faktyczne występy (w tym rezerwowych wchodzących z ławki)."
        )

        fixtures_all_df = pd.DataFrame(fixtures_data)
        team_full_map = dict(zip(teams_df['id'], teams_df['name']))
        team_short_map = dict(zip(teams_df['id'], teams_df['short_name']))

        mc_col1, mc_col2 = st.columns([1, 3])
        with mc_col1:
            match_gw = st.number_input(
                "Wybierz Gameweek",
                min_value=1,
                max_value=38,
                value=current_gw,
                step=1,
                key="match_center_gw"
            )

        gw_matches = fixtures_all_df[fixtures_all_df['event'] == match_gw].sort_values(by='kickoff_time').copy()

        if gw_matches.empty:
            st.warning(f"Brak zaplanowanych meczów dla GW{match_gw}.")
        else:
            def get_match_status_info(m_row):
                """
                Rozróżnia 4 rzeczywiste stany meczu w API FPL:
                - Zakończony (oficjalnie + bonusy)
                - Zakończony (oczekuje na zatwierdzenie bonusów / finished_provisional)
                - W trakcie LIVE
                - Przed meczem (z godziną startu)
                """
                is_fin = bool(m_row.get('finished'))
                is_prov = bool(m_row.get('finished_provisional'))
                is_started = bool(m_row.get('started'))

                h_sc = int(m_row['team_h_score']) if pd.notna(m_row.get('team_h_score')) else 0
                a_sc = int(m_row['team_a_score']) if pd.notna(m_row.get('team_a_score')) else 0

                # Zabezpieczenie czasowe: jeśli minęło ponad 125 min od startu, mecz na pewno już się skończył
                kickoff_passed_over_2h = False
                ko_str = m_row.get('kickoff_time')
                if pd.notna(ko_str) and ko_str:
                    try:
                        ko_dt = pd.to_datetime(ko_str, utc=True)
                        now_utc = pd.Timestamp.now(tz='UTC')
                        if (now_utc - ko_dt).total_seconds() > 125 * 60:
                            kickoff_passed_over_2h = True
                    except Exception:
                        pass

                if is_fin:
                    return f"{h_sc}:{a_sc} (Zakończony)", "✅ ZAKOŃCZONY", "#adb5bd", True
                elif is_prov or (is_started and kickoff_passed_over_2h):
                    return f"{h_sc}:{a_sc} (Zakończony • weryfikacja bonusów)", "✅ ZAKOŃCZONY (WERYFIKACJA BONUSÓW)", "#00ff87", True
                elif is_started:
                    return f"{h_sc}:{a_sc} (🔴 W TRAKCIE LIVE)", "🔴 W TRAKCIE NA ŻYWO", "#ff4d6d", True
                else:
                    ko_label = "Przed meczem"
                    if pd.notna(ko_str) and ko_str:
                        try:
                            ko_local = pd.to_datetime(ko_str, utc=True).tz_convert('Europe/Warsaw')
                            ko_label = f"Przed meczem • {ko_local.strftime('%d.%m %H:%M')}"
                        except Exception:
                            pass
                    return ko_label, f"🕒 {ko_label.upper()}", "#02efff", False

            match_options = {}
            for _, m_row in gw_matches.iterrows():
                h_name = team_full_map.get(m_row['team_h'], "Gospodarz")
                a_name = team_full_map.get(m_row['team_a'], "Gość")
                h_short = team_short_map.get(m_row['team_h'], "HOM")
                a_short = team_short_map.get(m_row['team_a'], "AWY")

                status_str, _, _, _ = get_match_status_info(m_row)
                label = f"{h_name} ({h_short}) vs {a_name} ({a_short}) — {status_str}"
                match_options[label] = m_row

            with mc_col2:
                selected_match_label = st.selectbox(
                    f"Wybierz mecz z kolejki GW{match_gw} ({len(match_options)} spotkań)",
                    options=list(match_options.keys()),
                    key="match_center_fixture"
                )

            sel_match = match_options[selected_match_label]
            _, banner_status_badge, banner_status_color, match_started_flag = get_match_status_info(sel_match)
            home_id = sel_match['team_h']
            away_id = sel_match['team_a']
            home_short = team_short_map.get(home_id, "HOM")
            away_short = team_short_map.get(away_id, "AWY")
            home_full = team_full_map.get(home_id, home_short)
            away_full = team_full_map.get(away_id, away_short)

            # Korzystamy z cachowanego modelu (błyskawiczne przełączanie meczów bez przeliczania ligi!)
            mc_live_ref = live_df if match_gw == current_gw else fetch_live_gameweek_points(match_gw)
            if match_gw == current_gw:
                mc_fix_df = fixture_analysis_df if (start_gw == current_gw and lookahead_gws == 1) else get_cached_window_model(
                    raw_data, fixtures_data, current_gw, 1, form_window, current_gw, live_df, w_xgi, w_form, w_fixture
                )[0]
                mc_players_scored = curr_gw_analyzed
            else:
                mc_fix_df, mc_players_scored = get_cached_window_model(
                    raw_data, fixtures_data, match_gw, 1, form_window, current_gw, mc_live_ref, w_xgi, w_form, w_fixture
                )

            mc_players_scored = attach_live_stats(
                mc_players_scored, mc_live_ref, cols=('live_points', 'live_minutes', 'live_goals', 'live_assists', 'live_bonus')
            )
            mc_players_scored['diff_pts'] = (mc_players_scored['live_points'] - mc_players_scored['custom_score']).round(2)

            # Mnożniki obu zespołów w tym meczu
            h_fix_row = mc_fix_df[mc_fix_df['team'] == home_id].iloc[0]
            a_fix_row = mc_fix_df[mc_fix_df['team'] == away_id].iloc[0]

            score_banner_txt = (
                f"{int(sel_match['team_h_score'])} : {int(sel_match['team_a_score'])}"
                if match_started_flag
                else "VS"
            )

            match_header_html = (
                f'<div style="background: linear-gradient(135deg, #1b1f3b 0%, #2b193d 50%, #1b1f3b 100%); '
                f'border: 2px solid rgba(255,255,255,0.2); border-radius: 16px; padding: 18px 24px; margin: 12px 0 18px 0; '
                f'color: #ffffff; font-family: Inter, sans-serif; box-shadow: 0 8px 24px rgba(0,0,0,0.3);">'
                f'<div style="display: flex; justify-content: space-around; align-items: center; text-align: center; flex-wrap: wrap; gap: 16px;">'
                f'<div style="flex: 1; min-width: 180px;">'
                f'<div style="font-size: 11px; color: #00ff87; font-weight: 700; text-transform: uppercase;">Gospodarze (H)</div>'
                f'<div style="font-size: 24px; font-weight: 800; margin: 4px 0;">{home_full}</div>'
                f'<div style="font-size: 13px; color: #ced4da;">Mnożnik Ataku: <b>x{h_fix_row["att_fixture_mult"]:.2f}</b> &bull; Obrony: <b>x{h_fix_row["def_fixture_mult"]:.2f}</b></div>'
                f'</div>'
                f'<div style="background: rgba(0,0,0,0.4); padding: 10px 24px; border-radius: 14px; border: 1px solid rgba(255,255,255,0.15);">'
                f'<div style="font-size: 11px; color: {banner_status_color}; text-transform: uppercase; font-weight: 800; letter-spacing: 0.8px;">GW{match_gw} &bull; {banner_status_badge}</div>'
                f'<div style="font-size: 30px; font-weight: 900; color: #02efff; letter-spacing: 2px; margin-top: 2px;">{score_banner_txt}</div>'
                f'</div>'
                f'<div style="flex: 1; min-width: 180px;">'
                f'<div style="font-size: 11px; color: #ffd166; font-weight: 700; text-transform: uppercase;">Goście (A)</div>'
                f'<div style="font-size: 24px; font-weight: 800; margin: 4px 0;">{away_full}</div>'
                f'<div style="font-size: 13px; color: #ced4da;">Mnożnik Ataku: <b>x{a_fix_row["att_fixture_mult"]:.2f}</b> &bull; Obrony: <b>x{a_fix_row["def_fixture_mult"]:.2f}</b></div>'
                f'</div>'
                f'</div>'
                f'</div>'
            )
            st.markdown(match_header_html, unsafe_allow_html=True)

            # Funkcja pomocnicza renderująca pełną kadrę klubu w tym meczu (Pierwszy skład / Grający + Ławka / Kadra)
            def render_team_match_column(club_short, club_full_name, is_match_started):
                pos_rank = {'GKP': 1, 'DEF': 2, 'MID': 3, 'FWD': 4}
                squad_all = mc_players_scored[mc_players_scored['club'] == club_short].copy()
                squad_all['pos_rank'] = squad_all['position'].map(pos_rank)

                # Wyodrębniamy wyjściową 11-stkę (jeśli mecz ruszył: gracze z >= 46 min lub top 11 wg minut i prognozy;
                # przed meczem: top 11 wg prognozy i pewności minut)
                if is_match_started and (squad_all['live_minutes'] > 0).any():
                    played_df = squad_all[squad_all['live_minutes'] > 0].sort_values(
                        by=['live_minutes', 'pos_rank', 'custom_score'], ascending=[False, True, False]
                    )
                    starters_part = played_df.head(11).sort_values(by=['pos_rank', 'custom_score'], ascending=[True, False])
                    starter_ids = set(starters_part['id'].tolist())
                    subs_and_rest = squad_all[~squad_all['id'].isin(starter_ids)].sort_values(
                        by=['live_minutes', 'custom_score', 'pos_rank'], ascending=[False, False, True]
                    )
                else:
                    starters_part = squad_all.sort_values(
                        by=['custom_score', 'minutes_reliability'], ascending=[False, False]
                    ).head(11).sort_values(by=['pos_rank', 'custom_score'], ascending=[True, False])
                    starter_ids = set(starters_part['id'].tolist())
                    subs_and_rest = squad_all[~squad_all['id'].isin(starter_ids)].sort_values(
                        by=['custom_score', 'pos_rank'], ascending=[False, True]
                    )

                xi_pred_sum = round(starters_part['custom_score'].sum(), 2)
                xi_live_sum = int(starters_part['live_points'].sum())
                all_live_sum = int(squad_all['live_points'].sum())

                st.markdown(f"### {club_full_name} (`{club_short}`)")
                m1, m2 = st.columns(2)
                m1.metric("Prognoza XI", f"{xi_pred_sum:.2f} pkt")
                m2.metric("Pkt LIVE (cały zespół)", f"{all_live_sum} pkt", delta=f"XI: {xi_live_sum} pkt")

                st.markdown("**Wyjściowa jedenastka (lub główni grający):**")
                xi_table = starters_part[[
                    'position', 'web_name', 'price', 'custom_score', 'live_minutes', 'live_points', 'live_bonus', 'diff_pts'
                ]].rename(columns={
                    'position': 'Poz.',
                    'web_name': 'Piłkarz',
                    'price': 'Cena',
                    'custom_score': 'Prognoza',
                    'live_minutes': 'Min.',
                    'live_points': 'Pkt LIVE',
                    'live_bonus': 'Bonus',
                    'diff_pts': '+/-'
                })
                st.dataframe(xi_table, width="stretch", hide_index=True)

                # Rezerwowi, którzy weszli z ławki (zagrali > 0 minut, ale poza główną 11-stką)
                bench_entered = subs_and_rest[subs_and_rest['live_minutes'] > 0]
                if not bench_entered.empty:
                    st.markdown("**🔄 Rezerwowi, którzy weszli z ławki:**")
                    sub_table = bench_entered[[
                        'position', 'web_name', 'custom_score', 'live_minutes', 'live_points', 'diff_pts'
                    ]].rename(columns={
                        'position': 'Poz.',
                        'web_name': 'Rezerwowy',
                        'custom_score': 'Prognoza',
                        'live_minutes': 'Min.',
                        'live_points': 'Pkt LIVE',
                        'diff_pts': '+/-'
                    })
                    st.dataframe(sub_table, width="stretch", hide_index=True)

                with st.expander(f"Pozostali zawodnicy kadry {club_short} (0 min)"):
                    rest_zero = subs_and_rest[subs_and_rest['live_minutes'] == 0][[
                        'position', 'web_name', 'price', 'minutes_reliability', 'custom_score'
                    ]].rename(columns={
                        'position': 'Poz.',
                        'web_name': 'Piłkarz',
                        'price': 'Cena',
                        'minutes_reliability': 'Pewność min.',
                        'custom_score': 'Prognoza'
                    })
                    st.dataframe(rest_zero, width="stretch", hide_index=True)

            col_home, col_away = st.columns(2)
            with col_home:
                render_team_match_column(home_short, home_full, match_started_flag)
            with col_away:
                render_team_match_column(away_short, away_full, match_started_flag)

    # ZAKŁADKA 3: RADAR NAJPILNIEJSZYCH ZMIAN (WEAKEST LINKS & PRIORITY TRANSFERS)
    with tab3:
        if my_squad is not None:
            st.subheader(f"🚨 Radar Najsłabszych Ogniw i Najpilniejszych Transferów ({gw_range_label})")
            st.caption(
                f"Algorytm prześwietla cały Twój 15-osobowy skład (budżet w banku: £{bank:.1f}m) i wskazuje "
                f"najbardziej palące problemy (kontuzje, ciężki kalendarz, utratę minut lub niską prognozę) wraz z gotowym rozwiązaniem."
            )

            priority_moves, double_combo = get_transfer_suggestions(
                my_squad, active_players, bank, lookahead_gws=lookahead_gws
            )

            # Sekcja 1: Najlepszy Podwójny Transfer (2FT / -4 pkt)
            if double_combo is not None:
                m1, m2 = double_combo['m1'], double_combo['m2']
                double_banner = (
                    f'<div style="background: linear-gradient(135deg, #1b1f3b 0%, #123524 100%); '
                    f'border: 2px solid #00ff87; border-radius: 14px; padding: 16px 20px; margin: 8px 0 18px 0; '
                    f'color: #ffffff; font-family: Inter, sans-serif;">'
                    f'<div style="font-size: 12px; color: #00ff87; font-weight: 800; text-transform: uppercase; letter-spacing: 1px;">'
                    f'⚡ REKOMENDOWANY PODWÓJNY TRANSFER (2 RUCHY NARAZ W BUDŻECIE)</div>'
                    f'<div style="font-size: 18px; font-weight: 800; margin-top: 6px;">'
                    f'1) <span style="color:#ff6b6b;">{m1["out"]["web_name"]}</span> &rarr; <span style="color:#00ff87;">{m1["in"]["web_name"]}</span> &nbsp;|&nbsp; '
                    f'2) <span style="color:#ff6b6b;">{m2["out"]["web_name"]}</span> &rarr; <span style="color:#00ff87;">{m2["in"]["web_name"]}</span>'
                    f'</div>'
                    f'<div style="font-size: 13px; color: #dee2e6; margin-top: 6px;">'
                    f'Łączny zysk: <b>+{double_combo["gain_per_gw"]:.2f} pkt/mecz</b> '
                    f'(<b>+{double_combo["total_gain"]:.1f} pkt</b> w oknie {gw_range_label}) &bull; '
                    f'Zostanie w banku: <b>£{double_combo["rem_bank"]:.1f}m</b>'
                    f'</div>'
                    f'</div>'
                )
                st.markdown(double_banner, unsafe_allow_html=True)

            # Sekcja 2: TOP 5 Najpilniejszych pojedynczych zmian (posortowane wg pilności pożaru!)
            if not priority_moves:
                st.success("✅ Twój skład jest w świetnej kondycji — brak pilnych pożarów transferowych!")
            else:
                st.markdown("### 🔥 Ranking Najpilniejszych Zmian (od najbardziej krytycznej)")
                for rank_idx, move in enumerate(priority_moves, start=1):
                    p_out = move['out']
                    p_in = move['in']
                    reasons_str = " &nbsp;•&nbsp; ".join(move['reasons'])

                    with st.container(border=True):
                        c_left, c_mid, c_right = st.columns([1.4, 1.4, 1.0])
                        with c_left:
                            st.markdown(f"#### #{rank_idx} 🔴 SPRZEDAJ: {p_out['web_name']} ({p_out['club']})")
                            st.markdown(f"**Powód alarmu:** {reasons_str}")
                            st.caption(
                                f"Pozycja: {p_out['position']} ({p_out['rola']}) | Cena: £{p_out['price']}m | "
                                f"Prognoza ({gw_range_label}): {p_out['custom_score']} pkt/m | Mecze: {p_out['next_fixtures']}"
                            )
                        with c_mid:
                            st.markdown(f"#### 🟢 KUP: {p_in['web_name']} ({p_in['club']})")
                            key_stat_str = (
                                f"xGC/90: {p_in['xgc_per_90']:.2f} (Obrona: x{p_in['def_fixture_mult']:.2f})"
                                if p_in['position'] in ['GKP', 'DEF']
                                else f"xGI/90: {p_in['xGI_per_90']:.2f} (Atak: x{p_in['att_fixture_mult']:.2f})"
                            )
                            st.markdown(f"**Wskaźnik:** `{key_stat_str}`")
                            st.caption(
                                f"Cena: £{p_in['price']}m | Prognoza ({gw_range_label}): {p_in['custom_score']} pkt/m | "
                                f"Mecze: {p_in['next_fixtures']}"
                            )
                        with c_right:
                            st.metric(
                                label=f"Zysk ({gw_range_label})",
                                value=f"+{move['total_gain']:.1f} pkt",
                                delta=f"+{move['gain']:.2f} pkt/mecz | Bank: £{move['rem_bank']}m"
                            )
        else:
            st.warning("Wpisz poprawne Team ID w panelu bocznym, aby wygenerować transfery.")

    # ZAKŁADKA 4: ZASTĘPSTWA 1:1 DLA KAŻDEGO Z 15 MIEJSC W SKŁADZIE
    with tab4:
        if my_squad is not None:
            st.subheader(f"🎯 Wizualna Matryca Transferowa 1:1 — Twój Skład vs Propozycje ({gw_range_label})")
            st.caption(
                f"Po lewej każdy z Twoich 15 piłkarzy (zawsze z 3 kolejnymi meczami od GW{start_gw}), "
                f"a obok TOP 3 zamienniki z rynku na wybrane okno {gw_range_label} (budżet w banku: £{bank:.1f}m)."
            )

            # Wyliczamy zawsze 3 kolejne mecze od start_gw dla każdego klubu (niezależnie od suwaka lookahead_gws)
            fixed_3gw_df = (
                fixture_analysis_df if lookahead_gws == 3
                else get_cached_window_model(raw_data, fixtures_data, start_gw, 3, form_window, current_gw, live_df, w_xgi, w_form, w_fixture)[0]
            )
            next_3_map = dict(zip(fixed_3gw_df['club_name'], fixed_3gw_df['next_fixtures']))

            chk_col1, chk_col2 = st.columns(2)
            with chk_col1:
                only_upgrades = st.checkbox("Pokaż tylko transfery dające zysk punktowy (> 0.0 pkt)", value=False)
            with chk_col2:
                ignore_budget = st.checkbox("💸 Ignoruj budżet (pokaż najlepsze opcje bez limitu ceny)", value=False)

            replacements_list = get_all_15_replacements(
                my_squad, active_players, bank, top_n=3, ignore_budget=ignore_budget
            )

            pos_headers = {'GKP': '🧤 Bramkarze (GKP)', 'DEF': '🛡️ Obrońcy (DEF)', 'MID': '⚡ Pomocnicy (MID)', 'FWD': '🔥 Napastnicy (FWD)'}
            for pos_code in ['GKP', 'DEF', 'MID', 'FWD']:
                st.markdown(f"### {pos_headers[pos_code]}")
                pos_items = [item for item in replacements_list if item['out']['position'] == pos_code]

                for item in pos_items:
                    p_out = item['out']
                    cands = item['candidates']
                    if only_upgrades:
                        cands = [c for c in cands if c['gain'] > 0]

                    p_out_3_fixtures = next_3_map.get(p_out['club'], p_out['next_fixtures'])
                    out_stat_label = (
                        f"🛡️ xGC/90: `{p_out['xgc_per_90']:.2f}` (Obr: `x{p_out['def_fixture_mult']:.2f}`)"
                        if pos_code in ['GKP', 'DEF']
                        else f"⚡ xGI/90: `{p_out['xGI_per_90']:.2f}` (Atk: `x{p_out['att_fixture_mult']:.2f}`)"
                    )

                    # Układ 4 kolumn: [1.3 Twój piłkarz] | [1.0 Prop #1] | [1.0 Prop #2] | [1.0 Prop #3]
                    row_cols = st.columns([1.3, 1.0, 1.0, 1.0])

                    # LEWA KARTA: Twój obecny zawodnik (bez punktów live, zawsze z 3 kolejnymi rywalami)
                    with row_cols[0]:
                        with st.container(border=True):
                            st.markdown(f"🔵 **TWÓJ GRACZ** &nbsp; `{p_out['rola']}`")
                            st.markdown(f"#### {p_out['web_name']} ({p_out['club']})")
                            budget_note = "Bez limitu" if ignore_budget else f"Max budżet: `£{item['max_budget']}m`"
                            st.markdown(
                                f"💰 Cena: **`£{p_out['price']}m`** ({budget_note})\n\n"
                                f"🎯 Prognoza ({gw_range_label}): **`{p_out['custom_score']} pkt`** | {out_stat_label}\n\n"
                                f"📅 **3 kolejne mecze:**\n`{p_out_3_fixtures}`"
                            )

                    # PRAWE 3 KARTY: Propozycje rynkowe na wybrane okno (gw_range_label)
                    for c_idx in range(3):
                        with row_cols[c_idx + 1]:
                            if c_idx < len(cands):
                                cand_info = cands[c_idx]
                                p_in = cand_info['in']
                                gain = cand_info['gain']
                                rem_b = cand_info['rem_bank']
                                gain_badge = f":green[**+{gain} pkt**]" if gain > 0 else f":orange[**{gain} pkt**]"
                                bank_badge = (
                                    f"Bank po: `£{rem_b}m`"
                                    if rem_b >= 0
                                    else f":red[**Brakuje: £{abs(rem_b):.1f}m**]"
                                )
                                in_stat_label = (
                                    f"🛡️ xGC/90: `{p_in['xgc_per_90']:.2f}` (Obr: `x{p_in['def_fixture_mult']:.2f}`)"
                                    if pos_code in ['GKP', 'DEF']
                                    else f"⚡ xGI/90: `{p_in['xGI_per_90']:.2f}` (Atk: `x{p_in['att_fixture_mult']:.2f}`)"
                                )
                                with st.container(border=True):
                                    st.markdown(f"🟢 **OPCJA #{c_idx+1}** &nbsp; {gain_badge}")
                                    st.markdown(f"#### {p_in['web_name']} ({p_in['club']})")
                                    st.markdown(
                                        f"💰 Cena: **`£{p_in['price']}m`** ({bank_badge})\n\n"
                                        f"🎯 Prognoza ({gw_range_label}): **`{p_in['custom_score']} pkt`** | {in_stat_label}\n\n"
                                        f"📅 **Terminarz ({gw_range_label}):**\n`{p_in['next_fixtures']}`"
                                    )
                            else:
                                with st.container(border=True):
                                    st.markdown(f"⚪ **OPCJA #{c_idx+1}**")
                                    st.caption("Brak lepszej opcji w budżecie / limicie klubowym.")

            st.divider()
            with st.expander("📋 Widok kompaktowy (lista tekstowa z dodatkowymi statystykami i pewnością minut)", expanded=False):
                for pos_code in ['GKP', 'DEF', 'MID', 'FWD']:
                    st.markdown(f"#### {pos_headers[pos_code]}")
                    pos_items = [item for item in replacements_list if item['out']['position'] == pos_code]
                    for item in pos_items:
                        p_out = item['out']
                        cands = item['candidates']
                        if only_upgrades:
                            cands = [c for c in cands if c['gain'] > 0]
                        st.markdown(
                            f"**{p_out['rola']} — {p_out['web_name']} ({p_out['club']})** (`£{p_out['price']}m`) | "
                            f"Prognoza: `{p_out['custom_score']} pkt` | 3 mecze: `{next_3_map.get(p_out['club'], p_out['next_fixtures'])}`"
                        )
                        if cands:
                            summary_parts = [
                                f"**#{i+1} {c['in']['web_name']} ({c['in']['club']})** `£{c['in']['price']}m` -> `{c['in']['custom_score']} pkt` ({c['gain']:+.2f}) [{c['in']['next_fixtures']}]"
                                for i, c in enumerate(cands)
                            ]
                            st.caption(" • ".join(summary_parts))
        else:
            st.warning("Wpisz poprawne Team ID w panelu bocznym, aby zobaczyć zastępstwa dla swojego składu.")

    # ZAKŁADKA 5: SKAUTING RYNKU
    with tab5:
        st.subheader(f"Ranking Rynku — Prognoza na {gw_range_label}")
        st.caption(f"Dane na bazie aktualnych statystyk sezonu oraz terminarza dla {gw_range_label}.")
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            pos_filter = st.multiselect("Pozycja", ['GKP', 'DEF', 'MID', 'FWD'], default=['GKP', 'DEF', 'MID', 'FWD'])
        with f_col2:
            max_price = st.slider("Maksymalna cena (£m)", 4.0, 16.0, 16.0, 0.5)
        with f_col3:
            only_available = st.checkbox("Tylko w 100% zdrowi", value=True)

        filtered_market = active_players[
            (active_players['position'].isin(pos_filter)) &
            (active_players['price'] <= max_price)
        ]
        if only_available:
            filtered_market = filtered_market[
                (filtered_market['status'] == 'a') & (filtered_market['chance_of_playing'] == 100.0)
            ]

        cols_to_show = [
            'web_name', 'club', 'position', 'price', 'total_points',
            'minutes_reliability', 'consistency_pct', 'form', 'xGI_per_90', 'next_fixtures', 'custom_score'
        ]
        if lookahead_gws > 1:
            cols_to_show.append('total_window_pts')
        cols_to_show.append('value_ratio')

        rename_map = {
            'web_name': 'Piłkarz', 'club': 'Klub', 'position': 'Poz.', 'price': 'Cena (£m)',
            'total_points': 'Pkt', 'minutes_reliability': 'Pewność min.', 'consistency_pct': 'Powtarz. (%)',
            'form': 'Forma', 'xGI_per_90': 'xGI/90 (wygł.)',
            'next_fixtures': f'Terminarz ({gw_range_label})',
            'custom_score': f'Prognoza ({gw_range_label})' if lookahead_gws == 1 else f'Śr. pkt/mecz ({gw_range_label})',
            'total_window_pts': f'Suma pkt ({gw_range_label})',
            'value_ratio': 'Opłacalność (pkt/£m)'
        }

        display_market = filtered_market.sort_values(by='custom_score', ascending=False)[cols_to_show].rename(columns=rename_map)

        st.dataframe(display_market, width="stretch", hide_index=True, height=550)

    # ZAKŁADKA 6: SIŁA DRUŻYN I TERMINARZ
    with tab6:
        st.subheader(f"Hybrydowa siła klubów (60% sezon + 40% forma z {form_window} m.) — Ocena pod {gw_range_label}")
        st.caption(
            "Mnożnik > 1.00 oznacza sprzyjający mecz; < 1.00 oznacza trudne zadanie. "
            "Mnożniki są lustrzane: wysoki Mnożnik Ataku Drużyny A zawsze obniża Mnożnik Obrony jej rywala B."
        )
        display_teams = fixture_analysis_df[[
            'club_name', 'next_fixtures', 'season_gf', 'eff_gf', 'season_ga', 'eff_ga', 'att_fixture_mult', 'def_fixture_mult'
        ]].sort_values(by='att_fixture_mult', ascending=False).rename(columns={
            'club_name': 'Klub',
            'next_fixtures': f'Terminarz ({gw_range_label})',
            'season_gf': 'Gole/m (sezon)',
            'eff_gf': f'Siła ataku (hybryda {form_window}m)',
            'season_ga': 'Stracone/m (sezon)',
            'eff_ga': f'Stracone (hybryda {form_window}m)',
            'att_fixture_mult': f'Mnożnik Ataku ({gw_range_label})',
            'def_fixture_mult': f'Mnożnik Obrony ({gw_range_label})'
        })
        st.dataframe(display_teams, width="stretch", hide_index=True)

    # ZAKŁADKA 7: WERYFIKACJA CAŁEJ LIGI (WSZYSCY PIŁKARZE: PROGNOZA VS PUNKTY LIVE)
    with tab7:
        st.subheader(f"⚡ Wszyscy piłkarze Premier League — Prognoza vs Rzeczywiste punkty LIVE (GW{current_gw})")
        st.caption("Porównaj wyliczone wskaźniki modelu z faktycznym dorobkiem punktowym w trwającej kolejce dla całej ligi.")

        league_live_df = attach_live_stats(curr_gw_analyzed, live_df, cols=('live_points', 'live_minutes', 'live_bonus'))

        # Dołączamy też prognozę z wybranego w panelu bocznym okna (jeśli jest inne niż current_gw)
        selected_window_map = dict(zip(all_analyzed_players['id'], all_analyzed_players['custom_score']))
        league_live_df['selected_gw_pred'] = league_live_df['id'].map(selected_window_map).fillna(0.0)
        league_live_df['diff_live_pred'] = (league_live_df['live_points'] - league_live_df['custom_score']).round(2)

        # Filtry dla wygodnego przeszukiwania całej ligi
        lf1, lf2, lf3, lf4 = st.columns([2, 2, 2, 2])
        with lf1:
            search_name = st.text_input("🔍 Szukaj piłkarza", placeholder="np. Salah, Palmer, Saka...")
        with lf2:
            league_pos_filter = st.multiselect("Pozycja", ['GKP', 'DEF', 'MID', 'FWD'], default=['GKP', 'DEF', 'MID', 'FWD'], key="league_pos")
        with lf3:
            all_clubs = sorted(league_live_df['club'].dropna().unique().tolist())
            league_club_filter = st.multiselect("Klub (opcjonalnie)", all_clubs, default=[], key="league_club")
        with lf4:
            only_played_live = st.checkbox(f"Tylko grający w GW{current_gw} (>0 min)", value=False)

        filtered_league = league_live_df[league_live_df['position'].isin(league_pos_filter)].copy()
        if search_name.strip():
            filtered_league = filtered_league[filtered_league['web_name'].str.contains(search_name.strip(), case=False, na=False)]
        if league_club_filter:
            filtered_league = filtered_league[filtered_league['club'].isin(league_club_filter)]
        if only_played_live:
            filtered_league = filtered_league[filtered_league['live_minutes'] > 0]

        league_cols = [
            'web_name', 'club', 'position', 'price', 'next_fixtures',
            'minutes_reliability', 'consistency_pct', 'xGI_per_90', 'captain_ceiling',
            'custom_score', 'live_minutes', 'live_points', 'diff_live_pred'
        ]
        if start_gw != current_gw or lookahead_gws > 1:
            league_cols.append('selected_gw_pred')

        league_rename = {
            'web_name': 'Piłkarz',
            'club': 'Klub',
            'position': 'Poz.',
            'price': 'Cena (£m)',
            'next_fixtures': f'Mecz GW{current_gw}',
            'minutes_reliability': 'Pewność min.',
            'consistency_pct': 'Powtarz. (%)',
            'xGI_per_90': 'xGI/90',
            'captain_ceiling': 'Sufit (C)',
            'custom_score': f'Prognoza GW{current_gw}',
            'live_minutes': f'Min. GW{current_gw}',
            'live_points': f'Pkt LIVE GW{current_gw}',
            'diff_live_pred': 'Różnica (+/-)',
            'selected_gw_pred': f'Prognoza ({gw_range_label})'
        }

        display_league = filtered_league.sort_values(
            by=[f'live_points', 'custom_score'], ascending=[False, False]
        )[league_cols].rename(columns=league_rename)

        st.dataframe(display_league, width="stretch", hide_index=True, height=600)

    # ZAKŁADKA 8: ANALIZA MINI-LIGI (TABELA ZNAJOMYCH: WYNIK W KOLEJCE + TOTAL LIVE)
    with tab_league:
        st.subheader("🏅 Analiza Mini-Ligi")
        st.caption("Śledź na żywo tabelę swojej mini-ligi — punkty z trwającej kolejki oraz łączny dorobek w sezonie.")

        if "saved_leagues" not in st.session_state:
            st.session_state["saved_leagues"] = {}
            init_league_data = fetch_classic_league_standings(599736)
            init_league_name = (
                init_league_data.get("league", {}).get("name")
                if init_league_data else None
            )
            st.session_state["saved_leagues"][599736] = init_league_name or "Liga #599736"

        if "active_league_id" not in st.session_state:
            st.session_state["active_league_id"] = 599736

        saved_league_ids = list(st.session_state["saved_leagues"].keys())
        if st.session_state["active_league_id"] not in saved_league_ids:
            st.session_state["active_league_id"] = saved_league_ids[0]

        ml_col1, ml_col2 = st.columns([2, 1.5])
        with ml_col1:
            selected_league_id = st.selectbox(
                "🏆 Wybierz Mini-Ligę",
                options=saved_league_ids,
                index=saved_league_ids.index(st.session_state["active_league_id"]),
                format_func=lambda lid: st.session_state["saved_leagues"].get(lid, f"Liga #{lid}"),
                key="mini_league_selector"
            )
            st.session_state["active_league_id"] = int(selected_league_id)

        with ml_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            with st.expander("➕ Dodaj inną mini-ligę (ID)", expanded=False):
                new_league_id = st.number_input("ID Mini-Ligi z FPL", min_value=1, value=100000, step=1, key="add_other_lid")
                if st.button("Zapisz i przełącz na tę ligę", width="stretch"):
                    fetched_l_data = fetch_classic_league_standings(int(new_league_id))
                    if fetched_l_data and "league" in fetched_l_data:
                        l_name = fetched_l_data["league"].get("name", f"Liga #{int(new_league_id)}")
                        st.session_state["saved_leagues"][int(new_league_id)] = l_name
                        st.session_state["active_league_id"] = int(new_league_id)
                        st.rerun()
                    else:
                        st.error("Nie znaleziono klasycznej ligi o podanym ID.")

        league_data = fetch_classic_league_standings(int(selected_league_id))

        if league_data and "standings" in league_data:
            league_name = league_data.get("league", {}).get("name", f"Liga #{selected_league_id}")
            st.session_state["saved_leagues"][int(selected_league_id)] = league_name
            results_list = league_data.get("standings", {}).get("results", [])

            st.markdown(f"### 🏆 {league_name}")
            st.caption(f"Liczba uczestników: **{len(results_list)}** | Kolejka: **GW{current_gw}**")

            if results_list:
                # Mapa punktów LIVE oraz prognozy przedmeczowej na GW{current_gw}
                live_pts_map = (
                    dict(zip(live_df['id'], live_df['live_points']))
                    if (live_df is not None and not live_df.empty)
                    else {}
                )
                curr_pred_map = dict(zip(curr_gw_analyzed['id'], curr_gw_analyzed['custom_score']))

                # Równoległe pobieranie składów wszystkich uczestników ligi (8x szybciej!)
                entry_ids = [entry.get("entry") for entry in results_list]
                with ThreadPoolExecutor(max_workers=min(len(entry_ids), 10)) as pool:
                    picks_results = list(pool.map(lambda tid: fetch_manager_picks_raw(tid, current_gw), entry_ids))
                picks_by_tid = dict(zip(entry_ids, picks_results))

                standings_rows = []
                for entry in results_list:
                    m_tid = entry.get("entry")
                    m_name = entry.get("player_name", "")
                    t_name = entry.get("entry_name", "")
                    api_gw_pts = int(entry.get("event_total", 0))
                    api_total_pts = int(entry.get("total", 0))
                    last_rank = int(entry.get("last_rank", 0))

                    # Wyliczamy punkty LIVE oraz prognozę na GW{current_gw} ze składu uczestnika (z C i karami)
                    picks_json = picks_by_tid.get(m_tid)
                    if picks_json and "picks" in picks_json:
                        p_list = picks_json["picks"]
                        hit_cost = int(picks_json.get("entry_history", {}).get("event_transfers_cost", 0))
                        prev_overall_pts = int(picks_json.get("entry_history", {}).get("total_points", api_total_pts)) - api_gw_pts
                        live_gw_gross = sum(
                            live_pts_map.get(p["element"], 0) * p["multiplier"]
                            for p in p_list if p["position"] <= 11
                        )
                        pred_gw_gross = sum(
                            curr_pred_map.get(p["element"], 0.0) * p["multiplier"]
                            for p in p_list if p["position"] <= 11
                        )
                        live_gw_net = live_gw_gross - hit_cost
                        pred_gw_net = round(pred_gw_gross - hit_cost, 1)
                        live_total_pts = prev_overall_pts + live_gw_net
                    else:
                        live_gw_net = api_gw_pts
                        pred_gw_net = 0.0
                        live_total_pts = api_total_pts

                    standings_rows.append({
                        "entry_id": m_tid,
                        "Drużyna": t_name,
                        "Menedżer": m_name,
                        f"Prognoza GW{current_gw}": pred_gw_net,
                        f"GW{current_gw} (LIVE)": live_gw_net,
                        "Bilans (+/-)": round(live_gw_net - pred_gw_net, 1),
                        "Total (LIVE)": live_total_pts,
                        "last_rank": last_rank
                    })

                ml_df = pd.DataFrame(standings_rows).sort_values(
                    by=["Total (LIVE)", f"GW{current_gw} (LIVE)"], ascending=[False, False]
                ).reset_index(drop=True)

                ml_df["Poz."] = ml_df.index + 1
                leader_total = int(ml_df["Total (LIVE)"].max())
                ml_df["Strata do lidera"] = ml_df["Total (LIVE)"] - leader_total

                def format_rank_trend(row):
                    if row["last_rank"] == 0:
                        return "🆕"
                    diff = row["last_rank"] - row["Poz."]
                    if diff > 0:
                        return f"▲ +{diff}"
                    elif diff < 0:
                        return f"▼ {diff}"
                    return "➖ 0"

                ml_df["Zmiana"] = ml_df.apply(format_rank_trend, axis=1)

                display_ml = ml_df[[
                    "Poz.", "Zmiana", "Drużyna", "Menedżer",
                    f"Prognoza GW{current_gw}", f"GW{current_gw} (LIVE)", "Bilans (+/-)",
                    "Total (LIVE)", "Strata do lidera"
                ]]

                st.dataframe(display_ml, width="stretch", hide_index=True)
            else:
                st.info("Brak wyników do wyświetlenia w tej lidze.")
        else:
            st.warning("Nie udało się pobrać danych mini-ligi. Sprawdź poprawność ID ligi.")

    # Stopka informacyjna
    st.divider()
    st.caption(
        "⚽ **FPL_py** — Niezależny projekt fanowski w Pythonie do użytku osobistego, niepowiązany z Premier League. "
        "Dane pochodzą z publicznego API Fantasy Premier League."
    )

if __name__ == "__main__":
    main()