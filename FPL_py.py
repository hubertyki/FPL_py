import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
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

# Globalna paleta barw klubowych Premier League
CLUB_COLORS = {
    'ARS': '#EF0107', 'AVL': '#670E36', 'BOU': '#DA291C', 'BRE': '#E30613',
    'BHA': '#0057B8', 'CHE': '#034694', 'CRY': '#1B458F', 'EVE': '#003399',
    'FUL': '#FFFFFF', 'IPS': '#0044AA', 'LEI': '#003090', 'LIV': '#C8102E',
    'MCI': '#6CABDD', 'MUN': '#DA291C', 'NEW': '#241F20', 'NFO': '#DD0000',
    'SOU': '#D71920', 'TOT': '#132257', 'WHU': '#7A263A', 'WOL': '#FDB913',
    'LEE': '#FFCD00', 'BUR': '#6C1D45', 'SUN': '#EB172B'
}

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
def fetch_players_consistency(player_ids_tuple, pos_map_items):
    """
    Równolegle pobiera historię ostatnich 8 występów z API FPL dla kluczowych graczy
    i wylicza Wskaźnik Powtarzalności (% meczów ze zwrotem >= 5 pkt dla pola / >= 4 pkt dla GKP).
    """
    if not player_ids_tuple:
        return {}
    pos_map = dict(pos_map_items)
    session = get_http_session()

    def _get_one(pid):
        url = f"https://fantasy.premierleague.com/api/element-summary/{pid}/"
        try:
            r = session.get(url, timeout=4)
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

    with ThreadPoolExecutor(max_workers=24) as pool:
        results = dict(pool.map(_get_one, player_ids_tuple))
    return results

@st.cache_data(ttl=600, show_spinner=False)
def fetch_manager_info(team_id):
    """Pobiera nazwę drużyny oraz imię i nazwisko menedżera z API FPL."""
    url = f"https://fantasy.premierleague.com/api/entry/{team_id}/"
    try:
        r = get_http_session().get(url, timeout=8)
        if r.status_code != 200:
            return None, None
        data = r.json()
        t_name = data.get("name")
        first = data.get("player_first_name", "")
        last = data.get("player_last_name", "")
        m_name = f"{first} {last}".strip()
        return t_name, m_name
    except Exception:
        return None, None

@st.cache_data(ttl=300, show_spinner=False)
def fetch_classic_league_standings(league_id):
    """Pobiera tabelę klasycznej mini-ligi z API FPL."""
    url = f"https://fantasy.premierleague.com/api/leagues-classic/{league_id}/standings/"
    try:
        r = get_http_session().get(url, timeout=10)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None

@st.cache_data(ttl=60, show_spinner=False)
def fetch_manager_picks_raw(team_id, gameweek):
    """Pobiera surowy JSON ze składem danego menedżera w wybranej kolejce."""
    url = f"https://fantasy.premierleague.com/api/entry/{team_id}/event/{gameweek}/picks/"
    try:
        r = get_http_session().get(url, timeout=8)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None

def extract_minutes_flags(live_df):
    """Wyciąga lekkie, niemutowalne krotki ID graczy z 0 oraz <45 min (nie unieważnia cache'u przy zmianie pkt/bonusów)."""
    if live_df is None or live_df.empty or 'live_minutes' not in live_df.columns:
        return (), ()
    zero_ids = tuple(sorted(live_df.loc[live_df['live_minutes'] == 0, 'id'].astype(int).tolist()))
    sub45_ids = tuple(sorted(live_df.loc[(live_df['live_minutes'] > 0) & (live_df['live_minutes'] < 45), 'id'].astype(int).tolist()))
    return zero_ids, sub45_ids

@st.cache_data(ttl=300, show_spinner=False)
def get_cached_window_model(start_gw, lookahead_gws, form_window, current_gw, w_xgi, w_form, w_fixture, zero_mins_ids=(), sub45_mins_ids=(), extra_player_ids=()):
    """
    Lekko hashowany, cachowany potok obliczający analizę terminarza i prognozę xPts.
    Dzięki przekazaniu wyłącznie skalarów i krotek ID unika kosztownego hashowania pełnych JSON-ów
    oraz nie przelicza przyszłych kolejek przy każdej zmianie punktów LIVE.
    """
    raw_data = fetch_fpl_data()
    fixtures_data = fetch_fixtures()
    if not raw_data or not fixtures_data:
        return pd.DataFrame(), pd.DataFrame()

    teams_df = pd.DataFrame(raw_data['teams'])
    fixture_df = analyze_teams_and_fixtures(
        fixtures_data, teams_df, next_gw=start_gw, lookahead=lookahead_gws, form_window=form_window
    )
    prepared_df = prepare_players_dataframe(raw_data, fixture_df, extra_player_ids=extra_player_ids)
    scored_df = calculate_custom_score(
        prepared_df,
        current_gw=current_gw,
        zero_mins_ids=zero_mins_ids,
        sub45_mins_ids=sub45_mins_ids,
        w_xgi=w_xgi,
        w_form=w_form,
        w_fixture=w_fixture
    )
    return fixture_df, scored_df

def fetch_my_team(team_id, current_gw, window_players_df, curr_gw_players_df, live_df):
    """Pobiera aktualny 15-osobowy skład użytkownika i łączy go z prognozami oraz wynikami LIVE."""
    picks_json = fetch_manager_picks_raw(team_id, current_gw)
    if not picks_json or "picks" not in picks_json:
        return None, 0.0, 0

    picks_df = pd.DataFrame(picks_json["picks"])
    entry_hist = picks_json.get("entry_history", {})
    bank = round(float(entry_hist.get("bank", 0)) / 10.0, 1)
    transfer_cost = int(entry_hist.get("event_transfers_cost", 0))

    picks_renamed = picks_df.rename(columns={"element": "id", "position": "position_x"})
    merged = pd.merge(picks_renamed, window_players_df, on="id", how="left")

    curr_cols = curr_gw_players_df[["id", "custom_score", "next_fixtures"]].rename(
        columns={"custom_score": "curr_gw_pred", "next_fixtures": "curr_gw_fixture"}
    )
    merged = pd.merge(merged, curr_cols, on="id", how="left")
    merged["curr_gw_pred"] = merged["curr_gw_pred"].fillna(merged["custom_score"]).fillna(0.0)
    merged["curr_gw_fixture"] = merged["curr_gw_fixture"].fillna(merged["next_fixtures"]).fillna("")

    merged = attach_live_stats(merged, live_df, cols=("live_points", "live_minutes", "live_bonus"))
    merged["effective_curr_pred"] = (merged["curr_gw_pred"] * merged["multiplier"]).round(2)
    merged["effective_live_pts"] = (merged["live_points"] * merged["multiplier"]).astype(int)
    merged["live_vs_pred_diff"] = (merged["effective_live_pts"] - merged["effective_curr_pred"]).round(1)

    def _role_label(r):
        if r["position_x"] > 11:
            return "Ławka"
        if r["is_captain"]:
            return "1. Skład (C)"
        if r["is_vice_captain"]:
            return "1. Skład (VC)"
        return "1. Skład"

    merged["rola"] = merged.apply(_role_label, axis=1)
    merged = merged.sort_values(by="position_x").reset_index(drop=True)
    return merged, bank, transfer_cost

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

def prepare_players_dataframe(raw_data, fixture_df, extra_player_ids=()):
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
        'expected_goals_conceded', 'ict_index', 'threat', 'creativity', 'bps',
        'selected_by_percent'
    ]
    for col in numeric_cols:
        if col in players_df.columns:
            players_df[col] = pd.to_numeric(players_df[col], errors='coerce').fillna(0.0)
        else:
            players_df[col] = 0.0

    players_df['chance_of_playing'] = pd.to_numeric(
        players_df['chance_of_playing_next_round'], errors='coerce'
    ).fillna(100.0)

    for sp_col in ['penalties_order', 'corners_and_indirect_freekicks_order', 'direct_freekicks_order']:
        if sp_col in players_df.columns:
            players_df[sp_col] = pd.to_numeric(players_df[sp_col], errors='coerce').fillna(99).astype(int)

    # Wskaźnik Powtarzalności: top 130 najbardziej istotnych graczy + zawsze wszyscy gracze z aktualnego składu użytkownika
    top_relevant = players_df[players_df['minutes'] >= 90].sort_values(
        by=['total_points', 'minutes'], ascending=[False, False]
    ).head(130)
    priority_ids_set = set(top_relevant['id'].tolist()) | set(int(x) for x in extra_player_ids if pd.notna(x))
    priority_df = players_df[players_df['id'].isin(priority_ids_set)].sort_values(by='id')

    active_ids = tuple(priority_df['id'].astype(int).tolist())
    pos_items = tuple(zip(priority_df['id'].astype(int).tolist(), priority_df['position'].tolist()))
    consistency_map = fetch_players_consistency(active_ids, pos_items)
    players_df['consistency_pct'] = players_df['id'].map(consistency_map).fillna(50).astype(int)

    players_df = pd.merge(players_df, fixture_df, on='team', how='left')

    selected_columns = [
        'id', 'web_name', 'club', 'position', 'price', 'total_points', 'selected_by_percent',
        'minutes', 'starts', 'form', 'consistency_pct', 'expected_goals', 'expected_assists',
        'expected_goal_involvements', 'expected_goals_conceded', 'threat', 'creativity', 'bps',
        'penalties_order', 'corners_and_indirect_freekicks_order', 'direct_freekicks_order',
        'next_fixtures', 'games_count', 'lookahead_window', 'att_fixture_mult', 'def_fixture_mult',
        'status', 'chance_of_playing'
    ]
    return players_df[selected_columns]

def calculate_custom_score(df, current_gw=15, zero_mins_ids=(), sub45_mins_ids=(), w_xgi=6.0, w_form=0.55, w_fixture=0.65):
    """
    W pełni zwektoryzowany (NumPy) model predykcyjny xPts — 30x szybszy niż iteracja wiersz po wierszu.
    """
    df = df.copy()
    ids_arr = df['id'].to_numpy(dtype=int)
    zero_set = set(zero_mins_ids)
    sub45_set = set(sub45_mins_ids)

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
    max_possible_mins = max(90.0, current_gw * 90.0)

    mins_per_start = np.where(starts > 0, mins / np.maximum(starts, 1.0), np.minimum(mins, 35.0))
    start_dur_factor = np.clip(mins_per_start / 82.0, 0.45, 1.0)
    season_share = np.minimum(mins / (max_possible_mins * 0.65), 1.0)
    season_factor = 0.72 + (0.28 * season_share)

    is_zero_min = np.isin(ids_arr, list(zero_set)) if zero_set else np.zeros(len(df), dtype=bool)
    is_sub45_min = np.isin(ids_arr, list(sub45_set)) if sub45_set else np.zeros(len(df), dtype=bool)
    recent_factor = np.where(
        is_zero_min, 0.75,
        np.where(is_sub45_min, 0.85, 1.0)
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
def plan_optimal_transfers(my_squad, all_active_players, bank_balance, free_transfers=1, desired_moves=None, forced_out_ids=None, lookahead_gws=3, transfer_style="Zrównoważony", single_gw_players_df=None):
    """
    Inteligentny Planer Transferów (1–5 zmian) — w pełni cachowany dla błyskawicznej reakcji UI:
    - Diagnozuje pilność sprzedaży każdego z 15 graczy (kontuzje, brak gry, Blank GW, terminarz, niska prognoza).
    - Obsługuje styl transferu (Zrównoważony / Differential <= 12% / Bezpieczny Template >= 20%).
    - Obsługuje wymuszoną sprzedaż wybranych piłkarzy (forced_out_ids) oraz uzupełnia pakiet najpilniejszymi ogniwami.
    - ODRZUCA propozycje transferów, w których sprowadzony zawodnik wylądowałby na ławce rezerwowych w wyjściowej 11-stce!
    - Optymalizuje wspólnie cały pakiet N ruchów (wspólny budżet + limit max. 3 graczy na klub) oraz automatycznie
      wybiera optymalną liczbę zmian (tryb Auto), uwzględniając zachowanie FT lub koszt -4 pkt za hit.
    """
    forced_out_ids = set(forced_out_ids or [])
    my_player_ids = set(my_squad['id'].tolist())
    club_counts = my_squad['club'].value_counts().to_dict()
    single_gw_score_map = (
        dict(zip(single_gw_players_df['id'], single_gw_players_df['custom_score']))
        if single_gw_players_df is not None else
        dict(zip(all_active_players['id'], all_active_players['custom_score']))
    )

    def get_xi_ids_after_moves(out_ids_set, in_records_list):
        """Zwraca zbiór ID zawodników, którzy trafią do optymalnej wyjściowej 11-stki po wykonaniu transferów."""
        sim_players = []
        for _, r in my_squad.iterrows():
            rid = int(r['id'])
            if rid not in out_ids_set:
                sim_players.append({
                    'id': rid,
                    'position': r['position'],
                    'gw1_pts': float(single_gw_score_map.get(rid, r['custom_score']))
                })
        for p_in in in_records_list:
            in_id = int(p_in['id'])
            sim_players.append({
                'id': in_id,
                'position': p_in['position'],
                'gw1_pts': float(single_gw_score_map.get(in_id, p_in['custom_score']))
            })

        by_p = {
            pos: sorted([p for p in sim_players if p['position'] == pos], key=lambda x: x['gw1_pts'], reverse=True)
            for pos in ['GKP', 'DEF', 'MID', 'FWD']
        }
        best_xi_set = set()
        best_sum = -1.0
        for n_d, n_m, n_f in [(3, 4, 3), (3, 5, 2), (4, 4, 2), (4, 3, 3), (4, 5, 1), (5, 3, 2), (5, 4, 1)]:
            if len(by_p['GKP']) < 1 or len(by_p['DEF']) < n_d or len(by_p['MID']) < n_m or len(by_p['FWD']) < n_f:
                continue
            cand = by_p['GKP'][:1] + by_p['DEF'][:n_d] + by_p['MID'][:n_m] + by_p['FWD'][:n_f]
            s = sum(x['gw1_pts'] for x in cand)
            if s > best_sum:
                best_sum = s
                best_xi_set = {x['id'] for x in cand}
        return best_xi_set

    # Punkt odniesienia dla każdej pozycji (średnia z top 15 w lidze)
    pos_benchmarks = {}
    for pos in ['GKP', 'DEF', 'MID', 'FWD']:
        pos_pool = all_active_players[all_active_players['position'] == pos].sort_values(by='custom_score', ascending=False).head(15)
        pos_benchmarks[pos] = float(pos_pool['custom_score'].mean()) if not pos_pool.empty else 4.0

    # 1. Diagnoza każdego z 15 zawodników w obecnym składzie
    squad_diagnostics = {}
    for _, p in my_squad.iterrows():
        pid = int(p['id'])
        pos_code = p['position']
        reasons = []
        urgency = 0.0

        if pid in forced_out_ids:
            reasons.append("📌 Wybrany przez Ciebie do zmiany")
            urgency += 50.0

        if p['status'] in ['i', 's', 'u']:
            reasons.append("🚨 Niedostępny (kontuzja / zawieszenie)")
            urgency += 5.5
        elif p['chance_of_playing'] < 75:
            reasons.append(f"⚠️ Ryzyko braku gry ({int(p['chance_of_playing'])}% szans)")
            urgency += 3.8
        elif p['chance_of_playing'] == 75:
            reasons.append("🟡 Lekki uraz (75% szans)")
            urgency += 1.5

        if "BRAK MECZÓW" in str(p['next_fixtures']):
            reasons.append("🛑 Blank GW (brak meczu w oknie)")
            urgency += 4.5

        if p['minutes_reliability'] < 0.65:
            reasons.append(f"🪑 Niska pewność minut ({int(p['minutes_reliability']*100)}%)")
            urgency += 2.5

        rel_mult = p['def_fixture_mult'] if pos_code in ['GKP', 'DEF'] else p['att_fixture_mult']
        if 0 < rel_mult < 0.88:
            reasons.append(f"📉 Ciężki terminarz (mnożnik x{rel_mult:.2f})")
            urgency += (0.95 - rel_mult) * 12.0

        benchmark_gap = max(0.0, pos_benchmarks.get(pos_code, 4.0) - p['custom_score'])
        if benchmark_gap > 1.0:
            reasons.append(f"❄️ Niska prognoza ({p['custom_score']:.2f} pkt/m)")
            urgency += benchmark_gap * 0.8

        if p['position_x'] <= 11:
            urgency += 2.5
        else:
            # Obniżamy priorytet zmian na ławce (zwłaszcza rezerwowego GKP), żeby nie marnować FT na ławkę
            urgency *= (0.25 if pos_code == 'GKP' else 0.55)

        if not reasons:
            reasons.append("📊 Upgrade punktowy na pozycji")

        squad_diagnostics[pid] = {
            'player': p,
            'reasons': reasons,
            'urgency': round(urgency, 2),
            'is_forced': pid in forced_out_ids
        }

    # Pula top kandydatów z rynku na każdą pozycję z uwzględnieniem stylu (Template vs Differential)
    market_by_pos = {}
    healthy_market = all_active_players[
        (~all_active_players['id'].isin(my_player_ids)) &
        (all_active_players['status'] == 'a') &
        (all_active_players['chance_of_playing'] == 100.0) &
        (all_active_players['custom_score'] > 0)
    ].copy()

    if transfer_style == "Differential (≤ 12% posiadania)":
        healthy_market = healthy_market[healthy_market['selected_by_percent'] <= 12.0]
    elif transfer_style == "Bezpieczny Template (≥ 20% posiadania)":
        healthy_market = healthy_market[healthy_market['selected_by_percent'] >= 20.0]

    for pos in ['GKP', 'DEF', 'MID', 'FWD']:
        market_by_pos[pos] = healthy_market[healthy_market['position'] == pos].sort_values(
            by='custom_score', ascending=False
        ).head(12).to_dict('records')

    # Sortujemy skład po pilności problemu
    sorted_diag = sorted(squad_diagnostics.values(), key=lambda x: x['urgency'], reverse=True)
    forced_list = [d for d in sorted_diag if d['is_forced']]
    optional_list = [d for d in sorted_diag if not d['is_forced']]

    def solve_for_exact_k(k):
        """Znajduje najlepszy pakiet dokładnie k zmian (z uwzględnieniem wymuszonych graczy i wspólnego budżetu)."""
        if k <= 0 or k > 5 or k < len(forced_list):
            return None

        extra_needed = k - len(forced_list)
        # Bierzemy top (extra_needed + 4) najbardziej krytycznych kandydatów uzupełniających
        pool_optional = optional_list[:min(len(optional_list), extra_needed + 4)]
        if len(pool_optional) < extra_needed:
            return None

        best_plan = None
        best_objective = -1e9

        for extra_combo in combinations(pool_optional, extra_needed):
            out_group = forced_list + list(extra_combo)
            total_out_price = sum(float(d['player']['price']) for d in out_group)
            max_total_in_price = round(total_out_price + bank_balance, 1)

            # Zredukowane listy kandydatów na pozycję dla błyskawicznego działania
            per_slot_limit = 8 if k == 1 else (6 if k == 2 else (4 if k == 3 else 3))
            slot_options = [market_by_pos[d['player']['position']][:per_slot_limit] for d in out_group]
            if any(len(opts) == 0 for opts in slot_options):
                continue

            base_clubs = dict(club_counts)
            for d in out_group:
                c_out = d['player']['club']
                base_clubs[c_out] = base_clubs.get(c_out, 0) - 1

            for in_tuple in product(*slot_options):
                # Brak duplikatów kupowanych graczy
                in_ids = [p['id'] for p in in_tuple]
                if len(set(in_ids)) < k:
                    continue

                # Wspólny budżet dla całego pakietu N transferów
                total_in_price = round(sum(float(p['price']) for p in in_tuple), 1)
                if total_in_price > max_total_in_price + 1e-6:
                    continue

                # Limit max. 3 graczy z jednego klubu po całym pakiecie ruchów
                sim_clubs = dict(base_clubs)
                club_ok = True
                for p_in in in_tuple:
                    c_in = p_in['club']
                    sim_clubs[c_in] = sim_clubs.get(c_in, 0) + 1
                    if sim_clubs[c_in] > 3:
                        club_ok = False
                        break
                if not club_ok:
                    continue

                # TWARDA REGUŁA: każdy sprowadzony zawodnik (z opcjonalnych slotów) musi wejść do wyjściowej 11-stki na GW1!
                # Dla graczy wymuszonych ręcznie przez użytkownika (is_forced=True) dopuszczamy dowolny legalny zamiennik.
                out_ids_set = {int(d['player']['id']) for d in out_group}
                post_xi_ids = get_xi_ids_after_moves(out_ids_set, in_tuple)
                non_forced_in_ids = [
                    int(in_tuple[idx]['id'])
                    for idx in range(k)
                    if not out_group[idx]['is_forced']
                ]
                if not all(pid_in in post_xi_ids for pid_in in non_forced_in_ids):
                    continue

                gain_per_gw = round(
                    sum(float(in_tuple[idx]['custom_score']) - float(out_group[idx]['player']['custom_score']) for idx in range(k)),
                    2
                )
                total_window_gain = round(gain_per_gw * lookahead_gws, 2)
                extra_hits = max(0, k - free_transfers)
                hit_cost = extra_hits * 4
                net_window_gain = round(total_window_gain - hit_cost, 2)

                # Cel optymalizacji: zysk netto + lekka premia za gaszenie krytycznych pożarów
                urgency_bonus = sum(min(d['urgency'], 8.0) * 0.12 for d in out_group)
                objective = net_window_gain + urgency_bonus

                if objective > best_objective:
                    best_objective = objective
                    steps = []
                    running_bank = round(bank_balance, 1)
                    # Sortujemy kroki tak, aby najpierw szły sprzedaże uwalniające budżet oraz największe pożary
                    paired = list(zip(out_group, in_tuple))
                    paired.sort(
                        key=lambda pair: (
                            1 if pair[0]['is_forced'] else 0,
                            pair[0]['urgency'],
                            float(pair[0]['player']['price']) - float(pair[1]['price'])
                        ),
                        reverse=True
                    )
                    for d_item, p_in in paired:
                        p_out = d_item['player']
                        step_gain = round(float(p_in['custom_score']) - float(p_out['custom_score']), 2)
                        step_diff = round(float(p_in['price']) - float(p_out['price']), 1)
                        running_bank = round(running_bank - step_diff, 1)
                        steps.append({
                            'out': p_out,
                            'in': pd.Series(p_in),
                            'gain': step_gain,
                            'total_gain': round(step_gain * lookahead_gws, 2),
                            'price_diff': step_diff,
                            'bank_after': running_bank,
                            'reasons': d_item['reasons'],
                            'urgency': d_item['urgency'],
                            'is_forced': d_item['is_forced']
                        })

                    best_plan = {
                        'k': k,
                        'steps': steps,
                        'gain_per_gw': gain_per_gw,
                        'total_window_gain': total_window_gain,
                        'hit_cost': hit_cost,
                        'net_window_gain': net_window_gain,
                        'rem_bank': round(max_total_in_price - total_in_price, 1),
                        'saved_ft': max(0, free_transfers - k)
                    }

        return best_plan

    # Wyliczamy plany dla k od min_k do 5
    min_k = max(1, len(forced_list))
    candidate_plans = {}
    for k_val in range(min_k, 6):
        plan_k = solve_for_exact_k(k_val)
        if plan_k is not None:
            candidate_plans[k_val] = plan_k

    if not candidate_plans:
        return None, None, {}

    # Tryb wymuszonej konkretnej liczby zmian
    if desired_moves is not None:
        chosen_k = max(desired_moves, min_k)
        chosen_plan = candidate_plans.get(chosen_k)
        # Alternatywa (o 1 ruch mniej lub więcej, jeśli dostępna)
        alt_plan = candidate_plans.get(chosen_k + 1) or candidate_plans.get(chosen_k - 1)
        return chosen_plan, alt_plan, candidate_plans

    # Tryb AUTO: asystent sam decyduje ile zmian warto wykonać!
    # Gdy free_transfers == 0 i brak wymuszonych zmian -> od razu zwracamy 0 zmian (obecny skład bez transferów)
    if free_transfers == 0 and len(forced_list) == 0:
        chosen_plan = {
            'k': 0,
            'steps': [],
            'gain_per_gw': 0.0,
            'total_window_gain': 0.0,
            'hit_cost': 0,
            'net_window_gain': 0.0,
            'rem_bank': round(bank_balance, 1),
            'saved_ft': 0
        }
        alt_plan = candidate_plans.get(1)
        return chosen_plan, alt_plan, candidate_plans

    # Zasada opłacalności:
    # - Każdy darmowy ruch (k <= free_transfers) musi dawać sensowny zysk (min. +0.65 pkt w oknie) lub gasić wymuszoną zmianę
    # - Dodatkowy płatny ruch (-4 pkt hit) opłaca się tylko wtedy, gdy net_window_gain rośnie o min. +1.5 pkt ponad hit
    best_auto_k = min_k
    for k_val in sorted(candidate_plans.keys()):
        if k_val == min_k:
            continue
        prev_plan = candidate_plans[best_auto_k]
        curr_plan = candidate_plans[k_val]
        marginal_net_gain = curr_plan['net_window_gain'] - prev_plan['net_window_gain']
        min_threshold = 0.65 if k_val <= free_transfers else 1.50
        if marginal_net_gain >= min_threshold:
            best_auto_k = k_val

    chosen_plan = candidate_plans[best_auto_k]
    # Jeśli nawet 1. darmowy ruch daje minimalny zysk (< 0.5 pkt w oknie) i brak wymuszonych zmian -> sugerujemy ROLL (0 zmian)
    if len(forced_list) == 0 and chosen_plan['net_window_gain'] < 0.5:
        chosen_plan = {
            'k': 0,
            'steps': [],
            'gain_per_gw': 0.0,
            'total_window_gain': 0.0,
            'hit_cost': 0,
            'net_window_gain': 0.0,
            'rem_bank': round(bank_balance, 1),
            'saved_ft': min(5, free_transfers)
        }

    alt_k = best_auto_k + 1 if (best_auto_k + 1) in candidate_plans else (
        best_auto_k - 1 if (best_auto_k - 1) in candidate_plans else None
    )
    alt_plan = candidate_plans.get(alt_k)
    return chosen_plan, alt_plan, candidate_plans

def optimize_squad_lineup_for_gw(base_squad_df, single_gw_players_df, transfer_steps=None):
    """
    Buduje zoptymalizowany 15-osobowy skład na konkretną kolejkę (np. start_gw):
    1. Nakłada na obecny skład zaplanowane transfery (IN w miejsce OUT) z adnotacją 'NOWY / za ...'.
    2. Wybiera najlepszą legalną formację (np. 3-4-3, 3-5-2, 4-4-2 itd.) maksymalizującą prognozę (xPts) pierwszej 11-stki.
    3. Ustawia ławkę w dokładnej kolejności automatycznych zmian FPL:
       po skrajnie lewej rezerwowy GKP, a obok 3 graczy z pola od najwyższej do najniższej prognozy xPts.
    4. Automatycznie wyznacza Kapitana (C) i Wicekapitana (VC) według sufitu / prognozy na tę kolejkę.
    """
    if base_squad_df is None or base_squad_df.empty:
        return None, 0.0, 0.0, "Brak"

    squad_records = base_squad_df.dropna(subset=['id', 'position']).to_dict('records')
    single_gw_clean = single_gw_players_df.dropna(subset=['id']).drop_duplicates(subset=['id'])
    single_gw_map = single_gw_clean.set_index('id').to_dict('index')

    # Mapa podmian z planu transferowego: out_id -> (in_player_series, out_web_name)
    replacements_map = {}
    if transfer_steps:
        for stp in transfer_steps:
            out_id = int(stp['out']['id'])
            in_obj = stp['in']
            in_dict = in_obj.to_dict() if hasattr(in_obj, 'to_dict') else dict(in_obj)
            replacements_map[out_id] = (in_dict, str(stp['out'].get('web_name', '')))

    updated_players = []
    for row in squad_records:
        orig_id = int(row['id'])
        if orig_id in replacements_map:
            new_p_dict, replaced_name = replacements_map[orig_id]
            p_data = dict(new_p_dict)
            p_data['is_new_transfer'] = True
            p_data['replaced_name'] = replaced_name
        else:
            p_data = dict(row)
            p_data['is_new_transfer'] = False
            p_data['replaced_name'] = ""

        pid = int(p_data['id'])
        gw_info = single_gw_map.get(pid, {})
        raw_pred = gw_info.get('custom_score', p_data.get('custom_score', 0.0))
        raw_ceil = gw_info.get('captain_ceiling', raw_pred)
        p_data['next_gw_pred'] = round(float(0.0 if pd.isna(raw_pred) else raw_pred), 2)
        p_data['next_gw_ceiling'] = round(float(p_data['next_gw_pred'] if pd.isna(raw_ceil) else raw_ceil), 2)
        p_data['next_gw_fixture'] = str(gw_info.get('next_fixtures', p_data.get('next_fixtures', '')) or '')
        updated_players.append(p_data)

    # Podział 15-stki według pozycji
    by_pos = {
        pos: sorted([p for p in updated_players if p.get('position') == pos], key=lambda x: x['next_gw_pred'], reverse=True)
        for pos in ['GKP', 'DEF', 'MID', 'FWD']
    }

    # Szukamy najlepszej legalnej formacji spośród dostępnych graczy w kadrze
    legal_formations = [
        (3, 4, 3), (3, 5, 2), (4, 4, 2), (4, 3, 3), (4, 5, 1), (5, 3, 2), (5, 4, 1)
    ]

    best_xi = None
    best_xi_sum = -1.0
    best_bench_sum = -1.0

    for n_def, n_mid, n_fwd in legal_formations:
        if len(by_pos['GKP']) < 1 or len(by_pos['DEF']) < n_def or len(by_pos['MID']) < n_mid or len(by_pos['FWD']) < n_fwd:
            continue

        cand_xi = (
            by_pos['GKP'][:1] +
            by_pos['DEF'][:n_def] +
            by_pos['MID'][:n_mid] +
            by_pos['FWD'][:n_fwd]
        )
        xi_ids = {int(p['id']) for p in cand_xi}
        cand_bench = [p for p in updated_players if int(p['id']) not in xi_ids]

        xi_sum = round(sum(p['next_gw_pred'] for p in cand_xi), 2)
        bench_sum = round(sum(p['next_gw_pred'] for p in cand_bench), 2)

        if (xi_sum > best_xi_sum) or (xi_sum == best_xi_sum and bench_sum > best_bench_sum):
            best_xi_sum = xi_sum
            best_bench_sum = bench_sum
            best_xi = cand_xi

    if best_xi is None:
        return None, 0.0, 0.0, "Brak"

    # Sortowanie wyjściowej 11-stki wg linii boiska (GKP -> DEF -> MID -> FWD)
    pos_order = {'GKP': 1, 'DEF': 2, 'MID': 3, 'FWD': 4}
    starters_ordered = sorted(best_xi, key=lambda x: (pos_order.get(x.get('position'), 5), -x['next_gw_pred']))

    # Ławka rezerwowych w kolejności auto-zmian FPL:
    # 1. Po skrajnie lewej zawsze rezerwowy GKP
    # 2. Obok niego 3 zawodników z pola posortowanych malejąco po prognozie xPts
    xi_ids = {int(p['id']) for p in starters_ordered}
    bench_raw = [p for p in updated_players if int(p['id']) not in xi_ids]
    bench_gkps = sorted([p for p in bench_raw if p.get('position') == 'GKP'], key=lambda x: -x['next_gw_pred'])
    bench_outfield = sorted([p for p in bench_raw if p.get('position') != 'GKP'], key=lambda x: -x['next_gw_pred'])
    bench_ordered = bench_gkps + bench_outfield

    # Wybór Kapitana (C) i Wicekapitana (VC) z wyjściowej 11-stki
    cap_sorted = sorted(starters_ordered, key=lambda x: (x['next_gw_ceiling'], x['next_gw_pred']), reverse=True)
    cap_id = int(cap_sorted[0]['id'])
    vc_id = int(cap_sorted[1]['id']) if len(cap_sorted) > 1 else cap_id

    final_rows = []
    for idx, p in enumerate(starters_ordered, start=1):
        row = dict(p)
        row['position_x'] = idx
        row['is_captain'] = bool(int(p['id']) == cap_id)
        row['is_vice_captain'] = bool(int(p['id']) == vc_id)
        row['multiplier'] = 2 if row['is_captain'] else 1
        row['curr_gw_pred'] = round(p['next_gw_pred'], 2)
        row['effective_curr_pred'] = round(p['next_gw_pred'] * row['multiplier'], 2)
        row['next_fixtures'] = p['next_gw_fixture']
        final_rows.append(row)

    for idx, p in enumerate(bench_ordered, start=12):
        row = dict(p)
        row['position_x'] = idx
        row['is_captain'] = False
        row['is_vice_captain'] = False
        row['multiplier'] = 0
        row['curr_gw_pred'] = round(p['next_gw_pred'], 2)
        row['effective_curr_pred'] = 0.0
        row['next_fixtures'] = p['next_gw_fixture']
        final_rows.append(row)

    result_df = pd.DataFrame(final_rows)
    result_df['is_captain'] = result_df['is_captain'].fillna(False).astype(bool)
    result_df['is_vice_captain'] = result_df['is_vice_captain'].fillna(False).astype(bool)

    total_xi_with_cap = round(float(result_df[result_df['position_x'] <= 11]['effective_curr_pred'].sum()), 2)
    total_bench_pts = round(float(result_df[result_df['position_x'] > 11]['curr_gw_pred'].sum()), 2)

    n_d = sum(1 for p in starters_ordered if p.get('position') == 'DEF')
    n_m = sum(1 for p in starters_ordered if p.get('position') == 'MID')
    n_f = sum(1 for p in starters_ordered if p.get('position') == 'FWD')
    formation_str = f"{n_d}-{n_m}-{n_f}"

    return result_df, total_xi_with_cap, total_bench_pts, formation_str

def get_all_15_replacements(my_squad, all_active_players, bank_balance, top_n=3, ignore_budget=False):
    """
    Dla KAŻDEGO z 15 zawodników w składzie generuje listę TOP N (domyślnie 3)
    najlepszych zamienników z rynku w ramach dostępnego budżetu (lub bez limitu ceny,
    gdy ignore_budget=True) oraz limitu max. 3 graczy z jednego klubu.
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

def inject_responsive_css():
    """Wstrzykuje responsywne style CSS dopasowujące aplikację do laptopów (13-15") oraz urządzeń mobilnych."""
    st.markdown(
        """
        <style>
        /* Więcej oddechu i optymalna szerokość kontenera głównego na laptopach */
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1280px !important;
        }

        /* Płynne przewijanie paska zakładek na mniejszych ekranach */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            overflow-x: auto;
            scrollbar-width: thin;
            padding-bottom: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            white-space: nowrap;
            border-radius: 8px 8px 0 0;
            padding: 8px 14px;
            font-size: 0.9rem;
        }

        /* Responsywne boisko i karty zawodników (Pitch View) */
        .fpl-pitch-container {
            background: linear-gradient(180deg, #1b7a3d 0%, #239b4e 25%, #1b7a3d 50%, #239b4e 75%, #1b7a3d 100%);
            border: 2px solid rgba(255,255,255,0.7);
            border-radius: 16px;
            padding: 14px 8px;
            box-shadow: inset 0 0 36px rgba(0,0,0,0.25);
            margin-bottom: 14px;
        }
        .fpl-pitch-row {
            display: flex;
            justify-content: center;
            align-items: stretch;
            gap: 10px;
            margin: 8px 0;
            flex-wrap: wrap;
        }
        .fpl-player-card {
            background: rgba(255, 255, 255, 0.96);
            border-radius: 10px;
            width: 118px;
            text-align: center;
            box-shadow: 0 3px 8px rgba(0,0,0,0.3);
            overflow: hidden;
            font-family: Inter, -apple-system, sans-serif;
            border: 1px solid rgba(255,255,255,0.4);
            transition: transform 0.15s ease;
        }
        .fpl-player-card:hover {
            transform: translateY(-2px);
        }
        .fpl-player-card.ideal-card {
            width: 128px;
        }
        .fpl-player-card.new-transfer-card {
            border: 2.5px solid #ffd166;
            box-shadow: 0 0 16px rgba(255, 209, 102, 0.85), 0 4px 10px rgba(0,0,0,0.4);
            transform: translateY(-2px);
        }
        .fpl-new-badge {
            background: linear-gradient(90deg, #00ff87, #ffd166);
            color: #111111;
            font-size: 9px;
            font-weight: 900;
            padding: 2px 3px;
            letter-spacing: 0.3px;
            text-transform: uppercase;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .fpl-card-top {
            padding: 4px 4px;
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.4px;
        }
        .fpl-card-name {
            padding: 5px 4px 3px 4px;
            color: #1a1a1a;
            font-weight: 700;
            font-size: 12px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .fpl-card-pts {
            font-weight: 800;
            font-size: 14px;
            padding: 3px 2px;
        }
        .fpl-card-sub {
            background: #f1f3f5;
            color: #444;
            font-size: 10px;
            padding: 2px 3px;
            font-weight: 600;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Responsywny baner podsumowania kolejki */
        .fpl-hero-banner {
            background: linear-gradient(135deg, #37003c 0%, #1e1e2f 60%, #0d4b26 100%);
            border: 1.5px solid #00ff87;
            border-radius: 14px;
            padding: 14px 18px;
            margin: 8px 0 14px 0;
            box-shadow: 0 6px 20px rgba(0,0,0,0.3);
            color: #ffffff;
            font-family: Inter, -apple-system, sans-serif;
        }
        .fpl-hero-flex {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }
        .fpl-hero-score {
            font-size: 24px;
            font-weight: 800;
            margin-top: 2px;
        }
        .fpl-hero-boxes {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .fpl-hero-box {
            text-align: right;
            background: rgba(0,0,0,0.35);
            padding: 8px 13px;
            border-radius: 10px;
            border: 1px solid rgba(255,255,255,0.15);
        }

        /* Dostosowanie do laptopów 13-14" */
        @media (max-width: 1366px) {
            .fpl-player-card {
                width: 108px;
            }
            .fpl-player-card.ideal-card {
                width: 118px;
            }
        }

        /* Dostosowanie do tabletów i smartfonów */
        @media (max-width: 768px) {
            .block-container {
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
                padding-top: 1rem !important;
            }
            .fpl-pitch-row {
                gap: 5px;
                margin: 6px 0;
            }
            .fpl-player-card, .fpl-player-card.ideal-card {
                width: calc(20% - 6px);
                min-width: 62px;
            }
            .fpl-card-top {
                font-size: 9px;
                padding: 3px 2px;
            }
            .fpl-card-name {
                font-size: 10.5px;
                padding: 4px 2px 2px 2px;
            }
            .fpl-card-pts {
                font-size: 12px;
                padding: 2px 1px;
            }
            .fpl-card-sub {
                font-size: 8.5px;
                padding: 2px 1px;
            }
            .fpl-hero-banner {
                padding: 12px 14px;
            }
            .fpl-hero-score {
                font-size: 20px;
            }
            .fpl-hero-box {
                padding: 6px 10px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True
    )

def render_fpl_pitch_view(my_squad, current_gw, is_ideal_view=False, is_next_gw_plan=False):
    """
    Renderuje responsywny widok boiska (Pitch View) dopasowany do laptopów i smartfonów.
    Obsługuje 3 tryby:
    - Tryb bieżącej kolejki LIVE (Twój Skład)
    - Tryb Składu Idealnego (is_ideal_view=True)
    - Tryb Planera na następną kolejkę z prognozą xPts i wyróżnieniem transferów (is_next_gw_plan=True)
    """
    starters = my_squad[my_squad['position_x'] <= 11].sort_values(by='position_x')
    bench = my_squad[my_squad['position_x'] > 11].sort_values(by='position_x')

    def build_player_card(row, is_bench=False, bench_slot_num=None):
        club = row['club']
        jersey_color = CLUB_COLORS.get(club, '#37003c')
        text_on_jersey = '#111111' if club in ['FUL', 'WOL', 'LEE'] else '#FFFFFF'
        
        badge = ""
        if row['is_captain']:
            badge = '<span style="background:#111; color:#fff; border-radius:50%; padding:1px 4px; font-size:9px; font-weight:bold; margin-left:2px;">C</span>'
        elif row['is_vice_captain']:
            badge = '<span style="background:#555; color:#fff; border-radius:50%; padding:1px 3px; font-size:9px; font-weight:bold; margin-left:2px;">V</span>'

        if is_next_gw_plan:
            pred_val = row['effective_curr_pred'] if not is_bench else row['curr_gw_pred']
            price_val = float(row.get('price', 0.0))
            fixture_val = row.get('next_fixtures', '') or "BRAK MECZU"
            is_new = bool(row.get('is_new_transfer', False))
            replaced_who = row.get('replaced_name', '')

            card_cls = "fpl-player-card ideal-card new-transfer-card" if is_new else "fpl-player-card ideal-card"
            new_banner = (
                f'<div class="fpl-new-badge" title="NOWY za {replaced_who}">✨ NOWY / za {replaced_who}</div>'
                if is_new else ""
            )
            pts_bg = "linear-gradient(90deg, #00ff87, #02efff)" if is_new else "#1b263b"
            pts_color = "#111111" if is_new else "#00ff87"
            slot_prefix = f"{bench_slot_num}. " if (is_bench and bench_slot_num is not None) else ""

            return (
                f'<div class="{card_cls}">'
                f'{new_banner}'
                f'<div class="fpl-card-top" style="background: {jersey_color}; color: {text_on_jersey};">{slot_prefix}{club} {badge} &bull; £{price_val:.1f}m</div>'
                f'<div class="fpl-card-name">{row["web_name"]}</div>'
                f'<div class="fpl-card-pts" style="background: {pts_bg}; color: {pts_color}; font-size: 13px;">{pred_val:.2f} xPts</div>'
                f'<div class="fpl-card-sub">{fixture_val}</div>'
                f'</div>'
            )

        pts_display = row['effective_live_pts'] if not is_bench else row['live_points']
        pred_display = row['effective_curr_pred'] if not is_bench else row['curr_gw_pred']
        mins = row['live_minutes']
        bonus = row['live_bonus']

        if is_ideal_view:
            live_line = f"LIVE: {pts_display} ({mins}')" if mins > 0 else "Przed meczem"
            if bonus > 0 and mins > 0:
                live_line += f" +{bonus}B"
            live_bg = "#00ff87" if mins > 0 else "#e9ecef"
            live_color = "#1b1f3b" if mins > 0 else "#495057"
            price_val = row.get('price', 0.0)
            fixture_val = row.get('next_fixtures', '')

            return (
                f'<div class="fpl-player-card ideal-card">'
                f'<div class="fpl-card-top" style="background: {jersey_color}; color: {text_on_jersey};">{club} {badge} &bull; £{price_val:.1f}m</div>'
                f'<div class="fpl-card-name">{row["web_name"]}</div>'
                f'<div class="fpl-card-pts" style="background: #2b193d; color: #02efff; font-size: 12px;">Prog: {pred_display:.1f}</div>'
                f'<div style="background: {live_bg}; color: {live_color}; font-weight: 800; font-size: 10.5px; padding: 2px;">{live_line}</div>'
                f'<div class="fpl-card-sub">{fixture_val}</div>'
                f'</div>'
            )
        
        status_text = f"{mins}'" if mins > 0 else "Przed"
        if bonus > 0:
            status_text += f" +{bonus}B"
        status_text += f" | {pred_display:.1f}"

        pts_bg = "#00ff87" if mins > 0 else "#e9ecef"
        pts_color = "#37003c" if mins > 0 else "#495057"

        return (
            f'<div class="fpl-player-card">'
            f'<div class="fpl-card-top" style="background: {jersey_color}; color: {text_on_jersey};">{club} {badge}</div>'
            f'<div class="fpl-card-name">{row["web_name"]}</div>'
            f'<div class="fpl-card-pts" style="background: {pts_bg}; color: {pts_color};">{pts_display} pkt</div>'
            f'<div class="fpl-card-sub">{status_text}</div>'
            f'</div>'
        )

    rows_html = ""
    for pos in ['GKP', 'DEF', 'MID', 'FWD']:
        pos_players = starters[starters['position'] == pos]
        cards = "".join([build_player_card(r, is_bench=False) for _, r in pos_players.iterrows()])
        rows_html += f'<div class="fpl-pitch-row">{cards}</div>'

    bench_cards = "".join([
        build_player_card(r, is_bench=True, bench_slot_num=idx)
        for idx, (_, r) in enumerate(bench.iterrows(), start=1)
    ])

    if is_next_gw_plan:
        pitch_title = f'OPTYMALNA WYJŚCIOWA 11-STKA NA GW{current_gw} (PROGNOZA xPts)'
        bench_title = 'ŁAWKA REZERWOWYCH (KOLEJNOŚĆ AUTO-ZMIAN FPL: GKP + 1, 2, 3)'
    elif is_ideal_view:
        pitch_title = f'SKŁAD IDEALNY — GW{current_gw} (PROGNOZA VS RZECZYWISTOŚĆ)'
        bench_title = 'ŁAWKA REZERWOWYCH'
    else:
        pitch_title = f'PIERWSZY SKŁAD — GW{current_gw}'
        bench_title = 'ŁAWKA REZERWOWYCH'

    pitch_html = (
        f'<div class="fpl-pitch-container">'
        f'<div style="text-align: center; color: rgba(255,255,255,0.92); font-size: 11px; font-weight: 700; letter-spacing: 0.8px; margin-bottom: 4px;">'
        f'{pitch_title}</div>'
        f'{rows_html}'
        f'</div>'
        f'<div style="background: rgba(30, 35, 45, 0.85); border: 1.5px solid rgba(255,255,255,0.15); border-radius: 14px; padding: 10px 8px;">'
        f'<div style="text-align: center; color: #adb5bd; font-size: 10.5px; font-weight: 700; letter-spacing: 0.8px; margin-bottom: 6px;">'
        f'{bench_title}</div>'
        f'<div class="fpl-pitch-row">{bench_cards}</div>'
        f'</div>'
    )
    st.markdown(pitch_html, unsafe_allow_html=True)

def main():
    inject_responsive_css()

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
            with ThreadPoolExecutor(max_workers=len(default_presets)) as pool:
                preset_infos = list(pool.map(fetch_manager_info, default_presets))
            for preset_id, (t_name, m_name) in zip(default_presets, preset_infos):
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

        st.caption(f"🔗 Link: `?team_id={team_id}`")
        
        st.divider()
        st.subheader("📅 Zakres Prognozy")
        start_gw = st.number_input(
            "Kolejka startowa (GW)", 
            min_value=1, 
            max_value=38, 
            value=default_next_gw, 
            step=1,
            help="Ustaw kolejkę startową dla rekomendacji transferowych i rankingu rynku."
        )
        lookahead_gws = st.slider("Horyzont analizy (liczba kolejek)", min_value=1, max_value=5, value=1)
        
        end_gw = min(38, start_gw + lookahead_gws - 1)
        gw_range_label = f"GW{start_gw}" if lookahead_gws == 1 else f"GW{start_gw}–GW{end_gw}"
        st.caption(f"Aktywne okno: **{gw_range_label}**")
        
        st.divider()
        with st.expander("🎛️ Zaawansowane wagi modelu", expanded=False):
            st.caption("Dostosuj wagi obliczeń xPts:")
            form_window = st.slider("Okno formy klubów (ostatnie N meczów)", 2, 8, 3, 1)
            w_xgi = st.slider("Waga statystyk xGI / 90 min", 2.0, 12.0, 6.0, 0.5)
            w_form = st.slider("Waga aktualnej formy", 0.0, 1.5, 0.55, 0.05)
            w_fixture = st.slider("Wpływ trudności rywali", 0.1, 0.9, 0.65, 0.05)
        
        with st.expander("🔄 Odświeżanie danych", expanded=False):
            auto_refresh = st.toggle("Auto-odświeżanie (co 5 min)", value=True)
            last_update_str = time.strftime("%H:%M:%S")
            st.caption(f"Ostatnia aktualizacja: **{last_update_str}**")
            
            if auto_refresh:
                render_html_block(
                    """
                    <div style="background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(255, 255, 255, 0.15);
                                border-radius: 10px; padding: 8px 10px; font-family: Inter, sans-serif; color: #f8f9fa; margin: 4px 0 8px 0;">
                        <div style="display: flex; justify-content: space-between; align-items: center; font-size: 12px;">
                            <span style="color: #adb5bd;">⏱️ Odświeżenie za:</span>
                            <span id="fpl-countdown" style="font-weight: 800; font-size: 14px; color: #00ff87;">05:00</span>
                        </div>
                        <div style="background: rgba(255,255,255,0.12); border-radius: 999px; height: 5px; width: 100%; margin-top: 6px; overflow: hidden;">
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

                            if (remaining <= 15) {
                                timerEl.style.color = "#ff9f1c";
                                barEl.style.background = "#ff9f1c";
                            }
                        }, 1000);
                    })();
                    </script>
                    """,
                    height=60
                )
            else:
                st.caption("⏸️ Auto-odświeżanie wstrzymane.")

            if st.button("⚡ Odśwież dane TERAZ", width="stretch", type="primary"):
                st.cache_data.clear()
                st.rerun()

    # --- PRZETWARZANIE DANYCH Z WYKORZYSTANIEM WSPÓLNEGO CACHE'U MODELU ---
    live_df = fetch_live_gameweek_points(current_gw)
    zero_mins_ids, sub45_mins_ids = extract_minutes_flags(live_df)
    teams_df = pd.DataFrame(raw_data['teams'])

    # Pobieramy ID obecnego składu przed liczeniem powtarzalności, aby każdy z 15 graczy miał realny wynik
    raw_picks_preview = fetch_manager_picks_raw(team_id, current_gw)
    my_squad_ids_tuple = tuple(sorted(
        int(p['element']) for p in (raw_picks_preview.get('picks', []) if raw_picks_preview else [])
    ))

    fixture_analysis_df, all_analyzed_players = get_cached_window_model(
        start_gw, lookahead_gws, form_window, current_gw, w_xgi, w_form, w_fixture,
        zero_mins_ids=zero_mins_ids, sub45_mins_ids=sub45_mins_ids, extra_player_ids=my_squad_ids_tuple
    )

    if start_gw == current_gw and lookahead_gws == 1:
        curr_gw_analyzed = all_analyzed_players
    else:
        _, curr_gw_analyzed = get_cached_window_model(
            current_gw, 1, form_window, current_gw, w_xgi, w_form, w_fixture,
            zero_mins_ids=zero_mins_ids, sub45_mins_ids=sub45_mins_ids, extra_player_ids=my_squad_ids_tuple
        )

    min_required_minutes = max(180, current_gw * 55)
    active_players = all_analyzed_players[all_analyzed_players['minutes'] >= min_required_minutes].copy()
    active_players['total_window_pts'] = (active_players['custom_score'] * lookahead_gws).round(2)

    my_squad, bank, transfer_cost = fetch_my_team(team_id, current_gw, all_analyzed_players, curr_gw_analyzed, live_df)

    # Wyliczamy Skład Idealny dla obecnej kolejki (current_gw) pod wskaźnik udziału w wyniku maksymalnym
    curr_ideal_squad_df, curr_ideal_max_pts, _ = solve_optimal_squad(curr_gw_analyzed, budget=100.0, gw_live_df=live_df)

    # --- NAGŁÓWEK GŁÓWNY (KOMPAKTOWY, BEZ ZBĘDNEGO SZUMU NA LAPTOPIE) ---
    hdr_col1, hdr_col2 = st.columns([2.5, 1.5])
    with hdr_col1:
        st.markdown(f"### ⚽ FPL_py &nbsp;<span style='font-size:14px; font-weight:500; color:#adb5bd;'>GW{current_gw} LIVE &bull; Okno prognozy: {gw_range_label}</span>", unsafe_allow_html=True)
    with hdr_col2:
        if mgr_team_name:
            st.markdown(f"<div style='text-align:right; padding-top:8px; font-size:13px; color:#adb5bd;'>Drużyna: <b style='color:#fff;'>{mgr_team_name}</b></div>", unsafe_allow_html=True)

    # Kompaktowy, responsywny baner podsumowujący (zastępuje zdublowane 5 kafelków KPI, oszczędzając miejsce na laptopie!)
    if my_squad is not None:
        starters_df = my_squad[my_squad['position_x'] <= 11]
        live_starters_pts = int(starters_df['effective_live_pts'].sum())
        net_live_pts = live_starters_pts - transfer_cost
        pred_starters_pts = round(starters_df['effective_curr_pred'].sum(), 1)
        
        played_mask = starters_df['live_minutes'] > 0
        pred_played_pts = round(starters_df[played_mask]['effective_curr_pred'].sum(), 1)
        pred_remaining_pts = round(starters_df[~played_mask]['effective_curr_pred'].sum(), 1)
        
        diff_total = round(net_live_pts - pred_starters_pts, 1)
        diff_played = round(net_live_pts - pred_played_pts, 1)
        completion_pct = min(max(net_live_pts / pred_starters_pts, 0.0), 1.0) if pred_starters_pts > 0 else 0.0
        pct_number = int(round((net_live_pts / pred_starters_pts) * 100)) if pred_starters_pts > 0 else 0

        gw_started_any = bool(live_df is not None and not live_df.empty and (live_df['live_minutes'] > 0).any())
        my_hybrid_pts = round(
            float(np.where(starters_df['live_minutes'] > 0, starters_df['effective_live_pts'], starters_df['effective_curr_pred']).sum()),
            1
        )
        max_share_pct = round((my_hybrid_pts / curr_ideal_max_pts) * 100, 1) if curr_ideal_max_pts > 0 else 0.0
        max_metric_title = "Wynik vs Max" if gw_started_any else "Potencjał vs Max"
        max_sub_label = f"Max: <b>{curr_ideal_max_pts:.1f}</b>"
        
        bench_pts = int(my_squad[my_squad['position_x'] > 11]['live_points'].sum())
        played_count = int(played_mask.sum())
        squad_value = round(float(my_squad['price'].sum()), 1)
        hit_label = f" (-{transfer_cost} za transfery)" if transfer_cost > 0 else ""

        banner_html = (
            f'<div class="fpl-hero-banner">'
            f'<div class="fpl-hero-flex">'
            f'<div>'
            f'<div style="font-size: 11px; text-transform: uppercase; letter-spacing: 1px; color: #00ff87; font-weight: 700;">'
            f'⏱️ KOLEJKA GW{current_gw} — NA ŻYWO VS PROGNOZA</div>'
            f'<div class="fpl-hero-score">'
            f'<span style="color: #00ff87;">{net_live_pts} pkt</span> '
            f'<span style="font-size: 14px; font-weight: 500; color: #ced4da;">LIVE</span>'
            f' &nbsp;/&nbsp; '
            f'<span style="color: #ffffff;">{pred_starters_pts} pkt</span> '
            f'<span style="font-size: 14px; font-weight: 500; color: #ced4da;">prognoza</span>'
            f'</div>'
            f'<div style="font-size: 12.5px; color: #dee2e6; margin-top: 3px;">'
            f'Zagrali ({played_count}/11): <b>{diff_played:+.1f} pkt</b> &bull; '
            f'Do gry: <b>~{pred_remaining_pts} pkt</b> &bull; Ławka: <b>{bench_pts} pkt</b> &bull; '
            f'Bank: <b>£{bank:.1f}m</b> (Skład: £{squad_value:.1f}m){hit_label}'
            f'</div>'
            f'</div>'
            f'<div class="fpl-hero-boxes">'
            f'<div class="fpl-hero-box">'
            f'<div style="font-size: 10px; color: #adb5bd; text-transform: uppercase; font-weight: 700;">{max_metric_title}</div>'
            f'<div style="font-size: 21px; font-weight: 800; color: #02efff;">{max_share_pct}%</div>'
            f'<div style="font-size: 11px; color: #dee2e6;">{max_sub_label}</div>'
            f'</div>'
            f'<div class="fpl-hero-box">'
            f'<div style="font-size: 10px; color: #adb5bd; text-transform: uppercase; font-weight: 700;">Plan GW{current_gw}</div>'
            f'<div style="font-size: 21px; font-weight: 800; color: #00ff87;">{pct_number}%</div>'
            f'<div style="font-size: 11px; color: #dee2e6;">Bilans: <b>{diff_total:+.1f}</b></div>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'<div style="background: rgba(255,255,255,0.15); border-radius: 999px; height: 7px; width: 100%; margin-top: 10px; overflow: hidden;">'
            f'<div style="background: linear-gradient(90deg, #00ff87, #02efff); height: 100%; width: {int(completion_pct * 100)}%; border-radius: 999px;"></div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(banner_html, unsafe_allow_html=True)

        # 4 główne wskaźniki KPI umieszczone bezpośrednio pod banerem podsumowania kolejki
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric(
            label=f"⚡ Punkty GW{current_gw} (LIVE)",
            value=f"{net_live_pts} pkt",
            delta=f"{diff_played:+.1f} vs prog. zagrali ({played_count}/11)"
        )
        kpi2.metric(
            label=f"🎯 Prognoza GW{current_gw} (11-stka)",
            value=f"{pred_starters_pts} pkt",
            delta=f"{diff_total:+.1f} bilans | ~{pred_remaining_pts} do gry",
            delta_color="off"
        )
        kpi3.metric(
            label=f"🏆 {max_metric_title}",
            value=f"{max_share_pct}%",
            delta=f"{my_hybrid_pts:.1f} / {curr_ideal_max_pts:.1f} pkt (Max)",
            delta_color="off"
        )
        kpi4.metric(
            label="💰 Saldo (Bank)",
            value=f"£{bank:.1f}m",
            delta=f"Skład: £{squad_value:.1f}m | Ławka: {bench_pts} pkt",
            delta_color="off"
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
                    start_gw, 1, form_window, current_gw, w_xgi, w_form, w_fixture,
                    zero_mins_ids=zero_mins_ids, sub45_mins_ids=sub45_mins_ids, extra_player_ids=my_squad_ids_tuple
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
            
            # 3. Szczegółowa tabela porównawcza pod boiskiem (zwinięta domyślnie, aby nie przytłaczać!)
            with st.expander(f"📊 Szczegółowa tabela weryfikacji: Prognoza GW{current_gw} vs Punkty LIVE", expanded=False):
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
            id_zero, id_sub45 = extract_minutes_flags(gw_live_ref)
            _, ideal_players_scored = get_cached_window_model(
                ideal_gw, 1, form_window, current_gw, w_xgi, w_form, w_fixture,
                zero_mins_ids=id_zero, sub45_mins_ids=id_sub45, extra_player_ids=my_squad_ids_tuple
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
                    current_gw, 1, form_window, current_gw, w_xgi, w_form, w_fixture,
                    zero_mins_ids=zero_mins_ids, sub45_mins_ids=sub45_mins_ids, extra_player_ids=my_squad_ids_tuple
                )[0]
                mc_players_scored = curr_gw_analyzed
            else:
                mc_zero, mc_sub45 = extract_minutes_flags(mc_live_ref)
                mc_fix_df, mc_players_scored = get_cached_window_model(
                    match_gw, 1, form_window, current_gw, w_xgi, w_form, w_fixture,
                    zero_mins_ids=mc_zero, sub45_mins_ids=mc_sub45, extra_player_ids=my_squad_ids_tuple
                )

            mc_players_scored = attach_live_stats(
                mc_players_scored, mc_live_ref, cols=('live_points', 'live_minutes', 'live_goals', 'live_assists', 'live_bonus')
            )
            mc_players_scored['diff_pts'] = (mc_players_scored['live_points'] - mc_players_scored['custom_score']).round(2)

            # Bezpieczne pobranie mnożników obu zespołów w tym meczu
            h_fix_matches = mc_fix_df[mc_fix_df['team'] == home_id]
            a_fix_matches = mc_fix_df[mc_fix_df['team'] == away_id]
            h_fix_row = h_fix_matches.iloc[0] if not h_fix_matches.empty else pd.Series({'att_fixture_mult': 1.0, 'def_fixture_mult': 1.0})
            a_fix_row = a_fix_matches.iloc[0] if not a_fix_matches.empty else pd.Series({'att_fixture_mult': 1.0, 'def_fixture_mult': 1.0})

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
            def render_team_match_panel(club_short, club_full, side_color):
                club_df = mc_players_scored[mc_players_scored['club'] == club_short].copy()
                if club_df.empty:
                    st.info(f"Brak danych zawodników dla {club_full}.")
                    return

                pos_rank = {'GKP': 1, 'DEF': 2, 'MID': 3, 'FWD': 4}
                club_df['pos_order'] = club_df['position'].map(pos_rank).fillna(5)

                if match_started_flag:
                    played_df = club_df[club_df['live_minutes'] > 0].sort_values(
                        by=['live_points', 'live_minutes'], ascending=[False, False]
                    )
                    bench_df = club_df[club_df['live_minutes'] == 0].sort_values(
                        by=['custom_score', 'minutes'], ascending=[False, False]
                    )
                    xi_ref = played_df if not played_df.empty else club_df.sort_values(by='custom_score', ascending=False).head(11)
                    pred_xi_sum = round(float(xi_ref['custom_score'].sum()), 1)
                    live_xi_sum = int(played_df['live_points'].sum())
                    diff_xi_sum = round(live_xi_sum - pred_xi_sum, 1)

                    st.markdown(
                        f"#### <span style='color:{side_color};'>●</span> {club_full} ({club_short})",
                        unsafe_allow_html=True
                    )
                    m_c1, m_c2, m_c3 = st.columns(3)
                    m_c1.metric("Prognoza (grający)", f"{pred_xi_sum:.1f} pkt")
                    m_c2.metric("Punkty LIVE", f"{live_xi_sum} pkt", delta=f"{diff_xi_sum:+.1f} vs prog.")
                    m_c3.metric("Wystąpiło", f"{len(played_df)} graczy")

                    st.markdown("**🟢 Zagrali w meczu (w tym rezerwowi z ławki):**")
                    if not played_df.empty:
                        disp_played = played_df[[
                            'web_name', 'position', 'live_minutes', 'live_goals', 'live_assists',
                            'live_bonus', 'custom_score', 'live_points', 'diff_pts'
                        ]].rename(columns={
                            'web_name': 'Piłkarz',
                            'position': 'Poz.',
                            'live_minutes': 'Min.',
                            'live_goals': 'G',
                            'live_assists': 'A',
                            'live_bonus': 'Bon.',
                            'custom_score': 'Prognoza',
                            'live_points': 'Pkt LIVE',
                            'diff_pts': '+/-'
                        })
                        st.dataframe(disp_played, width="stretch", hide_index=True)
                    else:
                        st.caption("Żaden zawodnik nie rozegrał jeszcze minut.")

                    with st.expander(f"🪑 Pozostali w kadrze / bez minut ({len(bench_df)})", expanded=False):
                        disp_bench = bench_df[['web_name', 'position', 'custom_score', 'status']].rename(columns={
                            'web_name': 'Piłkarz',
                            'position': 'Poz.',
                            'custom_score': 'Prognoza',
                            'status': 'Status'
                        })
                        st.dataframe(disp_bench, width="stretch", hide_index=True)
                else:
                    # Przed meczem: pokazujemy przewidywaną wyjściową 11-stkę (top 11 wg pewności minut i prognozy)
                    club_sorted = club_df.sort_values(
                        by=['minutes_reliability', 'custom_score'], ascending=[False, False]
                    )
                    proj_xi = club_sorted.head(11).sort_values(by=['pos_order', 'custom_score'], ascending=[True, False])
                    proj_bench = club_sorted.iloc[11:]
                    pred_xi_sum = round(float(proj_xi['custom_score'].sum()), 1)

                    st.markdown(
                        f"#### <span style='color:{side_color};'>●</span> {club_full} ({club_short})",
                        unsafe_allow_html=True
                    )
                    m_c1, m_c2 = st.columns(2)
                    m_c1.metric("Prognoza XI (xPts)", f"{pred_xi_sum:.1f} pkt")
                    m_c2.metric("Mnożnik ataku / obrony", f"x{h_fix_row['att_fixture_mult'] if club_short == home_short else a_fix_row['att_fixture_mult']:.2f} / x{h_fix_row['def_fixture_mult'] if club_short == home_short else a_fix_row['def_fixture_mult']:.2f}")

                    st.markdown("**📋 Przewidywana wyjściowa 11-stka (przed meczem):**")
                    disp_proj = proj_xi[[
                        'web_name', 'position', 'price', 'minutes_reliability', 'xGI_per_90', 'custom_score'
                    ]].rename(columns={
                        'web_name': 'Piłkarz',
                        'position': 'Poz.',
                        'price': 'Cena',
                        'minutes_reliability': 'Pewność min.',
                        'xGI_per_90': 'xGI/90',
                        'custom_score': 'Prognoza (xPts)'
                    })
                    st.dataframe(disp_proj, width="stretch", hide_index=True)

                    with st.expander(f"🪑 Reszta kadry ({len(proj_bench)})", expanded=False):
                        disp_rest = proj_bench[['web_name', 'position', 'price', 'minutes_reliability', 'custom_score']].rename(columns={
                            'web_name': 'Piłkarz',
                            'position': 'Poz.',
                            'price': 'Cena',
                            'minutes_reliability': 'Pewność min.',
                            'custom_score': 'Prognoza'
                        })
                        st.dataframe(disp_rest, width="stretch", hide_index=True)

            col_home, col_away = st.columns(2)
            with col_home:
                render_team_match_panel(home_short, home_full, "#00ff87")
            with col_away:
                render_team_match_panel(away_short, away_full, "#ffd166")

    # ZAKŁADKA 3: INTELIGENTNY PLANER TRANSFERÓW (IZOLOWANY FRAGMENT UI DLA BŁYSKAWICZNEJ ZMIANY FT)
    with tab3:
        @st.fragment
        def render_transfer_planner_fragment():
            if my_squad is None:
                st.warning("Wpisz poprawne Team ID w panelu bocznym, aby wygenerować rekomendacje transferowe.")
                return

            st.subheader(f"🔄 Inteligentny Planer Transferów ({gw_range_label})")
            st.caption(
                f"Budżet w banku: **£{bank:.1f}m** • Wspólna optymalizacja budżetu i limitu 3 graczy z klubu "
                f"dla pojedynczych i wielokrotnych zmian."
            )

            # Kontrolki sterujące: FT, liczba zmian, styl transferu (Template vs Differential) oraz wymuszona sprzedaż
            ctrl1, ctrl2, ctrl3 = st.columns([0.9, 1.3, 1.4])
            with ctrl1:
                free_transfers = st.number_input(
                    "🎟️ Darmowe transfery (FT)",
                    min_value=0,
                    max_value=5,
                    value=0,
                    step=1,
                    help="Domyślnie 0 FT — w trybie Auto widzisz swój obecny skład ułożony optymalnie pod następną kolejkę. Zmień na 1–5 FT lub wybierz konkretną liczbę zmian, aby zobaczyć transfery na boisku."
                )
            with ctrl2:
                moves_mode = st.selectbox(
                    "🔢 Liczba zmian do zaplanowania",
                    options=[
                        "Auto (Asystent decyduje)",
                        "1 zmiana",
                        "2 zmiany",
                        "3 zmiany",
                        "4 zmiany",
                        "5 zmian (Mini-Wildcard)"
                    ],
                    index=0
                )
            with ctrl3:
                transfer_style = st.selectbox(
                    "🎭 Styl transferu (Posiadanie w %)",
                    options=[
                        "Zrównoważony",
                        "Differential (≤ 12% posiadania)",
                        "Bezpieczny Template (≥ 20% posiadania)"
                    ],
                    index=0,
                    help="Filtruj kandydatów według popularności (selected_by_percent) w grze FPL."
                )

            squad_options_map = {
                int(row['id']): f"{row['web_name']} ({row['club']}, {row['position']}) — £{row['price']}m"
                for _, row in my_squad.iterrows()
            }
            forced_out_ids = st.multiselect(
                "📌 Wymuś sprzedaż (opcjonalnie — algorytm dobierze resztę optymalnego pakietu)",
                options=list(squad_options_map.keys()),
                default=[],
                format_func=lambda pid: squad_options_map.get(pid, str(pid)),
                help="Wybierz piłkarzy, których na pewno chcesz sprzedać. Resztę pakietu dobierze algorytm."
            )

            desired_moves = None if moves_mode.startswith("Auto") else int(moves_mode.split()[0])

            if start_gw == current_gw and lookahead_gws == 1:
                next_gw_single_df = curr_gw_analyzed
            elif lookahead_gws == 1:
                next_gw_single_df = all_analyzed_players
            else:
                _, next_gw_single_df = get_cached_window_model(
                    start_gw, 1, form_window, current_gw, w_xgi, w_form, w_fixture,
                    zero_mins_ids=zero_mins_ids, sub45_mins_ids=sub45_mins_ids, extra_player_ids=my_squad_ids_tuple
                )

            chosen_plan, alt_plan, all_plans = plan_optimal_transfers(
                my_squad=my_squad,
                all_active_players=active_players,
                bank_balance=bank,
                free_transfers=int(free_transfers),
                desired_moves=desired_moves,
                forced_out_ids=forced_out_ids,
                lookahead_gws=lookahead_gws,
                transfer_style=transfer_style,
                single_gw_players_df=next_gw_single_df
            )

            if chosen_plan is None:
                st.warning(
                    "Nie znaleziono transferu, który bezpośrednio wzmocniłby Twoją wyjściową 11-stkę w ramach dostępnego budżetu "
                    "i limitu 3 graczy z jednego klubu — poniżej pokazujemy Twój obecny skład w optymalnym ustawieniu."
                )
            elif chosen_plan['k'] == 0:
                if int(free_transfers) == 0:
                    st.info(
                        f"📋 **Tryb podglądu obecnego składu (0 FT):** poniżej widzisz swój aktualny skład ułożony w optymalnej formacji "
                        f"pod **GW{start_gw}** wraz z wyborem Kapitana (C), Wicekapitana (VC) i kolejnością ławki. "
                        f"Zwiększ liczbę **Darmowych transferów (FT)** lub wybierz liczbę zmian powyżej, aby zasymulować ruchy na murawie."
                    )
                else:
                    st.success(
                        f"✅ **Rekomendacja Asystenta: ZACHOWAJ TRANSFER (ROLL FT)!** "
                        f"Twój skład jest w bardzo dobrej kondycji na **{gw_range_label}** — żaden ruch nie daje wyraźnej przewagi punktowej. "
                        f"W kolejnej kolejce będziesz mieć **{min(5, int(free_transfers) + 1)} FT**."
                    )
                if alt_plan is not None and alt_plan['steps']:
                    with st.expander("🔍 Podgląd najlepszej opcji, jeśli mimo wszystko chcesz zrobić 1 zmianę", expanded=False):
                        for idx_s, stp in enumerate(alt_plan['steps'], start=1):
                            st.markdown(
                                f"**Krok {idx_s}:** 🔴 **{stp['out']['web_name']} ({stp['out']['club']})** `£{stp['out']['price']}m` "
                                f"&rarr; 🟢 **{stp['in']['web_name']} ({stp['in']['club']})** `£{stp['in']['price']}m` "
                                f"| Zysk w {gw_range_label}: **{stp['total_gain']:+.1f} pkt**"
                            )
            else:
                k_moves = chosen_plan['k']
                hit_cost = chosen_plan['hit_cost']
                net_gain = chosen_plan['net_window_gain']
                gross_gain = chosen_plan['total_window_gain']

                p_kpi1, p_kpi2, p_kpi3, p_kpi4 = st.columns(4)
                p_kpi1.metric(
                    label="📦 Rekomendowany pakiet",
                    value=f"{k_moves} {'ruch' if k_moves == 1 else ('ruchy' if k_moves in [2,3,4] else 'ruchów')}",
                    delta=f"Zachowane FT: {chosen_plan['saved_ft']}" if hit_cost == 0 else f"Koszt hitów: -{hit_cost} pkt",
                    delta_color="normal" if hit_cost == 0 else "inverse"
                )
                p_kpi2.metric(
                    label=f"📈 Zysk brutto ({gw_range_label})",
                    value=f"{gross_gain:+.1f} pkt",
                    delta=f"{chosen_plan['gain_per_gw']:+.2f} pkt / kolejkę"
                )
                p_kpi3.metric(
                    label=f"🏆 Zysk NETTO ({gw_range_label})",
                    value=f"{net_gain:+.1f} pkt",
                    delta="Po odjęciu kary -4 pkt" if hit_cost > 0 else "Bez kar punktowych"
                )
                p_kpi4.metric(
                    label="💰 Pozostały bank",
                    value=f"£{chosen_plan['rem_bank']:.1f}m",
                    delta=f"Start: £{bank:.1f}m",
                    delta_color="off"
                )

                post_defenders_by_club = (
                    my_squad[my_squad['position'].isin(['GKP', 'DEF'])]['club'].value_counts().to_dict()
                )
                for stp in chosen_plan['steps']:
                    if stp['out']['position'] in ['GKP', 'DEF']:
                        c_o = stp['out']['club']
                        post_defenders_by_club[c_o] = max(0, post_defenders_by_club.get(c_o, 0) - 1)
                    if stp['in']['position'] in ['GKP', 'DEF']:
                        c_i = stp['in']['club']
                        post_defenders_by_club[c_i] = post_defenders_by_club.get(c_i, 0) + 1

                for idx_s, stp in enumerate(chosen_plan['steps'], start=1):
                    p_out = stp['out']
                    p_in = stp['in']
                    reasons_txt = " &bull; ".join(stp['reasons'])
                    in_own_pct = float(p_in.get('selected_by_percent', 0.0))
                    own_badge = f"💎 Differential ({in_own_pct:.1f}%)" if in_own_pct <= 12.0 else f"👥 Posiadanie: {in_own_pct:.1f}%"

                    with st.container(border=True):
                        c_left, c_mid, c_right = st.columns([2.2, 0.5, 2.3])
                        with c_left:
                            st.markdown(f"**KROK {idx_s} — SPRZEDAJ (OUT)**")
                            st.markdown(f"#### 🔴 {p_out['web_name']} ({p_out['club']}) — `£{p_out['price']}m`")
                            st.caption(f"Prognoza: `{p_out['custom_score']} pkt/m` | Terminarz: `{p_out['next_fixtures']}`")
                            st.markdown(f"<small>{reasons_txt}</small>", unsafe_allow_html=True)
                        with c_mid:
                            st.markdown("<div style='text-align:center; font-size:26px; padding-top:24px;'>➡️</div>", unsafe_allow_html=True)
                        with c_right:
                            st.markdown(f"**KUP (IN) &bull; Zysk: :green[{stp['total_gain']:+.1f} pkt] ({stp['gain']:+.2f}/m)**")
                            st.markdown(f"#### 🟢 {p_in['web_name']} ({p_in['club']}) — `£{p_in['price']}m`")
                            st.caption(
                                f"Prognoza: `{p_in['custom_score']} pkt/m` | Terminarz: `{p_in['next_fixtures']}` | "
                                f"{own_badge} | Bank po kroku: `£{stp['bank_after']:.1f}m`"
                            )
                            if p_in['position'] in ['GKP', 'DEF'] and post_defenders_by_club.get(p_in['club'], 0) >= 2:
                                cnt_d = post_defenders_by_club[p_in['club']]
                                st.info(
                                    f"ℹ️ **Podwojenie obrony ({cnt_d} graczy GKP/DEF z {p_in['club']}):** "
                                    f"wysoka nagroda za czyste konto, ale większe ryzyko przy 1 straconym golu."
                                )

                if len(all_plans) > 1:
                    with st.expander("📊 Porównanie opłacalności wariantów (1–5 zmian)", expanded=False):
                        comp_rows = []
                        for k_opt, pl in sorted(all_plans.items()):
                            moves_desc = ", ".join([f"{s['out']['web_name']} → {s['in']['web_name']}" for s in pl['steps']])
                            comp_rows.append({
                                "Liczba zmian": f"{k_opt} {'(Wybrany)' if k_opt == k_moves else ''}".strip(),
                                "Ruchy": moves_desc,
                                f"Zysk brutto ({gw_range_label})": f"{pl['total_window_gain']:+.1f} pkt",
                                "Koszt hitów": f"-{pl['hit_cost']} pkt" if pl['hit_cost'] > 0 else "0 pkt",
                                f"Zysk NETTO ({gw_range_label})": f"{pl['net_window_gain']:+.1f} pkt",
                                "Bank po": f"£{pl['rem_bank']:.1f}m"
                            })
                        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

            # --- WIDOK BOISKA NA NADCHODZĄCĄ KOLEJKĘ (start_gw) Z NAŁOŻONYMI TRANSFERAMI ---
            st.divider()
            st.subheader(f"🏟️ Twój Skład na GW{start_gw} — Optymalne ustawienie i prognoza (xPts)")

            applied_steps = chosen_plan['steps'] if (chosen_plan is not None and chosen_plan.get('steps')) else []
            planned_pitch_df, planned_xi_xpts, planned_bench_xpts, planned_form = optimize_squad_lineup_for_gw(
                base_squad_df=my_squad,
                single_gw_players_df=next_gw_single_df,
                transfer_steps=applied_steps
            )

            if planned_pitch_df is not None and not planned_pitch_df.empty:
                cap_matches = planned_pitch_df[planned_pitch_df['is_captain']]
                vc_matches = planned_pitch_df[planned_pitch_df['is_vice_captain']]
                cap_name = cap_matches.iloc[0]['web_name'] if not cap_matches.empty else "—"
                vc_name = vc_matches.iloc[0]['web_name'] if not vc_matches.empty else "—"
                transfers_badge = (
                    f"✨ Aktywne zmiany na boisku: **{len(applied_steps)}**"
                    if applied_steps else
                    "👕 Obecny skład (bez transferów)"
                )
                st.markdown(
                    f"**Optymalna formacja:** `{planned_form}` &bull; "
                    f"**Prognoza 11-stki (z C):** **`{planned_xi_xpts:.2f} xPts`** &bull; "
                    f"**Ławka (4 graczy):** `{planned_bench_xpts:.2f} xPts` &bull; "
                    f"**Kapitan (C):** `{cap_name}` | **VC:** `{vc_name}` &bull; "
                    f"{transfers_badge}"
                )
                render_fpl_pitch_view(planned_pitch_df, start_gw, is_next_gw_plan=True)
            else:
                st.info(f"Nie udało się ułożyć zoptymalizowanej formacji na GW{start_gw} dla bieżącego zestawu danych.")

        render_transfer_planner_fragment()

    # ZAKŁADKA 4: ZASTĘPSTWA 1:1 DLA KAŻDEGO Z 15 MIEJSC W SKŁADZIE (IZOLOWANY FRAGMENT UI)
    with tab4:
        @st.fragment
        def render_replacements_matrix_fragment():
            if my_squad is None:
                st.warning("Wpisz poprawne Team ID w panelu bocznym, aby zobaczyć zastępstwa dla swojego składu.")
                return

            st.subheader(f"🎯 Wizualna Matryca Transferowa 1:1 ({gw_range_label})")
            st.caption(
                f"Każde z 15 miejsc w Twoim składzie zestawione z 3 najlepszymi zamiennikami na rynku "
                f"(obecny bank: **£{bank:.1f}m**, uwzględniony limit max. 3 graczy z jednego klubu)."
            )

            fixed_3gw_df = (
                fixture_analysis_df if lookahead_gws == 3
                else get_cached_window_model(
                    start_gw, 3, form_window, current_gw, w_xgi, w_form, w_fixture,
                    zero_mins_ids=zero_mins_ids, sub45_mins_ids=sub45_mins_ids, extra_player_ids=my_squad_ids_tuple
                )[0]
            )
            next_3_map = dict(zip(fixed_3gw_df['club_name'], fixed_3gw_df['next_fixtures']))

            flt_col1, flt_col2 = st.columns([1.5, 2.5])
            with flt_col1:
                only_upgrades = st.checkbox("Pokazuj tylko opcje dające zysk (> 0.0 pkt)", value=False)
            with flt_col2:
                ignore_budget = st.checkbox(
                    "💸 Ignoruj budżet (pokaż top 3 na pozycję niezależnie od ceny)",
                    value=False
                )

            replacements_list = get_all_15_replacements(
                my_squad,
                active_players,
                bank,
                top_n=3,
                ignore_budget=ignore_budget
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
                        f"xGC/90: `{p_out['xgc_per_90']:.2f}`"
                        if pos_code in ['GKP', 'DEF']
                        else f"xGI/90: `{p_out['xGI_per_90']:.2f}`"
                    )

                    with st.container(border=True):
                        budget_note = "bez limitu ceny" if ignore_budget else f"budżet max £{item['max_budget']}m"
                        st.markdown(
                            f"🔵 **{p_out['web_name']} ({p_out['club']})** &bull; `{p_out['rola']}` &bull; "
                            f"Cena: **`£{p_out['price']}m`** ({budget_note}) &bull; "
                            f"Prognoza ({gw_range_label}): **`{p_out['custom_score']} pkt`** ({out_stat_label}) &bull; "
                            f"Następne 3 mecze: `{p_out_3_fixtures}`"
                        )

                        cand_cols = st.columns(3)
                        for c_idx in range(3):
                            with cand_cols[c_idx]:
                                if c_idx < len(cands):
                                    cand_info = cands[c_idx]
                                    p_in = cand_info['in']
                                    gain = cand_info['gain']
                                    rem_b = cand_info['rem_bank']

                                    gain_badge = f":green[**+{gain} pkt**]" if gain > 0 else f":orange[**{gain} pkt**]"
                                    bank_badge = (
                                        f"Bank po: `£{rem_b}m`"
                                        if rem_b >= 0
                                        else f":red[Brakuje: £{abs(rem_b):.1f}m]"
                                    )
                                    in_stat_label = (
                                        f"xGC/90: `{p_in['xgc_per_90']:.2f}`"
                                        if pos_code in ['GKP', 'DEF']
                                        else f"xGI/90: `{p_in['xGI_per_90']:.2f}`"
                                    )

                                    st.markdown(
                                        f"**#{c_idx+1} {p_in['web_name']} ({p_in['club']})** {gain_badge}\n\n"
                                        f"£{p_in['price']}m ({bank_badge}) &bull; Prognoza: **`{p_in['custom_score']} pkt`** &bull; {in_stat_label}\n\n"
                                        f"📅 Terminarz ({gw_range_label}): `{p_in['next_fixtures']}`"
                                    )
                                else:
                                    st.caption(f"⚪ Opcja #{c_idx+1}: brak kandydatów")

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

        render_replacements_matrix_fragment()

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
            by=['live_points', 'custom_score'], ascending=[False, False]
        )[league_cols].rename(columns=league_rename)

        st.dataframe(display_league, width="stretch", hide_index=True, height=600)

    # ZAKŁADKA 8: ANALIZA MINI-LIGI (IZOLOWANY FRAGMENT UI)
    with tab_league:
        @st.fragment
        def render_mini_league_fragment():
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
                    load_live_league = st.toggle(
                        "⚡ Pobierz szczegółowe punkty LIVE i prognozy wszystkich uczestników mini-ligi",
                        value=False,
                        help="Włącz, gdy przeglądasz tę zakładkę, aby dociągnąć składy wszystkich członków ligi."
                    )

                    if load_live_league:
                        live_pts_map = (
                            dict(zip(live_df['id'], live_df['live_points']))
                            if (live_df is not None and not live_df.empty)
                            else {}
                        )
                        curr_pred_map = dict(zip(curr_gw_analyzed['id'], curr_gw_analyzed['custom_score']))

                        entry_ids = [entry.get("entry") for entry in results_list]
                        with ThreadPoolExecutor(max_workers=min(len(entry_ids), 10)) as pool:
                            picks_results = list(pool.map(lambda tid: fetch_manager_picks_raw(tid, current_gw), entry_ids))
                        picks_by_tid = dict(zip(entry_ids, picks_results))
                    else:
                        live_pts_map = {}
                        curr_pred_map = {}
                        picks_by_tid = {}

                    standings_rows = []
                    for entry in results_list:
                        m_tid = entry.get("entry")
                        m_name = entry.get("player_name", "")
                        t_name = entry.get("entry_name", "")
                        api_gw_pts = int(entry.get("event_total", 0))
                        api_total_pts = int(entry.get("total", 0))
                        last_rank = int(entry.get("last_rank", 0))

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
                            "Bilans (+/-)": round(live_gw_net - pred_gw_net, 1) if load_live_league else 0.0,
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

                    base_ml_cols = ["Poz.", "Zmiana", "Drużyna", "Menedżer"]
                    if load_live_league:
                        base_ml_cols += [f"Prognoza GW{current_gw}", f"GW{current_gw} (LIVE)", "Bilans (+/-)"]
                    else:
                        base_ml_cols += [f"GW{current_gw} (LIVE)"]
                    base_ml_cols += ["Total (LIVE)", "Strata do lidera"]

                    st.dataframe(ml_df[base_ml_cols], width="stretch", hide_index=True)
                else:
                    st.info("Brak wyników do wyświetlenia w tej lidze.")
            else:
                st.warning("Nie udało się pobrać danych mini-ligi. Sprawdź poprawność ID ligi.")

        render_mini_league_fragment()

    # Stopka informacyjna
    st.divider()
    st.caption(
        "⚽ **FPL_py** — Niezależny projekt fanowski w Pythonie do użytku osobistego, niepowiązany z Premier League. "
        "Dane pochodzą z publicznego API Fantasy Premier League."
    )

if __name__ == "__main__":
    main()