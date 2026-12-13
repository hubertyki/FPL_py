import streamlit as st
import requests
import pandas as pd
import time
import streamlit.components.v1 as components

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
# WARSTWA DANYCH (Z CACHE'OWANIEM, ŻEBY STRONA DZIAŁAŁA BŁYSKAWICZNIE)
# =====================================================================

NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) FPL_py/1.0"
}

@st.cache_data(ttl=300)  # Odświeża główne dane maksymalnie co 5 minut
def fetch_fpl_data():
    try:
        response = requests.get(FPL_API_URL, headers=NO_CACHE_HEADERS, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Błąd połączenia z API FPL: {e}")
        return None

@st.cache_data(ttl=300)
def fetch_fixtures():
    try:
        response = requests.get(FIXTURES_API_URL, headers=NO_CACHE_HEADERS, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Błąd pobierania terminarza: {e}")
        return None

@st.cache_data(ttl=15)  # Punkty na żywo odświeżamy co 15 sekund (brak zawieszania na 7. minucie!)
def fetch_live_gameweek_points(gameweek):
    """
    Pobiera aktualne punkty z trwającej kolejki (gole, asysty, minuty, bonusy na żywo).
    Dodaje unikalny znacznik czasu do zapytania, aby ominąć buforowanie po stronie serwerów FPL.
    """
    url = f"{LIVE_GW_API_URL.format(gw=gameweek)}?_={int(time.time() // 15)}"
    try:
        response = requests.get(url, headers=NO_CACHE_HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
        live_records = []
        for el in data.get('elements', []):
            stats = el.get('stats', {})
            live_records.append({
                'id': el['id'],
                'live_points': stats.get('total_points', 0),
                'live_minutes': stats.get('minutes', 0),
                'live_goals': stats.get('goals_scored', 0),
                'live_assists': stats.get('assists', 0),
                'live_cs': stats.get('clean_sheets', 0),
                'live_bonus': stats.get('bonus', 0),
                'live_bps': stats.get('bps', 0)
            })
        return pd.DataFrame(live_records)
    except requests.exceptions.RequestException:
        return pd.DataFrame(columns=['id', 'live_points', 'live_minutes', 'live_goals', 'live_assists', 'live_cs', 'live_bonus', 'live_bps'])

def get_current_gameweek(raw_data):
    for event in raw_data['events']:
        if event['is_current']:
            return event['id']
    return 1

# =====================================================================
# SILNIK ANALITYCZNY I PREDYKCYJNY
# =====================================================================

def analyze_teams_and_fixtures(fixtures_data, teams_df, next_gw, lookahead=3, form_window=3):
    """
    Hybrydowy model oceny klubów (60% klasa sezonowa + 40% forma ważona z ostatnich N meczów)
    oraz lustrzane mnożniki meczu (Zero-Sum): oczekiwane gole Drużyny A wprost definiują
    zarówno mnożnik ataku Drużyny A, jak i mnożnik obrony rywala B.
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
            team_stats[team_id] = {
                'season_gf': 1.4, 'season_ga': 1.4,
                'eff_gf': 1.4, 'eff_ga': 1.4
            }
            continue

        # 1. Baza sezonowa (wszystkie dotychczas rozegrane mecze w sezonie)
        s_gf, s_ga = 0.0, 0.0
        for _, m in all_team_matches.iterrows():
            if m['team_h'] == team_id:
                s_gf += m['team_h_score']
                s_ga += m['team_a_score']
            else:
                s_gf += m['team_a_score']
                s_ga += m['team_h_score']
        season_gf = s_gf / n_all
        season_ga = s_ga / n_all

        # 2. Forma krótkoterminowa (ostatnie 'form_window' meczów z ważeniem wykładniczym)
        recent_matches = all_team_matches.tail(form_window)
        n_recent = len(recent_matches)
        raw_weights = [1.45 ** i for i in range(n_recent)]
        total_weight = sum(raw_weights)

        recent_gf, recent_ga = 0.0, 0.0
        for idx, (_, m) in enumerate(recent_matches.iterrows()):
            w = raw_weights[idx] / total_weight
            if m['team_h'] == team_id:
                recent_gf += m['team_h_score'] * w
                recent_ga += m['team_a_score'] * w
            else:
                recent_gf += m['team_a_score'] * w
                recent_ga += m['team_h_score'] * w

        # 3. Hybryda (60% klasa sezonowa + 40% forma krótkoterminowa) + lekkie wygładzenie bayesowskie
        blended_gf = (0.60 * season_gf) + (0.40 * recent_gf)
        blended_ga = (0.60 * season_ga) + (0.40 * recent_ga)
        eff_gf = (blended_gf * 6.0 + 1.4 * 1.5) / 7.5
        eff_ga = (blended_ga * 6.0 + 1.4 * 1.5) / 7.5

        team_stats[team_id] = {
            'season_gf': season_gf,
            'season_ga': season_ga,
            'eff_gf': eff_gf,
            'eff_ga': eff_ga
        }

    league_avg_goals = sum(s['eff_gf'] for s in team_stats.values()) / len(team_stats)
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
            venue = "(H)" if is_home else "(A)"
            opponents_list.append(f"{opp_name}{venue}")
            
            opp_eff_gf = team_stats[opp_id]['eff_gf']
            opp_eff_ga = team_stats[opp_id]['eff_ga']

            # Atut własnego boiska (+8% dla gospodarzy, -8% dla gości)
            own_home_adv = 1.08 if is_home else 0.92
            opp_home_adv = 0.92 if is_home else 1.08

            # LUSTRZANE OCZEKIWANE BRAMKI W MECZU (lambda):
            # 1. Ile bramek strzeli NASZA drużyna (średnia naszego ataku i dziurawości obrony rywala)
            expected_goals_for = ((own_eff_gf + opp_eff_ga) / 2.0) * own_home_adv
            raw_att = expected_goals_for / league_avg_goals
            att_ease = min(max(raw_att, 0.72), 1.35)

            # 2. Ile bramek strzeli RYWAL (średnia ataku rywala i dziurawości NASZEJ obrony)
            # Im mniej bramek oczekujemy po rywalu, tym WYŻSZY nasz mnożnik obrony (dokładna odwrotność!)
            expected_goals_against = ((opp_eff_gf + own_eff_ga) / 2.0) * opp_home_adv
            raw_def = league_avg_goals / max(expected_goals_against, 0.55)
            def_ease = min(max(raw_def, 0.72), 1.35)
            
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

    players_df = pd.merge(players_df, fixture_df, on='team', how='left')

    selected_columns = [
        'id', 'web_name', 'club', 'position', 'price', 'total_points',
        'minutes', 'starts', 'form', 'expected_goals', 'expected_assists',
        'expected_goal_involvements', 'expected_goals_conceded', 'threat', 'creativity', 'bps',
        'next_fixtures', 'att_fixture_mult', 'def_fixture_mult',
        'status', 'chance_of_playing'
    ]
    return players_df[selected_columns]

def calculate_custom_score(df, current_gw=15, live_df=None, w_xgi=6.0, w_form=0.55, w_fixture=0.65):
    """
    Zaawansowany model predykcyjny (xPts) z zabezpieczeniem przed małą próbką minut:
    1. Bayesowskie wygładzanie xG/90 i xA/90 (eliminuje jednorazowe wyskoki rezerwowych).
    2. Wskaźnik pewności minut (minutes_reliability).
    3. Rozbicie punktacji za gole wg pozycji + BPS/90 + wskaźniki ICT (Threat, Creativity) i xGC.
    4. Wyliczenie wskaźnika sufitu kapitańskiego (captain_ceiling).
    """
    df = df.copy()
    
    # Bezpieczne mapowanie minut z ostatniej/bieżącej kolejki (bez pd.merge, brak konfliktów kolumn!)
    if live_df is not None and not live_df.empty and 'live_minutes' in live_df.columns:
        live_mins_map = dict(zip(live_df['id'], live_df['live_minutes']))
        df['last_gw_mins'] = df['id'].map(live_mins_map).fillna(-1)
    else:
        df['last_gw_mins'] = -1

    # 1. BAYESOWSKIE WYGŁADZANIE (Regresja do średniej dla małej liczby minut)
    prior_minutes = 450.0
    prior_xg_per_90 = 0.12
    prior_xa_per_90 = 0.10
    
    df['adj_xG_per_90'] = ((df['expected_goals'] + (prior_minutes / 90.0) * prior_xg_per_90) / (df['minutes'] + prior_minutes)) * 90.0
    df['adj_xA_per_90'] = ((df['expected_assists'] + (prior_minutes / 90.0) * prior_xa_per_90) / (df['minutes'] + prior_minutes)) * 90.0
    df['xGI_per_90'] = (df['adj_xG_per_90'] + df['adj_xA_per_90']).round(2)
    df['bps_per_90'] = ((df['bps'] + (prior_minutes / 90.0) * 14.0) / (df['minutes'] + prior_minutes)) * 90.0
    
    # ULEPSZENIE #2: Wygładzone wskaźniki ICT (Threat & Creativity) oraz xGC (Expected Goals Conceded)
    df['threat_per_90'] = ((df['threat'] + (prior_minutes / 90.0) * 15.0) / (df['minutes'] + prior_minutes)) * 90.0
    df['creativity_per_90'] = ((df['creativity'] + (prior_minutes / 90.0) * 15.0) / (df['minutes'] + prior_minutes)) * 90.0
    df['xgc_per_90'] = ((df['expected_goals_conceded'] + (prior_minutes / 90.0) * 1.35) / (df['minutes'] + prior_minutes)) * 90.0

    # 2. WSKAŹNIK PEWNOŚCI MINUT (0.35 - 1.00)
    max_possible_mins = max(90.0, current_gw * 90.0)
    
    def calc_minutes_reliability(row):
        mins = row['minutes']
        starts = row['starts']
        
        if mins == 0:
            return 0.0
            
        mins_per_start = (mins / starts) if starts > 0 else min(mins, 35.0)
        start_duration_factor = min(max(mins_per_start / 82.0, 0.45), 1.0)
        
        season_share = min(mins / (max_possible_mins * 0.65), 1.0)
        season_factor = 0.72 + (0.28 * season_share)
        
        recent_factor = 1.0
        if row['last_gw_mins'] == 0:
            recent_factor = 0.75
        elif 0 < row['last_gw_mins'] < 45:
            recent_factor = 0.85
            
        reliability = start_duration_factor * season_factor * recent_factor
        return round(min(max(reliability, 0.35), 1.0), 2)

    df['minutes_reliability'] = df.apply(calc_minutes_reliability, axis=1)

    xgi_slider_scale = w_xgi / 6.0

    def compute_row_score(row):
        if row['status'] in ['i', 's', 'u'] or row['chance_of_playing'] < 75 or row['minutes_reliability'] == 0:
            return 0.0
        availability_mult = 0.75 if row['chance_of_playing'] == 75 else 1.0
        c_form = min(row['form'], 7.5)
        
        goal_pts = 6.0 if row['position'] in ['GKP', 'DEF'] else (5.0 if row['position'] == 'MID' else 4.0)
        expected_attack_pts = ((row['adj_xG_per_90'] * goal_pts) + (row['adj_xA_per_90'] * 3.0)) * xgi_slider_scale
        bps_bonus = max(0.0, (row['bps_per_90'] - 12.0) * 0.04)
        
        # Premia ICT za aktywność strzelecką i kreacyjną (wyłapuje piłkarzy bliskich przełamania)
        ict_attack_bonus = max(0.0, ((row['threat_per_90'] + row['creativity_per_90']) - 30.0) * 0.012)
        
        if row['position'] in ['MID', 'FWD']:
            base_potential = 1.8 + (c_form * w_form) + expected_attack_pts + bps_bonus + ict_attack_bonus
            fixture_factor = (1.0 - w_fixture) + (w_fixture * row['att_fixture_mult'])
            raw_score = base_potential * fixture_factor
        else:
            # Korekta za indywidualne xGC (Expected Goals Conceded) w defensywie
            xgc_factor = min(max(1.35 / max(row['xgc_per_90'], 0.75), 0.82), 1.18)
            def_w_fix = min(w_fixture + 0.10, 0.90)
            base_potential = (2.1 * xgc_factor) + (c_form * (w_form * 0.65)) + (expected_attack_pts * 0.85) + bps_bonus
            fixture_factor = (1.0 - def_w_fix) + (def_w_fix * row['def_fixture_mult'])
            raw_score = base_potential * fixture_factor
            
        final_score = raw_score * row['minutes_reliability'] * availability_mult
        
        if final_score > 8.0:
            final_score = 8.0 + (final_score - 8.0) * 0.45
            
        return final_score

    df['custom_score'] = df.apply(compute_row_score, axis=1).round(2)
    df['value_ratio'] = (df['custom_score'] / df['price']).round(2)
    
    # ULEPSZENIE #4: Wskaźnik "sufitu punktowego" na opaskę kapitańską (Ceiling Score)
    # Premiujemy wysokie xG/90, Threat/90 i sprzyjający kalendarz ataku
    df['captain_ceiling'] = (
        df['custom_score'] * 0.65 +
        (df['adj_xG_per_90'] * 4.5 + (df['threat_per_90'] / 35.0)) * df['att_fixture_mult'] * df['minutes_reliability']
    ).round(2)
    
    return df

def fetch_my_team(team_id, gameweek, analyzed_players_df, current_gw_players_df, live_df):
    url = f"https://fantasy.premierleague.com/api/entry/{team_id}/event/{gameweek}/picks/"
    try:
        response = requests.get(url, headers=NO_CACHE_HEADERS, timeout=10)
        response.raise_for_status()
        team_data = response.json()
    except requests.exceptions.RequestException:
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
    
    # Dołączamy prognozę wyliczoną specjalnie dla BIEŻĄCEJ kolejki (GW)
    curr_gw_cols = current_gw_players_df[['id', 'custom_score', 'next_fixtures']].rename(
        columns={'custom_score': 'curr_gw_pred', 'next_fixtures': 'curr_gw_fixture'}
    )
    my_squad = pd.merge(my_squad, curr_gw_cols, on='id', how='left')

    # Dołączamy punkty na żywo z obecnej kolejki (z pełnym zabezpieczeniem przed brakiem kolumn)
    if live_df is not None and not live_df.empty and 'id' in live_df.columns:
        live_cols = [c for c in ['id', 'live_points', 'live_minutes', 'live_bonus'] if c in live_df.columns]
        my_squad = pd.merge(my_squad, live_df[live_cols], on='id', how='left')

    for col in ['live_points', 'live_minutes', 'live_bonus']:
        if col not in my_squad.columns:
            my_squad[col] = 0
        else:
            my_squad[col] = my_squad[col].fillna(0).astype(int)
    
    # Punkty i prognoza z uwzględnieniem kapitana (multiplier = 2 lub 3 dla 1. składu, 0 dla ławki)
    my_squad['curr_gw_pred'] = my_squad['curr_gw_pred'].round(2)
    my_squad['effective_live_pts'] = my_squad['live_points'] * my_squad['multiplier']
    my_squad['effective_curr_pred'] = (my_squad['curr_gw_pred'] * my_squad['multiplier']).round(2)
    my_squad['live_vs_pred_diff'] = (my_squad['effective_live_pts'] - my_squad['effective_curr_pred']).round(2)
    
    def format_role(row):
        role = "1. Skład" if row['position_x'] <= 11 else "Ławka"
        if row['is_captain']:
            role += " (C)"
        elif row['is_vice_captain']:
            role += " (VC)"
        return role

    my_squad['rola'] = my_squad.apply(format_role, axis=1)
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

def get_transfer_suggestions(my_squad, all_active_players, bank_balance):
    my_player_ids = set(my_squad['id'].tolist())
    club_counts = my_squad['club'].value_counts().to_dict()
    
    position_targets = [
        ('GKP', 'Bramkarz', 1),
        ('DEF', 'Obrona', 2),
        ('MID', 'Pomoc', 2),
        ('FWD', 'Atak', 2)
    ]
    
    results = {}
    for pos_code, pos_label, max_suggestions in position_targets:
        my_pos_players = my_squad[my_squad['position'] == pos_code].sort_values(by='custom_score', ascending=True)
        recommended_in_ids = set()
        recommended_in_clubs = set()
        suggestions = []
        
        for _, player_out in my_pos_players.iterrows():
            if len(suggestions) >= max_suggestions:
                break
                
            max_budget = round(player_out['price'] + bank_balance, 1)
            out_club = player_out['club']
            
            market = all_active_players[
                (all_active_players['position'] == pos_code) &
                (~all_active_players['id'].isin(my_player_ids)) &
                (~all_active_players['id'].isin(recommended_in_ids)) &
                (~all_active_players['club'].isin(recommended_in_clubs)) &
                (all_active_players['price'] <= max_budget) &
                (all_active_players['status'] == 'a') &
                (all_active_players['chance_of_playing'] == 100.0)
            ].copy()
            
            market = market[market['club'].apply(lambda c: True if c == out_club else club_counts.get(c, 0) < 3)]
            if market.empty:
                continue
                
            best_in = market.sort_values(by='custom_score', ascending=False).iloc[0]
            score_gain = round(best_in['custom_score'] - player_out['custom_score'], 2)
            
            if score_gain >= 1.2:
                recommended_in_ids.add(best_in['id'])
                recommended_in_clubs.add(best_in['club'])
                cost_diff = round(best_in['price'] - player_out['price'], 1)
                suggestions.append({
                    'out': player_out,
                    'in': best_in,
                    'gain': score_gain,
                    'rem_bank': round(bank_balance - cost_diff, 1)
                })
        results[pos_label] = suggestions
    return results

def get_all_15_replacements(my_squad, all_active_players, bank_balance, top_n=3):
    """
    Dla KAŻDEGO z 15 zawodników w składzie generuje listę TOP N (domyślnie 3)
    najlepszych zamienników z rynku w ramach dostępnego budżetu oraz limitu 3 graczy na klub.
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
            (all_active_players['price'] <= max_budget) &
            (all_active_players['status'] == 'a') &
            (all_active_players['chance_of_playing'] == 100.0)
        ].copy()
        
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

def solve_optimal_squad(players_df, budget=100.0):
    """
    Dwuetapowy optymalizator 15-osobowego składu (Free Hit / Wildcard):
    ETAP 1 (Priorytet): Maksymalizuje łączną prognozę wyjściowej 11-stki + Kapitana (2x),
                        samodzielnie dobierając optymalną formację oraz opaskę (C),
                        przy rezerwacji minimalnego wymaganego budżetu na 4 miejsca na ławce.
    ETAP 2 (Bezpieczeństwo): Cały pozostały wolny budżet przeznacza na maksymalizację
                             jakości (prognozy punktowej) 4 rezerwowych na ławce,
                             aby zabezpieczyć skład przed rotacjami i kontuzjami.
    """
    valid = players_df[
        (players_df['status'] == 'a') &
        (players_df['chance_of_playing'] == 100.0) &
        (players_df['custom_score'] > 0)
    ].copy()

    if valid.empty:
        return None, 0.0, 0.0

    # Pule kandydatów do wyjściowej 11-stki (najwyższe punkty + najlepsza opłacalność)
    pools = {}
    for pos, top_k in [('GKP', 10), ('DEF', 24), ('MID', 28), ('FWD', 18)]:
        pos_df = valid[valid['position'] == pos]
        top_pts = pos_df.sort_values(by='custom_score', ascending=False).head(top_k)
        top_val = pos_df[pos_df['minutes'] >= 180].sort_values(by='value_ratio', ascending=False).head(10)
        pools[pos] = pd.concat([top_pts, top_val]).drop_duplicates(subset=['id']).to_dict('records')

    # Pule kandydatów na ławkę dla każdej pozycji (posortowane od najwyższej prognozy xPts)
    bench_quality_pools = {
        pos: valid[valid['position'] == pos].sort_values(by=['custom_score', 'price'], ascending=[False, True]).head(25).to_dict('records')
        for pos in ['GKP', 'DEF', 'MID', 'FWD']
    }

    # Najtańsi aktywni gracze na każdą pozycję (tylko do wyliczenia minimalnej rezerwy na 4 miejsca na ławce)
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

        # Minimalny bufor budżetowy potrzebny, aby w ogóle dało się obsadzić 4 miejsca na ławce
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

        # Przeszukujemy różne wagi ceny, aby znaleźć absolutnie najmocniejszą 11-stkę
        for price_penalty in [0.0, 0.05, 0.12, 0.20, 0.28, 0.36, 0.45, 0.58, 0.72]:
            used_ids = set()
            club_counts = {}
            starters = []
            starters_cost = 0.0
            starter_reqs = [('GKP', 1), ('DEF', n_def), ('MID', n_mid), ('FWD', n_fwd)]
            possible_starters = True

            # ETAP 1A: Dobór wyjściowej 11-stki pod maksymalizację punktów
            for pos, cnt in starter_reqs:
                cands = sorted(
                    pools[pos],
                    key=lambda x: x['custom_score'] - (price_penalty * x['price']),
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
                        gain = cand['custom_score'] - curr_p['custom_score']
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
                # Minimalna kwota potrzebna na pozostałe miejsca na ławce po tym slocie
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

                # Fallback na najtańszego dostępnego gracza z całej bazy, jeśli top25 się nie mieści
                if chosen_sub is None:
                    fallback_cands = valid[valid['position'] == b_pos].sort_values(by=['price', 'custom_score'], ascending=[True, False]).to_dict('records')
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

            # Automatyczny wybór Kapitana (C) i Wicekapitana (VC) z wyjściowej 11-stki
            starters_sorted_cap = sorted(starters, key=lambda x: x['custom_score'], reverse=True)
            cap_id = starters_sorted_cap[0]['id']
            vc_id = starters_sorted_cap[1]['id']

            # Suma punktów XI z wliczonym podwójnie Kapitanem (2x)
            total_xi_pred = round(sum(p['custom_score'] for p in starters) + starters_sorted_cap[0]['custom_score'], 2)
            total_bench_pred = round(sum(p['custom_score'] for p in bench_players), 2)

            # Wybieramy skład z najwyższym wynikiem XI (+ Kapitan), a przy remisie z mocniejszą ławką
            if (total_xi_pred > best_xi_score) or (total_xi_pred == best_xi_score and total_bench_pred > best_bench_score):
                best_xi_score = total_xi_pred
                best_bench_score = total_bench_pred
                best_total_cost = round(starters_cost + bench_cost, 1)

                pos_order = {'GKP': 1, 'DEF': 2, 'MID': 3, 'FWD': 4}
                starters_ordered = sorted(starters, key=lambda x: pos_order[x['position']])
                bench_ordered = sorted(bench_players, key=lambda x: (0 if x['position'] == 'GKP' else 1, -x['custom_score']))

                combined_rows = []
                for i, p in enumerate(starters_ordered, start=1):
                    row = dict(p)
                    row['position_x'] = i
                    row['is_captain'] = (p['id'] == cap_id)
                    row['is_vice_captain'] = (p['id'] == vc_id)
                    row['multiplier'] = 2 if p['id'] == cap_id else 1
                    row['curr_gw_pred'] = round(p['custom_score'], 2)
                    row['effective_curr_pred'] = round(p['custom_score'] * row['multiplier'], 2)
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
        team_id = st.number_input("Twoje Team ID z FPL", min_value=1, value=223032, step=1)
        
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
            components.html(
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

        if st.button("⚡ Wymuś pobranie danych TERAZ", use_container_width=True, type="primary"):
            st.cache_data.clear()
            st.rerun()

    # --- PRZETWARZANIE DANYCH DLA WYBRANEGO OKNA (gw_range_label) ---
    live_df = fetch_live_gameweek_points(current_gw)

    teams_df = pd.DataFrame(raw_data['teams'])
    fixture_analysis_df = analyze_teams_and_fixtures(
        fixtures_data, teams_df, start_gw, lookahead=lookahead_gws, form_window=form_window
    )
    players = prepare_players_dataframe(raw_data, fixture_analysis_df)
    all_analyzed_players = calculate_custom_score(
        players, current_gw=current_gw, live_df=live_df, w_xgi=w_xgi, w_form=w_form, w_fixture=w_fixture
    )

    # Osobna prognoza stricte dla OBECNEJ kolejki (current_gw), do porównania z punktami na żywo
    curr_gw_fixture_df = analyze_teams_and_fixtures(
        fixtures_data, teams_df, current_gw, lookahead=1, form_window=form_window
    )
    curr_gw_players = prepare_players_dataframe(raw_data, curr_gw_fixture_df)
    curr_gw_analyzed = calculate_custom_score(
        curr_gw_players, current_gw=current_gw, live_df=live_df, w_xgi=w_xgi, w_form=w_form, w_fixture=w_fixture
    )

    min_required_minutes = max(180, current_gw * 55)
    active_players = all_analyzed_players[all_analyzed_players['minutes'] >= min_required_minutes].copy()
    active_players['total_window_pts'] = (active_players['custom_score'] * lookahead_gws).round(2)

    my_squad, bank, transfer_cost = fetch_my_team(team_id, current_gw, all_analyzed_players, curr_gw_analyzed, live_df)

    # Wyliczamy Skład Idealny dla obecnej kolejki (current_gw) pod główny wskaźnik Team Rating AI
    curr_ideal_squad_df, curr_ideal_pred, _ = solve_optimal_squad(curr_gw_analyzed, budget=100.0)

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

        # Team Rating AI (%) dla obecnej kolejki względem Składu Idealnego (100%)
        ai_rating_pct = round((pred_starters_pts / curr_ideal_pred) * 100, 1) if curr_ideal_pred > 0 else 0.0
        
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
            f'<div style="font-size: 11px; color: #adb5bd; text-transform: uppercase; font-weight: 700;">Ocena AI (GW{current_gw})</div>'
            f'<div style="font-size: 26px; font-weight: 800; color: #02efff;">{ai_rating_pct}%</div>'
            f'<div style="font-size: 12px; color: #dee2e6;">Ideał: <b>{curr_ideal_pred:.1f} pkt</b></div>'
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

        # Klasyczne 5 kafelków metryk (w tym dedykowany kafelek Oceny AI)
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
            delta=f"Grający: {pred_played_pts} | Przed: {pred_remaining_pts}"
        )
        kpi3.metric(
            label=f"🤖 Rating AI (GW{current_gw})",
            value=f"{ai_rating_pct}%",
            delta=f"Ideał: {curr_ideal_pred:.1f} pkt (100%)",
            help="Stosunek prognozy Twojej wyjściowej 11-stki (z kapitanem) do prognozy Składu Idealnego na tę kolejkę."
        )
        kpi4.metric(
            label="🪑 Punkty na ławce",
            value=f"{bench_pts} pkt",
            delta=f"Zagrali w 1. składzie: {played_count}/11"
        )
        kpi5.metric(
            label="💰 Budżet w banku",
            value=f"£{bank:.1f}m",
            delta=f"Koszt transferów: -{transfer_cost} pkt" if transfer_cost > 0 else "Bez ujemnych pkt"
        )

    st.divider()

    # --- ZAKŁADKI GŁÓWNE ---
    tab1, tab2, tab_match, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "👕 Twój Skład (Boisko i Kapitan)",
        "🏆 Skład Idealny & Ocena AI",
        "🏟️ Centrum Meczowe",
        "🔄 Rekomendacje Transferowe",
        "🎯 Zastępstwa 1:1 (15 Miejsc)",
        "📊 Ranking Rynku",
        "🛡️ Siła Drużyn i Terminarz",
        "⚡ Weryfikacja Ligi (LIVE vs Prognoza)"
    ])

    # ZAKŁADKA 1: TWÓJ SKŁAD (BOISKO + ASYSTENT KAPITANA + TABELA SZCZEGÓŁÓW)
    with tab1:
        if my_squad is not None:
            # 1. Wizualne boisko jak w oficjalnym FPL
            render_fpl_pitch_view(my_squad, current_gw)
            
            # 2. ULEPSZENIE #4: Dedykowany Asystent Kapitana (C) z Twojego składu na wybrane okno (gw_range_label)
            st.subheader(f"👑 Asystent Kapitana (C) — Najlepszy wybór z Twojego składu na {gw_range_label}")
            st.caption("Ranking oparty o tzw. 'sufit punktowy' (połączenie prognozy xPts, własnego xG/90, zagrożenia bramkowego Threat oraz słabości obrony rywala).")
            
            cap_candidates = my_squad[my_squad['custom_score'] > 0].sort_values(by='captain_ceiling', ascending=False).head(3)
            if not cap_candidates.empty:
                cap_cols = st.columns(len(cap_candidates))
                medals = ["🥇 Wybór #1 (Kapitan)", "🥈 Wybór #2 (Wicekapitan)", "🥉 Wybór #3 (Alternatywa)"]
                for idx, (_, cand) in enumerate(cap_candidates.iterrows()):
                    with cap_cols[idx]:
                        with st.container(border=True):
                            st.markdown(f"**{medals[idx]}**")
                            st.markdown(f"### {cand['web_name']} ({cand['club']})")
                            st.markdown(
                                f"🎯 Prognoza ({gw_range_label}): **`{cand['custom_score']:.2f} pkt`** (z C: **`{cand['custom_score']*2:.1f} pkt`**)\n\n"
                                f"🚀 Sufit kapitański: **`{cand['captain_ceiling']:.2f}`** | Pewność min.: **`{int(cand['minutes_reliability']*100)}%`**\n\n"
                                f"📅 Mecze: **{cand['next_fixtures']}** (Atak: `x{cand['att_fixture_mult']:.2f}`)"
                            )
            
            st.divider()
            
            # 3. Szczegółowa tabela porównawcza pod boiskiem (domyślnie rozwinięta!)
            st.subheader(f"📊 Weryfikacja modelu: Prognoza na GW{current_gw} vs Punkty na żywo")
            pred_col_label = f"Prognoza ({gw_range_label})" if lookahead_gws == 1 else f"Śr. prognoza ({gw_range_label})"
            display_squad = my_squad[[
                'rola', 'web_name', 'club', 'position', 'curr_gw_fixture', 'live_minutes',
                'curr_gw_pred', 'effective_curr_pred', 'effective_live_pts', 'live_vs_pred_diff',
                'next_fixtures', 'custom_score'
            ]].rename(columns={
                'rola': 'Rola',
                'web_name': 'Piłkarz',
                'club': 'Klub',
                'position': 'Poz.',
                'curr_gw_fixture': f'Mecz GW{current_gw}',
                'live_minutes': f'Min. (GW{current_gw})',
                'curr_gw_pred': 'Prognoza (1x)',
                'effective_curr_pred': f'Prognoza GW{current_gw} (z C)',
                'effective_live_pts': 'Pkt LIVE',
                'live_vs_pred_diff': 'Różnica (+/-)',
                'next_fixtures': f'Terminarz ({gw_range_label})',
                'custom_score': pred_col_label
            })
            st.dataframe(
                display_squad,
                use_container_width=True,
                hide_index=True,
                column_config={
                    pred_col_label: st.column_config.ProgressColumn(
                        pred_col_label, format="%.2f", min_value=0, max_value=float(all_analyzed_players['custom_score'].max())
                    )
                }
            )
        else:
            st.warning("Nie udało się pobrać składu. Sprawdź poprawność Team ID w panelu po lewej.")

    # ZAKŁADKA 2 (NOWA): SKŁAD IDEALNY & OCENA SKŁADU AI (TEAM RATING)
    with tab2:
        st.subheader("🏆 Skład Idealny (Optymalizator AI £100.0m) & Team Rating")
        st.info(
            "**Jak działa hybrydowy Skład Idealny?** Przed startem kolejki optymalizator bazuje wyłącznie na prognozach "
            "przedmeczowych (`xPts`). W trakcie trwania kolejki model na bieżąco aktualizuje swoje wyliczenia o realne "
            "wydarzenia z boiska — dzięki czemu Skład Idealny płynnie ewoluuje w **Drużynę Kolejki w budżecie £100.0m**, "
            "a Twój **Rating AI (%)** pokazuje, jak blisko absolutnego sufitu punktowego jest Twój skład."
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

        # Liczymy prognozę dla wybranego single-GW (ideal_gw)
        ideal_fix_df = analyze_teams_and_fixtures(
            fixtures_data, teams_df, ideal_gw, lookahead=1, form_window=form_window
        )
        ideal_players_base = prepare_players_dataframe(raw_data, ideal_fix_df)
        ideal_players_scored = calculate_custom_score(
            ideal_players_base, current_gw=current_gw, live_df=live_df, w_xgi=w_xgi, w_form=w_form, w_fixture=w_fixture
        )

        ideal_squad_df, ideal_total_pred, ideal_cost = solve_optimal_squad(ideal_players_scored, budget=ideal_budget)

        if ideal_squad_df is not None:
            # Dołączamy punkty LIVE (jeśli ideal_gw == current_gw) lub historyczne (jeśli ideal_gw < current_gw)
            gw_live_ref = live_df if ideal_gw == current_gw else fetch_live_gameweek_points(ideal_gw)
            if gw_live_ref is not None and not gw_live_ref.empty and 'id' in gw_live_ref.columns:
                l_cols = [c for c in ['id', 'live_points', 'live_minutes', 'live_bonus'] if c in gw_live_ref.columns]
                ideal_squad_df = pd.merge(ideal_squad_df, gw_live_ref[l_cols], on='id', how='left')

            for col in ['live_points', 'live_minutes', 'live_bonus']:
                if col not in ideal_squad_df.columns:
                    ideal_squad_df[col] = 0
                else:
                    ideal_squad_df[col] = ideal_squad_df[col].fillna(0).astype(int)

            ideal_squad_df['effective_live_pts'] = ideal_squad_df['live_points'] * ideal_squad_df['multiplier']
            ideal_live_sum = int(ideal_squad_df[ideal_squad_df['position_x'] <= 11]['effective_live_pts'].sum())
            ideal_diff_sum = round(ideal_live_sum - ideal_total_pred, 2)

            # --- KARTA OCENY SKŁADU AI (TEAM RATING %) ---
            if my_squad is not None:
                # Obliczamy prognozę Twojego składu dokładnie dla wybranego ideal_gw (z Twoim kapitanem)
                my_ideal_gw_map = dict(zip(ideal_players_scored['id'], ideal_players_scored['custom_score']))
                my_starters = my_squad[my_squad['position_x'] <= 11].copy()
                my_starters['gw_single_pred'] = my_starters['id'].map(my_ideal_gw_map).fillna(0.0)
                my_xi_pred_total = round((my_starters['gw_single_pred'] * my_starters['multiplier']).sum(), 2)

                team_rating_pct = round((my_xi_pred_total / ideal_total_pred) * 100, 1) if ideal_total_pred > 0 else 0.0
                pts_gap = round(ideal_total_pred - my_xi_pred_total, 2)

                if team_rating_pct >= 90:
                    rating_grade = "ELITA (Poziom Wildcard / Free Hit)"
                    rating_color = "#00ff87"
                elif team_rating_pct >= 80:
                    rating_grade = "BARDZO MOCNY SKŁAD"
                    rating_color = "#02efff"
                elif team_rating_pct >= 70:
                    rating_grade = "SOLIDNY SKŁAD"
                    rating_color = "#ffd166"
                else:
                    rating_grade = "WYMAGA WZMOCNIEŃ"
                    rating_color = "#ff6b6b"

                rating_banner = (
                    f'<div style="background: linear-gradient(135deg, #1b1f3b 0%, #2b193d 55%, #123524 100%); '
                    f'border: 2px solid {rating_color}; border-radius: 16px; padding: 18px 22px; margin: 10px 0 18px 0; '
                    f'box-shadow: 0 8px 24px rgba(0,0,0,0.35); color: #ffffff; font-family: Inter, sans-serif;">'
                    f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">'
                    f'<div>'
                    f'<div style="font-size: 12px; text-transform: uppercase; letter-spacing: 1.2px; color: {rating_color}; font-weight: 700;">'
                    f'🤖 OCENA SKŁADU AI (TEAM RATING) — GW{ideal_gw}</div>'
                    f'<div style="font-size: 32px; font-weight: 900; margin-top: 4px; color: {rating_color};">'
                    f'{team_rating_pct}% <span style="font-size: 16px; font-weight: 700; color: #f8f9fa;">({rating_grade})</span>'
                    f'</div>'
                    f'<div style="font-size: 13px; color: #dee2e6; margin-top: 4px;">'
                    f'Twój skład (GW{ideal_gw}): <b>{my_xi_pred_total:.2f} prog. pkt</b> &nbsp;|&nbsp; '
                    f'Skład Idealny (100%): <b>{ideal_total_pred:.2f} prog. pkt</b> &nbsp;|&nbsp; '
                    f'Strata do ideału: <b>-{pts_gap:.2f} pkt</b>'
                    f'</div>'
                    f'</div>'
                    f'<div style="display: flex; gap: 10px; flex-wrap: wrap;">'
                    f'<div style="text-align: right; background: rgba(0,0,0,0.35); padding: 10px 16px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.15);">'
                    f'<div style="font-size: 11px; color: #adb5bd; text-transform: uppercase; font-weight: 700;">Suma Składu Idealnego</div>'
                    f'<div style="font-size: 18px; font-weight: 800; color: #02efff;">Prog: {ideal_total_pred:.2f} pkt</div>'
                    f'<div style="font-size: 18px; font-weight: 800; color: #00ff87;">LIVE: {ideal_live_sum} pkt <span style="font-size: 12px; font-weight: 600;">({ideal_diff_sum:+.1f})</span></div>'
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
                f"**Suma 11-stki (z C):** Prognoza **`{ideal_total_pred:.2f} pkt`** vs Rzeczywiste **`{ideal_live_sum} pkt`** | "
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
                st.dataframe(ideal_table, use_container_width=True, hide_index=True)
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

            # Przeliczamy prognozy i mnożniki dokładnie pod wybraną kolejkę match_gw
            mc_fix_df = analyze_teams_and_fixtures(
                fixtures_data, teams_df, match_gw, lookahead=1, form_window=form_window
            )
            mc_players_base = prepare_players_dataframe(raw_data, mc_fix_df)
            mc_live_ref = live_df if match_gw == current_gw else fetch_live_gameweek_points(match_gw)
            mc_players_scored = calculate_custom_score(
                mc_players_base, current_gw=current_gw, live_df=mc_live_ref, w_xgi=w_xgi, w_form=w_form, w_fixture=w_fixture
            )

            if mc_live_ref is not None and not mc_live_ref.empty and 'id' in mc_live_ref.columns:
                l_cols = [c for c in ['id', 'live_points', 'live_minutes', 'live_goals', 'live_assists', 'live_bonus'] if c in mc_live_ref.columns]
                mc_players_scored = pd.merge(mc_players_scored, mc_live_ref[l_cols], on='id', how='left')

            for col in ['live_points', 'live_minutes', 'live_goals', 'live_assists', 'live_bonus']:
                if col not in mc_players_scored.columns:
                    mc_players_scored[col] = 0
                else:
                    mc_players_scored[col] = mc_players_scored[col].fillna(0).astype(int)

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
                st.markdown(
                    f"**11-stka:** Prognoza **`{xi_pred_sum:.2f} pkt`** vs LIVE **`{xi_live_sum} pkt`** "
                    f"*(Cała kadra z ławką: **{all_live_sum} pkt**)*"
                )

                def format_squad_table(df_sub):
                    tbl = df_sub[[
                        'position', 'web_name', 'price', 'custom_score',
                        'live_minutes', 'live_points', 'live_bonus', 'diff_pts'
                    ]].rename(columns={
                        'position': 'Poz.',
                        'web_name': 'Piłkarz',
                        'price': 'Cena',
                        'custom_score': 'Prognoza',
                        'live_minutes': 'Min.',
                        'live_points': 'Pkt LIVE',
                        'live_bonus': 'Bonus',
                        'diff_pts': 'Bilans (+/-)'
                    })
                    return tbl

                st.markdown("**🟢 Wyjściowa 11-stka (Podstawowy skład)**")
                st.dataframe(format_squad_table(starters_part), use_container_width=True, hide_index=True, height=425)

                # Wyróżnienie rezerwowych, którzy weszli z ławki w trakcie meczu (nawet na 1-10 minut!)
                active_subs = subs_and_rest[subs_and_rest['live_minutes'] > 0]
                if not active_subs.empty:
                    st.markdown("**🔄 Zmiany / Rezerwowi, którzy weszli z ławki:**")
                    st.dataframe(format_squad_table(active_subs), use_container_width=True, hide_index=True)

                with st.expander(f"📋 Pozostali zawodnicy w kadrze {club_short} ({len(subs_and_rest)} graczy)", expanded=False):
                    # Pokazujemy aktywnych zawodników z kadry (minuty w sezonie > 0 lub prognoza > 0)
                    relevant_rest = subs_and_rest[(subs_and_rest['minutes'] > 0) | (subs_and_rest['live_minutes'] > 0) | (subs_and_rest['custom_score'] > 0)]
                    st.dataframe(format_squad_table(relevant_rest), use_container_width=True, hide_index=True)

            col_home, col_away = st.columns(2)
            with col_home:
                render_team_match_column(home_short, home_full, match_started_flag)
            with col_away:
                render_team_match_column(away_short, away_full, match_started_flag)

    # ZAKŁADKA 3: REKOMENDJE TRANSFEROWE
    with tab3:
        if my_squad is not None:
            st.subheader(f"Sugerowane ruchy na okres {gw_range_label} (Budżet w banku: £{bank:.1f}m)")
            suggestions_by_pos = get_transfer_suggestions(my_squad, active_players, bank)
            
            for pos_label, moves in suggestions_by_pos.items():
                st.markdown(f"### {pos_label}")
                if not moves:
                    st.info(f"Brak wyraźnie lepszych opcji w formacji **{pos_label}** w ramach obecnego budżetu.")
                    continue
                
                cols = st.columns(len(moves))
                for idx, move in enumerate(moves):
                    p_out = move['out']
                    p_in = move['in']
                    with cols[idx]:
                        with st.container(border=True):
                            st.markdown(f"**Opcja #{idx+1}** &nbsp; :green[**+{move['gain']} pkt ({gw_range_label})**]")
                            st.markdown(f"🔴 **SPRZEDAJ:** {p_out['web_name']} ({p_out['club']}) — `£{p_out['price']}m`")
                            st.caption(f"Rola: {p_out['rola']} | Prognoza ({gw_range_label}): {p_out['custom_score']} | Mecze: {p_out['next_fixtures']}")
                            st.markdown(f"🟢 **KUP:** {p_in['web_name']} ({p_in['club']}) — `£{p_in['price']}m`")
                            st.caption(f"xGI/90: {p_in['xGI_per_90']} | Prognoza ({gw_range_label}): {p_in['custom_score']} | Mecze: {p_in['next_fixtures']}")
                            st.markdown(f"💰 Zostanie w banku: **£{move['rem_bank']}m**")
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
            fixed_3gw_df = analyze_teams_and_fixtures(
                fixtures_data, teams_df, start_gw, lookahead=3, form_window=form_window
            )
            next_3_map = dict(zip(fixed_3gw_df['club_name'], fixed_3gw_df['next_fixtures']))

            only_upgrades = st.checkbox("Pokaż tylko transfery dające zysk punktowy (> 0.0 pkt)", value=False)
            replacements_list = get_all_15_replacements(my_squad, active_players, bank, top_n=3)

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

                    # Układ 4 kolumn: [1.3 Twój piłkarz] | [1.0 Prop #1] | [1.0 Prop #2] | [1.0 Prop #3]
                    row_cols = st.columns([1.3, 1.0, 1.0, 1.0])

                    # LEWA KARTA: Twój obecny zawodnik (bez punktów live, zawsze z 3 kolejnymi rywalami)
                    with row_cols[0]:
                        with st.container(border=True):
                            st.markdown(f"🔵 **TWÓJ GRACZ** &nbsp; `{p_out['rola']}`")
                            st.markdown(f"#### {p_out['web_name']} ({p_out['club']})")
                            st.markdown(
                                f"💰 Cena: **`£{p_out['price']}m`** (Max budżet: `£{item['max_budget']}m`)\n\n"
                                f"🎯 Prognoza ({gw_range_label}): **`{p_out['custom_score']} pkt`**\n\n"
                                f"📅 **3 kolejne mecze:**\n`{p_out_3_fixtures}`"
                            )

                    # PRAWE 3 KARTY: Propozycje rynkowe na wybrane okno (gw_range_label)
                    for c_idx in range(3):
                        with row_cols[c_idx + 1]:
                            if c_idx < len(cands):
                                cand_info = cands[c_idx]
                                p_in = cand_info['in']
                                gain = cand_info['gain']
                                gain_badge = f":green[**+{gain} pkt**]" if gain > 0 else f":orange[**{gain} pkt**]"
                                with st.container(border=True):
                                    st.markdown(f"🟢 **OPCJA #{c_idx+1}** &nbsp; {gain_badge}")
                                    st.markdown(f"#### {p_in['web_name']} ({p_in['club']})")
                                    st.markdown(
                                        f"💰 Cena: **`£{p_in['price']}m`** (Bank po: `£{cand_info['rem_bank']}m`)\n\n"
                                        f"🎯 Prognoza ({gw_range_label}): **`{p_in['custom_score']} pkt`**\n\n"
                                        f"📅 **Terminarz ({gw_range_label}):**\n`{p_in['next_fixtures']}`"
                                    )
                            else:
                                with st.container(border=True):
                                    st.markdown(f"⚪ **OPCJA #{c_idx+1}**")
                                    st.caption("Brak lepszej opcji w budżecie / limicie klubowym.")

            st.divider()
            with st.expander("📋 Widok kompaktowy (lista tekstowa z dodatkowymi statystykami xGI i pewnością minut)", expanded=False):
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
            'minutes_reliability', 'form', 'xGI_per_90', 'next_fixtures', 'custom_score'
        ]
        if lookahead_gws > 1:
            cols_to_show.append('total_window_pts')
        cols_to_show.append('value_ratio')

        rename_map = {
            'web_name': 'Piłkarz', 'club': 'Klub', 'position': 'Poz.', 'price': 'Cena (£m)',
            'total_points': 'Pkt', 'minutes_reliability': 'Pewność min.', 'form': 'Forma', 'xGI_per_90': 'xGI/90 (wygł.)',
            'next_fixtures': f'Terminarz ({gw_range_label})',
            'custom_score': f'Prognoza ({gw_range_label})' if lookahead_gws == 1 else f'Śr. pkt/mecz ({gw_range_label})',
            'total_window_pts': f'Suma pkt ({gw_range_label})',
            'value_ratio': 'Opłacalność (pkt/£m)'
        }

        display_market = filtered_market.sort_values(by='custom_score', ascending=False)[cols_to_show].rename(columns=rename_map)

        st.dataframe(display_market, use_container_width=True, hide_index=True, height=550)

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
        st.dataframe(display_teams, use_container_width=True, hide_index=True)

    # ZAKŁADKA 7: WERYFIKACJA CAŁEJ LIGI (WSZYSCY PIŁKARZE: PROGNOZA VS PUNKTY LIVE)
    with tab7:
        st.subheader(f"⚡ Wszyscy piłkarze Premier League — Prognoza vs Rzeczywiste punkty LIVE (GW{current_gw})")
        st.caption("Porównaj wyliczone wskaźniki modelu z faktycznym dorobkiem punktowym w trwającej kolejce dla całej ligi.")

        # Łączymy prognozę na bieżącą kolejkę (curr_gw_analyzed) z danymi LIVE oraz wybranym oknem (gw_range_label)
        league_live_df = curr_gw_analyzed.copy()
        
        if live_df is not None and not live_df.empty and 'id' in live_df.columns:
            live_cols = [c for c in ['id', 'live_points', 'live_minutes', 'live_bonus'] if c in live_df.columns]
            league_live_df = pd.merge(league_live_df, live_df[live_cols], on='id', how='left')

        for col in ['live_points', 'live_minutes', 'live_bonus']:
            if col not in league_live_df.columns:
                league_live_df[col] = 0
            else:
                league_live_df[col] = league_live_df[col].fillna(0).astype(int)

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
            'minutes_reliability', 'xGI_per_90', 'captain_ceiling',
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

        st.dataframe(display_league, use_container_width=True, hide_index=True, height=600)

    # Stopka informacyjna
    st.divider()
    st.caption(
        "⚽ **FPL_py** — Niezależny projekt fanowski w Pythonie do użytku osobistego, niepowiązany z Premier League. "
        "Dane pochodzą z publicznego API Fantasy Premier League."
    )

if __name__ == "__main__":
    main()