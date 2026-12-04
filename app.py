import inspect
import re
import pandas as pd
import streamlit as st
from src.data_fetcher import LEAGUE_DIRECTORY
from src.sheets_db import SheetsDB
from src.updater import run_daily_pipeline

st.set_page_config(
    page_title="Sports AI Predictor & Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .market-box {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 10px;
        padding: 12px 14px;
        height: 100%;
    }
    .market-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.75;
        margin-bottom: 6px;
    }
    .market-item {
        font-size: 0.92rem;
        margin: 3px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_db() -> SheetsDB:
    return SheetsDB()


@st.cache_data(ttl=120)
def load_all_sheets():
    db = get_db()
    cfg = db.get_config()
    clubs = db.get_table_df("Clubs_DB")
    fixtures = db.get_table_df("Fixtures_Raw")
    preds = db.get_table_df("Predictions_Log")
    return cfg, clubs, fixtures, preds


def _compute_accuracy_stats(preds_df: pd.DataFrame) -> dict:
    """Parse Outcome_Grade strings including 1X2, DC, OU, HT, BTTS, Score1+, and Corners."""
    if preds_df.empty or "Outcome_Grade" not in preds_df.columns:
        return {"graded_matches": 0, "overall_hit_rate": 0.0, "market_rates": {}}

    graded = preds_df[
        preds_df["Outcome_Grade"].astype(str).str.strip().ne("PENDING")
        & preds_df["Outcome_Grade"].astype(str).str.strip().ne("")
    ]
    if graded.empty:
        return {"graded_matches": 0, "overall_hit_rate": 0.0, "market_rates": {}}

    total_won = 0
    total_picks = 0
    market_tallies = {
        "1X2": [0, 0],
        "DC": [0, 0],
        "OU": [0, 0],
        "HT": [0, 0],
        "BTTS": [0, 0],
        "Score1+": [0, 0],
        "Corners": [0, 0],
    }

    for grade_str in graded["Outcome_Grade"].astype(str):
        for m_key in market_tallies:
            escaped_key = re.escape(m_key)
            match = re.search(rf"{escaped_key}:(WON|LOST)", grade_str)
            if match:
                market_tallies[m_key][1] += 1
                total_picks += 1
                if match.group(1) == "WON":
                    market_tallies[m_key][0] += 1
                    total_won += 1

    overall_rate = round((total_won / total_picks) * 100, 1) if total_picks else 0.0
    market_rates = {
        k: round((v[0] / v[1]) * 100, 1) for k, v in market_tallies.items() if v[1] > 0
    }
    return {
        "graded_matches": len(graded),
        "overall_hit_rate": overall_rate,
        "market_rates": market_rates,
    }


# --- Load Live Data ---
try:
    cfg, clubs_df, fixtures_df, preds_df = load_all_sheets()
except Exception as exc:
    st.error(f"Could not connect to Google Sheets (`Sports_AI_Predictor_DB`): {exc}")
    st.stop()

# --- Sidebar: Sport / League Switcher & Pipeline Controls ---
with st.sidebar:
    st.title("⚙️ Control Center")
    st.caption(f"Last Sync: **{cfg.get('LAST_UPDATED', 'Never')}**")

    sports_list = list(LEAGUE_DIRECTORY.keys())
    current_sport = cfg.get("SPORT", "Football")
    sport_idx = sports_list.index(current_sport) if current_sport in sports_list else 0
    selected_sport = st.selectbox("Sport", sports_list, index=sport_idx)

    league_map = LEAGUE_DIRECTORY[selected_sport]
    league_codes = list(league_map.keys())
    current_code = cfg.get("LEAGUE_CODE", league_codes[0])
    code_idx = league_codes.index(current_code) if current_code in league_codes else 0

    selected_code = st.selectbox(
        "League / Competition",
        league_codes,
        index=code_idx,
        format_func=lambda c: f"{league_map[c]['name']} ({c})",
    )
    selected_league_name = league_map[selected_code]["name"]

    days_ahead = st.slider(
        "Forecast Window (Days Ahead)",
        min_value=1,
        max_value=14,
        value=int(cfg.get("DAYS_AHEAD", 7)),
    )

    col_save, col_run = st.columns(2)
    with col_save:
        if st.button("💾 Save Config", use_container_width=True):
            get_db().update_config(
                {
                    "SPORT": selected_sport,
                    "LEAGUE_CODE": selected_code,
                    "LEAGUE_NAME": selected_league_name,
                    "DAYS_AHEAD": days_ahead,
                }
            )
            load_all_sheets.clear()
            st.success("Config saved!")
            st.rerun()

    with col_run:
        if st.button("🚀 Sync & Predict", type="primary", use_container_width=True):
            get_db().update_config(
                {
                    "SPORT": selected_sport,
                    "LEAGUE_CODE": selected_code,
                    "LEAGUE_NAME": selected_league_name,
                    "DAYS_AHEAD": days_ahead,
                }
            )
            with st.spinner(
                f"Fetching {selected_league_name} ({days_ahead}d window) & running Gemini predictions..."
            ):
                sig = inspect.signature(run_daily_pipeline)
                if "sport" in sig.parameters:
                    summary = run_daily_pipeline(
                        sport=selected_sport,
                        league_code=selected_code,
                        days_ahead=days_ahead,
                    )
                else:
                    summary = run_daily_pipeline()
            load_all_sheets.clear()
            st.success(
                f"Done! Synced {summary['fixtures_synced']} fixtures, "
                f"{summary['clubs_synced']} clubs, {summary['predictions_generated']} predictions."
            )
            st.rerun()

    st.divider()
    if st.button("🔄 Refresh Sheet Cache", use_container_width=True):
        load_all_sheets.clear()
        st.rerun()

# --- Header & KPI Summary ---
is_football = selected_sport.lower() == "football"
st.title(f"{'⚽' if is_football else '🏀'} Sports AI Predictor — {selected_league_name}")
st.caption(
    f"Forecast window: next **{days_ahead} days** • Automated multi-market intelligence backed by Google Sheets & Gemini."
)

league_preds = (
    preds_df[preds_df["League"].astype(str).str.strip() == selected_league_name].copy()
    if not preds_df.empty and "League" in preds_df.columns
    else pd.DataFrame()
)
league_clubs = (
    clubs_df[clubs_df["League"].astype(str).str.strip() == selected_league_name].copy()
    if not clubs_df.empty and "League" in clubs_df.columns
    else pd.DataFrame()
)
league_fixtures = (
    fixtures_df[fixtures_df["League"].astype(str).str.strip() == selected_league_name].copy()
    if not fixtures_df.empty and "League" in fixtures_df.columns
    else pd.DataFrame()
)

acc = _compute_accuracy_stats(preds_df)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Predictions", len(league_preds))
k2.metric("Tracked Clubs", len(league_clubs))
k3.metric(
    "Avg Model Confidence",
    f"{pd.to_numeric(league_preds['Confidence_Score'], errors='coerce').mean():.0f}%"
    if not league_preds.empty
    else "—",
)
k4.metric(
    "Settled Market Hit Rate",
    f"{acc['overall_hit_rate']}%" if acc["graded_matches"] > 0 else "Awaiting Results",
    f"{acc['graded_matches']} settled matches" if acc["graded_matches"] > 0 else None,
)

st.divider()

# --- Main Navigation Tabs ---
tab_preds, tab_clubs, tab_fixtures, tab_perf = st.tabs(
    [
        "🎯 Match Predictions",
        "📊 Club Database & Splits",
        "📅 Fixtures & Results",
        "🏆 Model Accuracy & Grades",
    ]
)

# ==========================================
# TAB 1: MATCH PREDICTIONS (SPORT-AWARE)
# ==========================================
with tab_preds:
    if league_preds.empty:
        st.info(
            f"No predictions found for **{selected_league_name}** yet. "
            "Click **🚀 Sync & Predict** in the sidebar to pull fixtures and generate predictions."
        )
    else:
        league_preds["Confidence_Score"] = pd.to_numeric(
            league_preds["Confidence_Score"], errors="coerce"
        ).fillna(0)

        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            search_team = st.text_input("Filter by club name", placeholder="e.g. Arsenal, Leeds, Lakers...")
        with f2:
            min_conf = st.slider("Min Confidence (%)", 0, 95, 50, step=5)
        with f3:
            status_filter = st.selectbox("Status", ["All", "PENDING", "Graded Only"])

        filtered = league_preds[league_preds["Confidence_Score"] >= min_conf].copy()
        if search_team.strip():
            filtered = filtered[
                filtered["Fixture"].astype(str).str.contains(search_team.strip(), case=False, na=False)
            ]
        if status_filter == "PENDING":
            filtered = filtered[filtered["Outcome_Grade"].astype(str).str.strip() == "PENDING"]
        elif status_filter == "Graded Only":
            filtered = filtered[filtered["Outcome_Grade"].astype(str).str.strip() != "PENDING"]

        st.subheader(f"Match Analysis Cards ({len(filtered)} matches)")

        for _, row in filtered.iterrows():
            conf_val = int(row.get("Confidence_Score", 0))
            grade_badge = row.get("Outcome_Grade", "PENDING")
            with st.container(border=True):
                h_col1, h_col2 = st.columns([3, 1])
                with h_col1:
                    st.markdown(f"### {row.get('Fixture', '')}")
                    st.caption(f"🕒 {row.get('Match_Date', '')}  •  Grade: **{grade_badge}**")
                with h_col2:
                    st.metric("Confidence", f"{conf_val}%")

                if is_football:
                    c_win, c_goals, c_corners = st.columns(3)
                    with c_win:
                        st.markdown(
                            f"""
                            <div class="market-box">
                                <div class="market-title">🏆 Win & Result Markets</div>
                                <div class="market-item"><b>1X2 Pick:</b> {row.get('1X2_Pick', '—')}</div>
                                <div class="market-item"><b>Probabilities:</b> {row.get('1X2_Probs', '—')}</div>
                                <div class="market-item"><b>Double Chance:</b> {row.get('Double_Chance', '—')}</div>
                                <div class="market-item"><b>Draw No Bet:</b> {row.get('Draw_No_Bet', '—')}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c_goals:
                        st.markdown(
                            f"""
                            <div class="market-box">
                                <div class="market-title">⚽ Full-Time & Half-Time Goals</div>
                                <div class="market-item"><b>Main Line:</b> {row.get('Goals_Or_Pts_OU_Main', '—')}</div>
                                <div class="market-item"><b>1st Half (HT) O/U 0.5:</b> {row.get('HT_Goals_OU', '—')}</div>
                                <div class="market-item"><b>1+ Goal Team:</b> {row.get('Team_To_Score_1Plus', '—')}</div>
                                <div class="market-item"><b>FT O/U 1.5 / 2.5:</b> {row.get('Goals_OU_1_5', '—')} | {row.get('Goals_OU_2_5', '—')}</div>
                                <div class="market-item"><b>FT O/U 3.5 | BTTS:</b> {row.get('Goals_OU_3_5', '—')} | {row.get('BTTS_Pick', '—')}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c_corners:
                        st.markdown(
                            f"""
                            <div class="market-box">
                                <div class="market-title">🚩 Corner Markets</div>
                                <div class="market-item"><b>Corners O/U 8.5:</b> {row.get('Corners_OU_8_5', '—')}</div>
                                <div class="market-item"><b>Corners O/U 9.5:</b> {row.get('Corners_OU_9_5', '—')}</div>
                                <div class="market-item"><b>Corners O/U 10.5:</b> {row.get('Corners_OU_10_5', '—')}</div>
                                <div class="market-item"><b>Most Corners:</b> {row.get('Most_Corners_Pick', '—')}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    c_ml, c_tot = st.columns(2)
                    with c_ml:
                        st.markdown(
                            f"""
                            <div class="market-box">
                                <div class="market-title">🏀 Moneyline & Point Spread</div>
                                <div class="market-item"><b>Moneyline Winner:</b> {row.get('1X2_Pick', '—')}</div>
                                <div class="market-item"><b>Win Probabilities:</b> {row.get('1X2_Probs', '—')}</div>
                                <div class="market-item"><b>Spread Lean:</b> {row.get('Draw_No_Bet', '—')}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c_tot:
                        st.markdown(
                            f"""
                            <div class="market-box">
                                <div class="market-title">📈 Game Total & Team Scoring</div>
                                <div class="market-item"><b>Game Total O/U:</b> {row.get('Goals_Or_Pts_OU_Main', '—')}</div>
                                <div class="market-item"><b>Scoring Depth:</b> {row.get('BTTS_Pick', '—')}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                st.info(f"**Tactical Reasoning:** {row.get('Tactical_Reasoning', '')}")

        with st.expander("📋 Full Multi-Market Comparison Table & CSV Export"):
            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Confidence_Score": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0,
                        max_value=100,
                        format="%d%%",
                    )
                },
            )
            st.download_button(
                "⬇️ Download Predictions CSV",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_code}_predictions.csv",
                mime="text/csv",
            )

# ==========================================
# TAB 2: CLUB DATABASE & VENUE SPLITS
# ==========================================
with tab_clubs:
    if league_clubs.empty:
        st.info(f"No club statistics loaded for **{selected_league_name}** yet.")
    else:
        st.subheader(f"{selected_league_name} — Venue Splits, HT Rates & Squad Intel")
        display_cols = [
            "League_Rank",
            "Club_Name",
            "Played",
            "Wins",
            "Draws",
            "Losses",
            "Goals_Or_Pts_For",
            "Goals_Or_Pts_Against",
            "Home_Split_Stats",
            "Away_Split_Stats",
            "HT_Goal_Rates",
            "Avg_For_Last5",
            "Avg_Against_Last5",
            "Avg_Corners_For",
            "Avg_Corners_Against",
            "Form_Last5",
            "Injury_News_Summary",
            "Updated_At",
        ]
        available_cols = [c for c in display_cols if c in league_clubs.columns]
        st.dataframe(league_clubs[available_cols], use_container_width=True, hide_index=True)

# ==========================================
# TAB 3: FIXTURES & LIVE RESULTS
# ==========================================
with tab_fixtures:
    if league_fixtures.empty:
        st.info(f"No fixtures stored for **{selected_league_name}** yet.")
    else:
        st_opt = st.radio(
            "Filter Match Status",
            ["All", "Scheduled", "Live", "Completed"],
            horizontal=True,
        )
        fx_view = (
            league_fixtures
            if st_opt == "All"
            else league_fixtures[league_fixtures["Status"].astype(str).str.strip() == st_opt]
        )
        st.dataframe(fx_view, use_container_width=True, hide_index=True)

# ==========================================
# TAB 4: MODEL ACCURACY & GRADES
# ==========================================
with tab_perf:
    st.subheader("Post-Match Grading & Historical Accuracy")
    if acc["graded_matches"] == 0:
        st.info(
            "No completed matches have been graded yet. Once scheduled matches finish, "
            "the daily updater automatically fetches final scores, HT scores & corners and grades every market here."
        )
    else:
        m_cols = st.columns(len(acc["market_rates"]) or 1)
        for idx, (m_name, rate) in enumerate(acc["market_rates"].items()):
            m_cols[idx].metric(f"{m_name} Accuracy", f"{rate}%")

        graded_df = preds_df[
            preds_df["Outcome_Grade"].astype(str).str.strip().ne("PENDING")
            & preds_df["Outcome_Grade"].astype(str).str.strip().ne("")
        ]
        perf_cols = [
            c
            for c in [
                "Match_Date",
                "League",
                "Fixture",
                "1X2_Pick",
                "Goals_Or_Pts_OU_Main",
                "HT_Goals_OU",
                "Team_To_Score_1Plus",
                "BTTS_Pick",
                "Corners_OU_9_5",
                "Confidence_Score",
                "Outcome_Grade",
            ]
            if c in graded_df.columns
        ]
        st.dataframe(graded_df[perf_cols], use_container_width=True, hide_index=True)