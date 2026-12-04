from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import requests
from src.data_fetcher import LEAGUE_DIRECTORY, _espn_sport_path, sync_league_data
from src.predictor import generate_predictions_for_scheduled
from src.sheets_db import SheetsDB


def _fetch_match_summary_stats(sport: str, league_code: str, raw_event_id: str) -> Tuple[str, str]:
    """
    Fetch (Actual_HT_Score, Actual_Total_Corners) from ESPN's match summary endpoint
    for completed Football matches (e.g., ('1-0', '11')).
    """
    if sport.lower() != "football":
        return "N/A", "0"

    league_info = LEAGUE_DIRECTORY.get(sport, {}).get(league_code)
    if not league_info:
        return "", ""

    sport_path = _espn_sport_path(sport)
    slug = league_info["slug"]
    url = f"https://site.api.espn.com/apis/site/v2/sports/{sport_path}/{slug}/summary"

    try:
        resp = requests.get(url, params={"event": raw_event_id}, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return "", ""

    # 1. Extract Total Corners from team boxscore statistics
    total_corners = 0
    corners_found = False
    for team_box in data.get("boxscore", {}).get("teams", []):
        for stat in team_box.get("statistics", []):
            if stat.get("name") in ("wonCorners", "corners"):
                total_corners += int(float(stat.get("displayValue", 0)))
                corners_found = True
    corners_str = str(total_corners) if corners_found else ""

    # 2. Extract First-Half (HT) Score from linescores (period 1)
    ht_str = ""
    competitions = data.get("header", {}).get("competitions", [])
    if competitions:
        competitors = competitions[0].get("competitors", [])
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)

        if home and away:
            h_lines = home.get("linescores", [])
            a_lines = away.get("linescores", [])
            if h_lines and a_lines:
                try:
                    h_ht = int(float(h_lines[0].get("value", h_lines[0].get("displayValue", 0))))
                    a_ht = int(float(a_lines[0].get("value", a_lines[0].get("displayValue", 0))))
                    ht_str = f"{h_ht}-{a_ht}"
                except (ValueError, TypeError):
                    ht_str = ""

            # Fallback: tally 1st-half goals from keyEvents if linescores are absent
            if not ht_str and "keyEvents" in data:
                home_id = str(home.get("id", ""))
                away_id = str(away.get("id", ""))
                h_ht, a_ht = 0, 0
                for ev in data.get("keyEvents", []):
                    ev_type = str(ev.get("type", {}).get("text", "")).lower()
                    period_num = ev.get("period", {}).get("number", 0)
                    if "goal" in ev_type and "own" not in ev_type and period_num == 1:
                        team_id = str(ev.get("team", {}).get("id", ""))
                        if team_id == home_id:
                            h_ht += 1
                        elif team_id == away_id:
                            a_ht += 1
                    elif "own goal" in ev_type and period_num == 1:
                        team_id = str(ev.get("team", {}).get("id", ""))
                        if team_id == home_id:
                            a_ht += 1
                        elif team_id == away_id:
                            h_ht += 1
                ht_str = f"{h_ht}-{a_ht}"

    return ht_str, corners_str


def _parse_ht_total(ht_score_str: str) -> Optional[int]:
    """Parse '1-0' into total first-half goals (1), or return None if unavailable."""
    if "-" not in ht_score_str:
        return None
    parts = ht_score_str.split("-", 1)
    try:
        return int(parts[0].strip()) + int(parts[1].strip())
    except ValueError:
        return None


def _grade_prediction(
    sport: str,
    pred_row: Dict[str, Any],
    home_score: int,
    away_score: int,
    ht_score_str: str,
    total_corners: str,
) -> str:
    """Evaluate all predicted markets (including HT_Goals_OU, Team_To_Score_1Plus & Corners) against actual results."""
    grades: List[str] = []
    actual_winner = "Home" if home_score > away_score else ("Away" if away_score < home_score else "Draw")
    total_score = home_score + away_score
    is_football = sport.lower() == "football"

    # 1. Grade 1X2 / Moneyline
    pick_1x2 = str(pred_row.get("1X2_Pick", "")).strip()
    if pick_1x2:
        grades.append(f"1X2:{'WON' if pick_1x2 == actual_winner else 'LOST'}")

    # 2. Grade Double Chance (Football)
    dc_pick = str(pred_row.get("Double_Chance", "")).strip()
    if is_football and dc_pick in ("1X", "12", "X2"):
        dc_won = (
            (dc_pick == "1X" and actual_winner in ("Home", "Draw"))
            or (dc_pick == "12" and actual_winner in ("Home", "Away"))
            or (dc_pick == "X2" and actual_winner in ("Draw", "Away"))
        )
        grades.append(f"DC:{'WON' if dc_won else 'LOST'}")

    # 3. Grade Main Full-Time Over/Under Line
    ou_main = str(pred_row.get("Goals_Or_Pts_OU_Main", "")).strip()
    parts = ou_main.split()
    if len(parts) >= 2 and parts[0] in ("Over", "Under"):
        try:
            line = float(parts[1])
            ou_won = (total_score > line) if parts[0] == "Over" else (total_score < line)
            grades.append(f"OU:{'WON' if ou_won else 'LOST'}")
        except ValueError:
            pass

    # 4. Grade First-Half (HT) Over/Under 0.5 Goals (Football)
    ht_pick = str(pred_row.get("HT_Goals_OU", "")).strip()
    ht_total = _parse_ht_total(ht_score_str)
    if is_football and ht_total is not None and ht_pick in ("Over 0.5", "Under 0.5"):
        ht_won = (ht_total > 0.5) if ht_pick == "Over 0.5" else (ht_total < 0.5)
        grades.append(f"HT:{'WON' if ht_won else 'LOST'}({ht_score_str})")

    # 5. Grade BTTS (Football)
    btts_pick = str(pred_row.get("BTTS_Pick", "")).strip()
    if is_football and btts_pick in ("Yes", "No"):
        both_scored = home_score > 0 and away_score > 0
        btts_won = (btts_pick == "Yes" and both_scored) or (btts_pick == "No" and not both_scored)
        grades.append(f"BTTS:{'WON' if btts_won else 'LOST'}")

    # 6. Grade Team Most Likely to Score 1+ Goal (Football)
    t1p_pick = str(pred_row.get("Team_To_Score_1Plus", "")).strip()
    if is_football and (t1p_pick.startswith("Home:") or t1p_pick.startswith("Away:")):
        side = t1p_pick.split(":", 1)[0].strip()
        scored_1plus = (home_score >= 1) if side == "Home" else (away_score >= 1)
        grades.append(f"Score1+:{'WON' if scored_1plus else 'LOST'}")

    # 7. Grade Corners O/U 9.5 (Football)
    c_pick = str(pred_row.get("Corners_OU_9_5", "")).strip()
    if is_football and total_corners.isdigit() and c_pick in ("Over 9.5", "Under 9.5"):
        c_val = int(total_corners)
        c_won = (c_val > 9.5) if c_pick == "Over 9.5" else (c_val < 9.5)
        grades.append(f"Corners:{'WON' if c_won else 'LOST'}({c_val})")

    won_count = sum(1 for g in grades if ":WON" in g)
    summary = " | ".join(grades) if grades else "GRADED"
    return f"[{won_count}/{len(grades)}] {summary}"


def settle_completed_matches(
    sport: Optional[str] = None,
    league_code: Optional[str] = None,
) -> int:
    """Check completed matches, retrieve HT scores & corners, and grade Predictions_Log."""
    db = SheetsDB()
    cfg = db.get_config()
    default_sport = sport or cfg.get("SPORT", "Football")
    default_code = league_code or cfg.get("LEAGUE_CODE", "PL")

    fixtures_df = db.get_table_df("Fixtures_Raw")
    preds_df = db.get_table_df("Predictions_Log")

    if fixtures_df.empty:
        return 0

    unsettled_mask = (
        (fixtures_df["Status"].astype(str).str.strip() == "Completed")
        & (fixtures_df["Settled"].astype(str).str.strip() != "YES")
    )
    to_settle = fixtures_df[unsettled_mask].to_dict(orient="records")

    if not to_settle:
        print("[Step 4A] No newly completed matches awaiting settlement.")
        return 0

    preds_lookup: Dict[str, Dict[str, Any]] = {}
    if not preds_df.empty:
        for row in preds_df.to_dict(orient="records"):
            preds_lookup[str(row.get("Match_ID", "")).strip()] = row

    updated_fixtures: List[Dict[str, Any]] = []
    updated_preds: List[Dict[str, Any]] = []

    for fx in to_settle:
        m_id = str(fx["Match_ID"]).strip()
        id_parts = m_id.split("_")
        fx_code = id_parts[1] if len(id_parts) >= 3 else default_code
        raw_event_id = id_parts[-1]
        fx_sport = str(fx.get("Sport", default_sport)).strip() or default_sport

        try:
            h_score = int(float(fx["Actual_Home_Score"]))
            a_score = int(float(fx["Actual_Away_Score"]))
        except (ValueError, TypeError):
            continue

        ht_str = str(fx.get("Actual_HT_Score", "")).strip()
        corners_str = str(fx.get("Actual_Total_Corners", "")).strip()

        if not ht_str or not corners_str:
            fetched_ht, fetched_corners = _fetch_match_summary_stats(fx_sport, fx_code, raw_event_id)
            if not ht_str:
                ht_str = fetched_ht
            if not corners_str:
                corners_str = fetched_corners

        fx["Actual_HT_Score"] = ht_str
        fx["Actual_Total_Corners"] = corners_str
        fx["Settled"] = "YES"
        updated_fixtures.append(fx)

        if m_id in preds_lookup:
            pred_row = preds_lookup[m_id]
            pred_row["Outcome_Grade"] = _grade_prediction(
                fx_sport, pred_row, h_score, a_score, ht_str, corners_str
            )
            updated_preds.append(pred_row)

    if updated_fixtures:
        db.upsert_rows("Fixtures_Raw", "Match_ID", updated_fixtures)
    if updated_preds:
        db.upsert_rows("Predictions_Log", "Match_ID", updated_preds)

    print(f"[Step 4A] Settled {len(updated_fixtures)} completed matches and graded {len(updated_preds)} predictions.")
    return len(updated_fixtures)


def run_daily_pipeline(
    sport: Optional[str] = None,
    league_code: Optional[str] = None,
    days_ahead: Optional[int] = None,
) -> Dict[str, Any]:
    """Master daily workflow: Sync latest results/stats -> Settle finished matches -> Predict upcoming matches."""
    start_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"=== Starting Daily Sports AI Pipeline ({start_ts}) ===")

    sync_stats = sync_league_data(sport=sport, league_code=league_code, days_ahead=days_ahead)
    settled_count = settle_completed_matches(sport=sport, league_code=league_code)
    predicted_count = generate_predictions_for_scheduled()

    print("=== Daily Pipeline Complete ===")
    return {
        "fixtures_synced": sync_stats["fixtures_synced"],
        "clubs_synced": sync_stats["clubs_synced"],
        "matches_settled": settled_count,
        "predictions_generated": predicted_count,
    }


if __name__ == "__main__":
    run_daily_pipeline()