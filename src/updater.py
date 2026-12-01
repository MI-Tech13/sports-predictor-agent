from datetime import datetime, timezone
from typing import Any, Dict, List
import requests
from src.data_fetcher import LEAGUE_DIRECTORY, _espn_sport_path, sync_league_data
from src.predictor import generate_predictions_for_scheduled
from src.sheets_db import SheetsDB


def _fetch_match_corners(sport: str, league_code: str, raw_event_id: str) -> str:
    """Fetch actual total match corners from ESPN's public match summary endpoint (Football only)."""
    if sport.lower() != "football":
        return "0"

    league_info = LEAGUE_DIRECTORY.get(sport, {}).get(league_code)
    if not league_info:
        return ""

    sport_path = _espn_sport_path(sport)
    slug = league_info["slug"]
    url = f"https://site.api.espn.com/apis/site/v2/sports/{sport_path}/{slug}/summary"

    try:
        resp = requests.get(url, params={"event": raw_event_id}, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        total_corners = 0
        found = False
        for team_box in data.get("boxscore", {}).get("teams", []):
            for stat in team_box.get("statistics", []):
                if stat.get("name") in ("wonCorners", "corners"):
                    total_corners += int(float(stat.get("displayValue", 0)))
                    found = True
        return str(total_corners) if found else ""
    except Exception:
        return ""


def _grade_prediction(
    sport: str,
    pred_row: Dict[str, Any],
    home_score: int,
    away_score: int,
    total_corners: str,
) -> str:
    """Evaluate key predicted markets against actual match results."""
    grades: List[str] = []
    actual_winner = "Home" if home_score > away_score else ("Away" if away_score < home_score else "Draw")
    total_score = home_score + away_score

    # 1. Grade 1X2
    pick_1x2 = str(pred_row.get("1X2_Pick", "")).strip()
    if pick_1x2:
        grades.append(f"1X2:{'WON' if pick_1x2 == actual_winner else 'LOST'}")

    # 2. Grade Double Chance (Football)
    dc_pick = str(pred_row.get("Double_Chance", "")).strip()
    if sport.lower() == "football" and dc_pick in ("1X", "12", "X2"):
        dc_won = (
            (dc_pick == "1X" and actual_winner in ("Home", "Draw"))
            or (dc_pick == "12" and actual_winner in ("Home", "Away"))
            or (dc_pick == "X2" and actual_winner in ("Draw", "Away"))
        )
        grades.append(f"DC:{'WON' if dc_won else 'LOST'}")

    # 3. Grade Main Over/Under Line
    ou_main = str(pred_row.get("Goals_Or_Pts_OU_Main", "")).strip()
    parts = ou_main.split()
    if len(parts) >= 2 and parts[0] in ("Over", "Under"):
        try:
            line = float(parts[1])
            ou_won = (total_score > line) if parts[0] == "Over" else (total_score < line)
            grades.append(f"OU:{'WON' if ou_won else 'LOST'}")
        except ValueError:
            pass

    # 4. Grade BTTS (Football)
    btts_pick = str(pred_row.get("BTTS_Pick", "")).strip()
    if sport.lower() == "football" and btts_pick in ("Yes", "No"):
        both_scored = home_score > 0 and away_score > 0
        btts_won = (btts_pick == "Yes" and both_scored) or (btts_pick == "No" and not both_scored)
        grades.append(f"BTTS:{'WON' if btts_won else 'LOST'}")

    # 5. Grade Corners O/U 9.5 if actual corners are available
    c_pick = str(pred_row.get("Corners_OU_9_5", "")).strip()
    if sport.lower() == "football" and total_corners.isdigit() and c_pick in ("Over 9.5", "Under 9.5"):
        c_val = int(total_corners)
        c_won = (c_val > 9.5) if c_pick == "Over 9.5" else (c_val < 9.5)
        grades.append(f"Corners:{'WON' if c_won else 'LOST'}({c_val})")

    won_count = sum(1 for g in grades if ":WON" in g)
    summary = " | ".join(grades) if grades else "GRADED"
    return f"[{won_count}/{len(grades)}] {summary}"


def settle_completed_matches() -> int:
    """Check completed matches, retrieve actual scores/corners, and grade Predictions_Log."""
    db = SheetsDB()
    cfg = db.get_config()
    sport = cfg.get("SPORT", "Football")
    league_code = cfg.get("LEAGUE_CODE", "PL")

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
        raw_event_id = m_id.split("_")[-1]
        try:
            h_score = int(float(fx["Actual_Home_Score"]))
            a_score = int(float(fx["Actual_Away_Score"]))
        except (ValueError, TypeError):
            continue

        corners_str = str(fx.get("Actual_Total_Corners", "")).strip()
        if not corners_str:
            corners_str = _fetch_match_corners(sport, league_code, raw_event_id)

        fx["Actual_Total_Corners"] = corners_str
        fx["Settled"] = "YES"
        updated_fixtures.append(fx)

        if m_id in preds_lookup:
            pred_row = preds_lookup[m_id]
            pred_row["Outcome_Grade"] = _grade_prediction(sport, pred_row, h_score, a_score, corners_str)
            updated_preds.append(pred_row)

    if updated_fixtures:
        db.upsert_rows("Fixtures_Raw", "Match_ID", updated_fixtures)
    if updated_preds:
        db.upsert_rows("Predictions_Log", "Match_ID", updated_preds)

    print(f"[Step 4A] Settled {len(updated_fixtures)} completed matches and graded {len(updated_preds)} predictions.")
    return len(updated_fixtures)


def run_daily_pipeline() -> Dict[str, Any]:
    """Master daily workflow: Sync latest results/stats -> Settle finished matches -> Predict upcoming matches."""
    start_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"=== Starting Daily Sports AI Pipeline ({start_ts}) ===")

    sync_stats = sync_league_data()
    settled_count = settle_completed_matches()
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