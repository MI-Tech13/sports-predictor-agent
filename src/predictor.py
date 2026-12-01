from typing import Any, Dict, List
import pandas as pd
from pydantic import BaseModel, Field
from google.genai import types
from src.config import generate_with_fallback
from src.sheets_db import SheetsDB


class MatchPredictionOutput(BaseModel):
    match_id: str = Field(description="Exact Match_ID provided in the prompt")
    one_x_two_pick: str = Field(description="Football: 'Home', 'Draw', or 'Away'. Basketball: 'Home' or 'Away'")
    one_x_two_probs: str = Field(description="Probability split e.g. 'H: 55% | D: 24% | A: 21%' or 'H: 62% | A: 38%'")
    double_chance: str = Field(description="Football: '1X', '12', or 'X2'. Basketball: 'N/A (Basketball)'")
    draw_no_bet: str = Field(description="Football: 'Home DNB' or 'Away DNB'. Basketball: Moneyline/Spread pick e.g. 'Home -3.5'")
    goals_or_pts_ou_main: str = Field(description="Primary total line pick e.g. 'Over 2.5 Goals' or 'Over 224.5 Points'")
    goals_ou_1_5: str = Field(description="Football: 'Over 1.5' or 'Under 1.5'. Basketball: 'N/A'")
    goals_ou_2_5: str = Field(description="Football: 'Over 2.5' or 'Under 2.5'. Basketball: 'N/A'")
    goals_ou_3_5: str = Field(description="Football: 'Over 3.5' or 'Under 3.5'. Basketball: 'N/A'")
    btts_pick: str = Field(description="Football: 'Yes' or 'No'. Basketball: 'Both Teams 100+ Pts: Yes/No'")
    corners_ou_8_5: str = Field(description="Football: 'Over 8.5' or 'Under 8.5'. Basketball: 'N/A'")
    corners_ou_9_5: str = Field(description="Football: 'Over 9.5' or 'Under 9.5'. Basketball: 'N/A'")
    corners_ou_10_5: str = Field(description="Football: 'Over 10.5' or 'Under 10.5'. Basketball: 'N/A'")
    most_corners_pick: str = Field(description="Football: 'Home Most Corners', 'Away Most Corners', or 'Tie'. Basketball: 'N/A'")
    confidence_score: int = Field(description="Overall prediction confidence from 1 to 100")
    tactical_reasoning: str = Field(description="2-3 sentence analytical justification citing form, xG/scoring rates, corners, and injuries")


class BatchPredictions(BaseModel):
    predictions: List[MatchPredictionOutput]


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _compute_quantitative_baseline(
    sport: str,
    home_stats: Dict[str, Any],
    away_stats: Dict[str, Any],
) -> Dict[str, float]:
    """Compute pre-LLM mathematical baselines for expected goals/points and corners."""
    h_played = max(int(_safe_float(home_stats.get("Played"), 1)), 1)
    a_played = max(int(_safe_float(away_stats.get("Played"), 1)), 1)

    h_season_for = _safe_float(home_stats.get("Goals_Or_Pts_For")) / h_played
    h_season_ag = _safe_float(home_stats.get("Goals_Or_Pts_Against")) / h_played
    a_season_for = _safe_float(away_stats.get("Goals_Or_Pts_For")) / a_played
    a_season_ag = _safe_float(away_stats.get("Goals_Or_Pts_Against")) / a_played

    h_l5_for = _safe_float(home_stats.get("Avg_For_Last5"), h_season_for)
    h_l5_ag = _safe_float(home_stats.get("Avg_Against_Last5"), h_season_ag)
    a_l5_for = _safe_float(away_stats.get("Avg_For_Last5"), a_season_for)
    a_l5_ag = _safe_float(away_stats.get("Avg_Against_Last5"), a_season_ag)

    # Blend 50% season rate + 50% recent last-5 form
    h_att = 0.5 * h_season_for + 0.5 * h_l5_for
    h_def = 0.5 * h_season_ag + 0.5 * h_l5_ag
    a_att = 0.5 * a_season_for + 0.5 * a_l5_for
    a_def = 0.5 * a_season_ag + 0.5 * a_l5_ag

    if sport.lower() == "football":
        exp_home = round(((h_att + a_def) / 2.0) * 1.12, 2)  # +12% home advantage
        exp_away = round(((a_att + h_def) / 2.0) * 0.94, 2)

        h_c_for = _safe_float(home_stats.get("Avg_Corners_For"), 5.0)
        h_c_ag = _safe_float(home_stats.get("Avg_Corners_Against"), 5.0)
        a_c_for = _safe_float(away_stats.get("Avg_Corners_For"), 5.0)
        a_c_ag = _safe_float(away_stats.get("Avg_Corners_Against"), 5.0)

        exp_home_corners = round((h_c_for + a_c_ag) / 2.0, 2)
        exp_away_corners = round((a_c_for + h_c_ag) / 2.0, 2)
        exp_total_corners = round(exp_home_corners + exp_away_corners, 2)
    else:
        exp_home = round(((h_att + a_def) / 2.0) + 2.5, 1)  # +2.5 pts home court edge
        exp_away = round(((a_att + h_def) / 2.0) - 1.0, 1)
        exp_home_corners = 0.0
        exp_away_corners = 0.0
        exp_total_corners = 0.0

    return {
        "exp_home_score": exp_home,
        "exp_away_score": exp_away,
        "exp_total_score": round(exp_home + exp_away, 2),
        "exp_home_corners": exp_home_corners,
        "exp_away_corners": exp_away_corners,
        "exp_total_corners": exp_total_corners,
    }


def generate_predictions_for_scheduled() -> int:
    """
    Compare Home vs Away club stats for all Scheduled fixtures in the active league
    and write full multi-market predictions into 'Predictions_Log'.
    """
    db = SheetsDB()
    cfg = db.get_config()
    sport = cfg.get("SPORT", "Football")
    league_name = cfg.get("LEAGUE_NAME", "Premier League")

    fixtures_df = db.get_table_df("Fixtures_Raw")
    clubs_df = db.get_table_df("Clubs_DB")

    if fixtures_df.empty:
        print("[Step 3] No fixtures found in 'Fixtures_Raw'. Run data_fetcher first.")
        return 0

    # Filter to Scheduled matches for the active Sport & League
    mask = (
        (fixtures_df["Status"].astype(str).str.strip() == "Scheduled")
        & (fixtures_df["Sport"].astype(str).str.strip() == sport)
        & (fixtures_df["League"].astype(str).str.strip() == league_name)
    )
    target_fixtures = fixtures_df[mask].to_dict(orient="records")

    if not target_fixtures:
        print(f"[Step 3] No 'Scheduled' fixtures currently queued for {sport} — {league_name}.")
        return 0

    # Index clubs by Club_Name
    club_lookup: Dict[str, Dict[str, Any]] = {}
    if not clubs_df.empty:
        for row in clubs_df.to_dict(orient="records"):
            if str(row.get("Sport", "")).strip() == sport:
                club_lookup[str(row.get("Club_Name", "")).strip()] = row

    print(f"[Step 3] Generating multi-market predictions for {len(target_fixtures)} {league_name} matches...")

    # Process in batches of up to 8 matches per Gemini call to stay fast and well within output token limits
    batch_size = 8
    all_prediction_rows: List[Dict[str, Any]] = []

    for i in range(0, len(target_fixtures), batch_size):
        batch = target_fixtures[i : i + batch_size]
        match_dossiers = []
        fixture_meta: Dict[str, Dict[str, Any]] = {}

        for fx in batch:
            m_id = str(fx["Match_ID"]).strip()
            h_name = str(fx["Home_Team"]).strip()
            a_name = str(fx["Away_Team"]).strip()
            h_stats = club_lookup.get(h_name, {})
            a_stats = club_lookup.get(a_name, {})
            quant = _compute_quantitative_baseline(sport, h_stats, a_stats)

            fixture_meta[m_id] = {
                "Match_Date": fx["Match_Date"],
                "League": fx["League"],
                "Fixture": f"{h_name} vs {a_name}",
            }

            dossier = (
                f"Match_ID: {m_id} | Date: {fx['Match_Date']} | Fixture: {h_name} (Home) vs {a_name} (Away)\n"
                f"  - Quant Baseline -> Exp Home: {quant['exp_home_score']}, Exp Away: {quant['exp_away_score']}, "
                f"Exp Total: {quant['exp_total_score']}, Exp Corners: {quant['exp_total_corners']} "
                f"(H: {quant['exp_home_corners']} vs A: {quant['exp_away_corners']})\n"
                f"  - {h_name} Stats: Played={h_stats.get('Played', '?')}, W-D-L={h_stats.get('Wins', '?')}-{h_stats.get('Draws', '?')}-{h_stats.get('Losses', '?')}, "
                f"For/Ag={h_stats.get('Goals_Or_Pts_For', '?')}/{h_stats.get('Goals_Or_Pts_Against', '?')}, "
                f"Last5 Avg={h_stats.get('Avg_For_Last5', '?')}/{h_stats.get('Avg_Against_Last5', '?')}, "
                f"Form={h_stats.get('Form_Last5', '?')}, Corners(F/A)={h_stats.get('Avg_Corners_For', '?')}/{h_stats.get('Avg_Corners_Against', '?')}, "
                f"News={h_stats.get('Injury_News_Summary', 'None')}\n"
                f"  - {a_name} Stats: Played={a_stats.get('Played', '?')}, W-D-L={a_stats.get('Wins', '?')}-{a_stats.get('Draws', '?')}-{a_stats.get('Losses', '?')}, "
                f"For/Ag={a_stats.get('Goals_Or_Pts_For', '?')}/{a_stats.get('Goals_Or_Pts_Against', '?')}, "
                f"Last5 Avg={a_stats.get('Avg_For_Last5', '?')}/{a_stats.get('Avg_Against_Last5', '?')}, "
                f"Form={a_stats.get('Form_Last5', '?')}, Corners(F/A)={a_stats.get('Avg_Corners_For', '?')}/{a_stats.get('Avg_Corners_Against', '?')}, "
                f"News={a_stats.get('Injury_News_Summary', 'None')}"
            )
            match_dossiers.append(dossier)

        prompt = f"""
        You are an elite quantitative {sport} analyst. Analyze each matchup below using both the
        mathematical baseline projections and the clubs' recent form, corner tendencies, and injury news.

        Generate calibrated predictions covering ALL Win options, ALL Goal/Points options, and ALL Corner options
        for every match listed:

        {chr(10).join(match_dossiers)}

        Rules:
        - Preserve exact Match_ID strings.
        - Ensure internal consistency across markets (e.g., if 1X2_Pick is 'Home', Double_Chance should be '1X' or '12' and Draw_No_Bet should be 'Home DNB'; if Over 2.5 is picked, Over 1.5 must also be 'Over 1.5').
        - For Basketball, set Double_Chance, Goals_OU_1_5/2_5/3_5, and all Corner fields to 'N/A'.
        """

        response = generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=BatchPredictions,
                temperature=0.2,
            ),
        )

        parsed: BatchPredictions = response.parsed
        for pred in parsed.predictions:
            meta = fixture_meta.get(pred.match_id)
            if not meta:
                continue

            all_prediction_rows.append({
                "Match_ID": pred.match_id,
                "Match_Date": meta["Match_Date"],
                "League": meta["League"],
                "Fixture": meta["Fixture"],
                "1X2_Pick": pred.one_x_two_pick,
                "1X2_Probs": pred.one_x_two_probs,
                "Double_Chance": pred.double_chance,
                "Draw_No_Bet": pred.draw_no_bet,
                "Goals_Or_Pts_OU_Main": pred.goals_or_pts_ou_main,
                "Goals_OU_1_5": pred.goals_ou_1_5,
                "Goals_OU_2_5": pred.goals_ou_2_5,
                "Goals_OU_3_5": pred.goals_ou_3_5,
                "BTTS_Pick": pred.btts_pick,
                "Corners_OU_8_5": pred.corners_ou_8_5,
                "Corners_OU_9_5": pred.corners_ou_9_5,
                "Corners_OU_10_5": pred.corners_ou_10_5,
                "Most_Corners_Pick": pred.most_corners_pick,
                "Confidence_Score": pred.confidence_score,
                "Tactical_Reasoning": pred.tactical_reasoning,
                "Outcome_Grade": "PENDING",
            })

    saved_count = db.upsert_rows("Predictions_Log", "Match_ID", all_prediction_rows)
    db.stamp_last_updated()
    print(f" -> Upserted {saved_count} multi-market match predictions into 'Predictions_Log'.")
    return saved_count


if __name__ == "__main__":
    generate_predictions_for_scheduled()