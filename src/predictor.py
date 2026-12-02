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
    double_chance: str = Field(description="Football: '1X', '12', or 'X2'. Basketball: 'N/A'")
    draw_no_bet: str = Field(description="Football: 'Home DNB' or 'Away DNB'. Basketball: Moneyline/Spread pick e.g. 'Home -3.5'")
    goals_or_pts_ou_main: str = Field(description="Primary total line pick e.g. 'Over 2.5 Goals' or 'Over 224.5 Points'")
    goals_ou_1_5: str = Field(description="Football: 'Over 1.5' or 'Under 1.5'. Basketball: 'N/A'")
    goals_ou_2_5: str = Field(description="Football: 'Over 2.5' or 'Under 2.5'. Basketball: 'N/A'")
    goals_ou_3_5: str = Field(description="Football: 'Over 3.5' or 'Under 3.5'. Basketball: 'N/A'")
    btts_pick: str = Field(description="Football: 'Yes' or 'No'. Basketball: 'Both Teams 100+ Pts: Yes' or 'Both Teams 100+ Pts: No'")
    corners_ou_8_5: str = Field(description="Football: 'Over 8.5' or 'Under 8.5'. Basketball: 'N/A'")
    corners_ou_9_5: str = Field(description="Football: 'Over 9.5' or 'Under 9.5'. Basketball: 'N/A'")
    corners_ou_10_5: str = Field(description="Football: 'Over 10.5' or 'Under 10.5'. Basketball: 'N/A'")
    most_corners_pick: str = Field(description="Football: 'Home Most Corners', 'Away Most Corners', or 'Tie'. Basketball: 'N/A'")
    confidence_score: int = Field(description="Overall prediction confidence from 1 to 100")
    tactical_reasoning: str = Field(description="2-3 sentence analytical justification citing sport-specific metrics, form, and injuries")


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
        exp_home = round(((h_att + a_def) / 2.0) * 1.12, 2)  # +12% home pitch advantage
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


def _build_football_prediction_prompt(match_dossiers: List[str]) -> str:
    """Dedicated quantitative Football (Soccer) prediction prompt."""
    return f"""
    You are an elite quantitative {sport} analyst focused on high-probability value picks across all global leagues.
    Analyze each matchup below using the provided mathematical baseline projections, venue-specific splits, recent form, league standings, and head-to-head history.

    {chr(10).join(match_dossiers)}

    Analytical Hierarchy & Weighting (Strict Priority Order):
    1. **Primary Decision Driver — Venue-Specific Splits (Weight: 45%)**: Base your core projection on the Home team's home-only statistics and the Away team's away-only statistics. Evaluate matches played, win percentage, total goals scored, average goals scored/conceded, Full-Time Over/Under (0.5, 1.5), and Half-Time (HT) Over/Under (0.5, 1.5).
    2. **Secondary Support — Combined Home & Away Baseline (Weight: 25%)**: Cross-reference the venue splits against both teams' combined overall home/away season metrics to confirm statistical sustainability and spot venue-driven outliers.
    3. **Tertiary Support — Recent Multi-Competition Form (Weight: 15%)**: Evaluate the last 5 to 10 matches played across both domestic league and cup/continental competitions to detect current momentum, scoring streaks, or defensive fatigue.
    4. **Contextual Weight — League Table Standings (Weight: 10%)**: Factor in current league positions, points gaps, and situational motivation (title race, European qualification, or relegation battle).
    5. **Tie-Breaker — Head-to-Head History (Weight: 5%)**: Use the last 5 direct meetings and goal trends between the two sides strictly to break ties or confirm tactical matchups.

    Rules:
    - Preserve exact Match_ID strings.
    - Prioritize capital preservation: if venue splits (Priority 1) and combined stats (Priority 2) conflict, or if exp_total_score is between 2.2 and 2.6 in Football, lean toward safer 'Double_Chance' ('1X' or 'X2') and conservative goal lines ('Under 3.5' or 'Over 1.5' when HT/FT 0.5–1.5 rates exceed 75%) rather than risky straight 'Draw' picks.
    - Half-Time & Low-Line Goal Logic: Only recommend 'Over 1.5' or 'HT Over 0.5' when the Home team's home scoring/conceding rates and Away team's away scoring/conceding rates align strongly with historical Over 0.5/1.5 frequencies.
    - Only assign Confidence_Score above 80 when Primary Venue Splits (4a), Combined Stats (4b), and Last 5–10 Form (2) align strongly with the quantitative baseline.
    - Ensure strict internal consistency across all markets (e.g., if 'Over 2.5' is selected, 'Over 1.5' must also be 'Over 1.5'; if '1' is selected, Double_Chance must align with '1X' or '12').
    - For non-Football sports (e.g., Basketball), set Double_Chance, Goals_OU_1_5/2_5/3_5, HT_Goals_OU, and all Corner fields to 'N/A'.
    """


def _build_basketball_prediction_prompt(match_dossiers: List[str]) -> str:
    """Dedicated quantitative Basketball prediction prompt."""
    return f"""
    You are an elite quantitative Basketball analyst. Evaluate each matchup below using offensive and
    defensive points-per-game efficiency, last-5 scoring momentum, home-court advantage, pace, and
    star player injury availability.

    {chr(10).join(match_dossiers)}

    Basketball Prediction Rules:
    - Preserve exact Match_ID strings.
    - 1X2_Pick represents the Moneyline Winner and MUST be either 'Home' or 'Away' (no Draws in Basketball).
    - 1X2_Probs must show a 2-way win probability split summing to 100% (e.g., 'H: 64% | A: 36%').
    - Draw_No_Bet should express your recommended Point Spread / Handicap lean (e.g., 'Home -4.5' or 'Away +3.5').
    - Goals_Or_Pts_OU_Main must specify the projected Game Total Points line and direction (e.g., 'Over 226.5 Points' or 'Under 214.5 Points').
    - BTTS_Pick must evaluate team scoring depth as 'Both Teams 100+ Pts: Yes' or 'Both Teams 100+ Pts: No'.
    - Set all soccer-only fields (Double_Chance, Goals_OU_1_5, Goals_OU_2_5, Goals_OU_3_5, Corners_OU_8_5, Corners_OU_9_5, Corners_OU_10_5, Most_Corners_Pick) strictly to 'N/A'.
    """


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

    mask = (
        (fixtures_df["Status"].astype(str).str.strip() == "Scheduled")
        & (fixtures_df["Sport"].astype(str).str.strip() == sport)
        & (fixtures_df["League"].astype(str).str.strip() == league_name)
    )
    target_fixtures = fixtures_df[mask].to_dict(orient="records")

    if not target_fixtures:
        print(f"[Step 3] No 'Scheduled' fixtures currently queued for {sport} — {league_name}.")
        return 0

    club_lookup: Dict[str, Dict[str, Any]] = {}
    if not clubs_df.empty:
        for row in clubs_df.to_dict(orient="records"):
            if str(row.get("Sport", "")).strip() == sport:
                club_lookup[str(row.get("Club_Name", "")).strip()] = row

    print(f"[Step 3] Generating {sport} predictions for {len(target_fixtures)} {league_name} matches...")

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

            if sport.lower() == "football":
                dossier = (
                    f"Match_ID: {m_id} | Date: {fx['Match_Date']} | Fixture: {h_name} (Home) vs {a_name} (Away)\n"
                    f"  - Football Quant Baseline -> Exp Home Goals: {quant['exp_home_score']}, Exp Away Goals: {quant['exp_away_score']}, "
                    f"Exp Total Goals: {quant['exp_total_score']}, Exp Total Corners: {quant['exp_total_corners']} "
                    f"(H: {quant['exp_home_corners']} vs A: {quant['exp_away_corners']})\n"
                    f"  - {h_name}: Played={h_stats.get('Played', '?')}, W-D-L={h_stats.get('Wins', '?')}-{h_stats.get('Draws', '?')}-{h_stats.get('Losses', '?')}, "
                    f"Goals(F/A)={h_stats.get('Goals_Or_Pts_For', '?')}/{h_stats.get('Goals_Or_Pts_Against', '?')}, "
                    f"Last5 Avg={h_stats.get('Avg_For_Last5', '?')}/{h_stats.get('Avg_Against_Last5', '?')}, "
                    f"Form={h_stats.get('Form_Last5', '?')}, Corners(F/A)={h_stats.get('Avg_Corners_For', '?')}/{h_stats.get('Avg_Corners_Against', '?')}, "
                    f"Squad News={h_stats.get('Injury_News_Summary', 'None')}\n"
                    f"  - {a_name}: Played={a_stats.get('Played', '?')}, W-D-L={a_stats.get('Wins', '?')}-{a_stats.get('Draws', '?')}-{a_stats.get('Losses', '?')}, "
                    f"Goals(F/A)={a_stats.get('Goals_Or_Pts_For', '?')}/{a_stats.get('Goals_Or_Pts_Against', '?')}, "
                    f"Last5 Avg={a_stats.get('Avg_For_Last5', '?')}/{a_stats.get('Avg_Against_Last5', '?')}, "
                    f"Form={a_stats.get('Form_Last5', '?')}, Corners(F/A)={a_stats.get('Avg_Corners_For', '?')}/{a_stats.get('Avg_Corners_Against', '?')}, "
                    f"Squad News={a_stats.get('Injury_News_Summary', 'None')}"
                )
            else:
                dossier = (
                    f"Match_ID: {m_id} | Date: {fx['Match_Date']} | Matchup: {h_name} (Home) vs {a_name} (Away)\n"
                    f"  - Basketball Quant Baseline -> Exp Home Pts: {quant['exp_home_score']}, Exp Away Pts: {quant['exp_away_score']}, "
                    f"Exp Game Total: {quant['exp_total_score']}\n"
                    f"  - {h_name}: Played={h_stats.get('Played', '?')}, W-L={h_stats.get('Wins', '?')}-{h_stats.get('Losses', '?')}, "
                    f"Season Pts(F/A)={h_stats.get('Goals_Or_Pts_For', '?')}/{h_stats.get('Goals_Or_Pts_Against', '?')}, "
                    f"Last5 Avg Pts={h_stats.get('Avg_For_Last5', '?')}/{h_stats.get('Avg_Against_Last5', '?')}, "
                    f"Form={h_stats.get('Form_Last5', '?')}, Roster/Injury Report={h_stats.get('Injury_News_Summary', 'None')}\n"
                    f"  - {a_name}: Played={a_stats.get('Played', '?')}, W-L={a_stats.get('Wins', '?')}-{a_stats.get('Losses', '?')}, "
                    f"Season Pts(F/A)={a_stats.get('Goals_Or_Pts_For', '?')}/{a_stats.get('Goals_Or_Pts_Against', '?')}, "
                    f"Last5 Avg Pts={a_stats.get('Avg_For_Last5', '?')}/{a_stats.get('Avg_Against_Last5', '?')}, "
                    f"Form={a_stats.get('Form_Last5', '?')}, Roster/Injury Report={a_stats.get('Injury_News_Summary', 'None')}"
                )

            match_dossiers.append(dossier)

        # Route to the dedicated sport-specific prompt
        if sport.lower() == "football":
            prompt = _build_football_prediction_prompt(match_dossiers)
        else:
            prompt = _build_basketball_prediction_prompt(match_dossiers)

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