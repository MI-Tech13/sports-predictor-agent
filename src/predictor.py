import math
import re
from typing import Any, Dict, List, Literal
from pydantic import BaseModel, Field
from google.genai import types
from src.config import generate_with_fallback
from src.sheets_db import SheetsDB


# =========================================================
# 1. DEDICATED FOOTBALL PYDANTIC OUTPUT SCHEMA
# =========================================================
class FootballMatchPrediction(BaseModel):
    match_id: str = Field(description="Exact Match_ID provided in the prompt")
    one_x_two_pick: Literal["Home", "Draw", "Away"] = Field(description="3-way match result pick")
    one_x_two_probs: str = Field(description="3-way probability split e.g. 'H: 54% | D: 25% | A: 21%'")
    double_chance: Literal["1X", "12", "X2"] = Field(description="Double chance selection")
    draw_no_bet: Literal["Home DNB", "Away DNB"] = Field(description="Draw No Bet selection")
    goals_ou_main: str = Field(description="Primary total goals line e.g. 'Over 2.5 Goals' or 'Under 2.5 Goals'")
    ht_goals_ou: Literal["Over 0.5", "Under 0.5"] = Field(description="First Half (HT) Over/Under 0.5 goals")
    goals_ou_1_5: Literal["Over 1.5", "Under 1.5"] = Field(description="Full-Time Over/Under 1.5 match goals")
    goals_ou_2_5: Literal["Over 2.5", "Under 2.5"] = Field(description="Full-Time Over/Under 2.5 match goals")
    goals_ou_3_5: Literal["Over 3.5", "Under 3.5"] = Field(description="Full-Time Over/Under 3.5 match goals")
    btts_pick: Literal["Yes", "No"] = Field(description="Both Teams To Score pick")
    team_to_score_1plus: Literal["Home", "Away"] = Field(
        description="Which team is more likely to score at least 1 goal ('Home' or 'Away')"
    )
    team_to_score_1plus_prob: int = Field(
        description="Estimated percentage probability (1 to 100) that the selected team scores at least 1 goal"
    )
    corners_ou_8_5: Literal["Over 8.5", "Under 8.5"] = Field(description="Over/Under 8.5 total match corners")
    corners_ou_9_5: Literal["Over 9.5", "Under 9.5"] = Field(description="Over/Under 9.5 total match corners")
    corners_ou_10_5: Literal["Over 10.5", "Under 10.5"] = Field(description="Over/Under 10.5 total match corners")
    most_corners_pick: Literal["Home Most Corners", "Away Most Corners", "Tie"] = Field(
        description="Team expected to win more corners"
    )
    confidence_score: int = Field(description="Overall prediction confidence from 1 to 100")
    tactical_reasoning: str = Field(
        description="2-3 sentence Football tactical justification citing venue splits, combined stats, multi-comp form, standings, and H2H"
    )


class FootballBatchPredictions(BaseModel):
    predictions: List[FootballMatchPrediction]


# =========================================================
# 2. DEDICATED BASKETBALL PYDANTIC OUTPUT SCHEMA (NO SOCCER FIELDS)
# =========================================================
class BasketballMatchPrediction(BaseModel):
    match_id: str = Field(description="Exact Match_ID provided in the prompt")
    moneyline_pick: Literal["Home", "Away"] = Field(description="2-way Moneyline winner pick")
    win_probs: str = Field(description="2-way win probability split summing to 100% e.g. 'H: 63% | A: 37%'")
    spread_pick: str = Field(description="Point spread / handicap lean e.g. 'Home -4.5' or 'Away +3.5'")
    total_points_ou: str = Field(description="Projected Game Total Points line e.g. 'Over 226.5 Points' or 'Under 215.5 Points'")
    both_teams_100_plus: Literal["Yes", "No"] = Field(description="Whether both teams will score 100 or more points")
    confidence_score: int = Field(description="Overall prediction confidence from 1 to 100")
    tactical_reasoning: str = Field(
        description="2-3 sentence Basketball analytical justification citing home/away splits, efficiency, pace, form, and roster injuries"
    )


class BasketballBatchPredictions(BaseModel):
    predictions: List[BasketballMatchPrediction]


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _parse_venue_avg(split_str: str, default_for: float, default_ag: float) -> tuple[float, float]:
    """Extract venue average scored/conceded from strings like 'Avg:2.25/0.75' or 'Avg GF:2.25 GA:0.75'."""
    m_pair = re.search(r"Avg[:\s]+(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", split_str, re.I)
    if m_pair:
        return float(m_pair.group(1)), float(m_pair.group(2))
    m_gf = re.search(r"GF[:\s]+(\d+(?:\.\d+)?)", split_str, re.I)
    m_ga = re.search(r"GA[:\s]+(\d+(?:\.\d+)?)", split_str, re.I)
    if m_gf and m_ga:
        return float(m_gf.group(1)), float(m_ga.group(1))
    return default_for, default_ag


def _compute_quantitative_baseline(
    sport: str,
    home_stats: Dict[str, Any],
    away_stats: Dict[str, Any],
) -> Dict[str, float]:
    """
    Compute pre-LLM mathematical baselines weighting:
    - 45% Venue-Specific Splits (Home-only for Home team, Away-only for Away team)
    - 35% Combined Season Baseline
    - 20% Recent Multi-Competition Form
    Plus Poisson 1+ goal probabilities (P(X >= 1) = 1 - e^-lambda) for Football.
    """
    h_played = max(int(_safe_float(home_stats.get("Played"), 1)), 1)
    a_played = max(int(_safe_float(away_stats.get("Played"), 1)), 1)

    h_season_for = _safe_float(home_stats.get("Goals_Or_Pts_For")) / h_played
    h_season_ag = _safe_float(home_stats.get("Goals_Or_Pts_Against")) / h_played
    a_season_for = _safe_float(away_stats.get("Goals_Or_Pts_For")) / a_played
    a_season_ag = _safe_float(away_stats.get("Goals_Or_Pts_Against")) / a_played

    h_venue_for, h_venue_ag = _parse_venue_avg(
        str(home_stats.get("Home_Split_Stats", "")), h_season_for, h_season_ag
    )
    a_venue_for, a_venue_ag = _parse_venue_avg(
        str(away_stats.get("Away_Split_Stats", "")), a_season_for, a_season_ag
    )

    h_l5_for = _safe_float(home_stats.get("Avg_For_Last5"), h_season_for)
    h_l5_ag = _safe_float(home_stats.get("Avg_Against_Last5"), h_season_ag)
    a_l5_for = _safe_float(away_stats.get("Avg_For_Last5"), a_season_for)
    a_l5_ag = _safe_float(away_stats.get("Avg_Against_Last5"), a_season_ag)

    h_att = 0.45 * h_venue_for + 0.35 * h_season_for + 0.20 * h_l5_for
    h_def = 0.45 * h_venue_ag + 0.35 * h_season_ag + 0.20 * h_l5_ag
    a_att = 0.45 * a_venue_for + 0.35 * a_season_for + 0.20 * a_l5_for
    a_def = 0.45 * a_venue_ag + 0.35 * a_season_ag + 0.20 * a_l5_ag

    if sport.lower() == "football":
        exp_home = round((h_att + a_def) / 2.0, 2)
        exp_away = round((a_att + h_def) / 2.0, 2)

        home_1plus_pct = round((1.0 - math.exp(-max(exp_home, 0.05))) * 100, 1)
        away_1plus_pct = round((1.0 - math.exp(-max(exp_away, 0.05))) * 100, 1)

        h_c_for = _safe_float(home_stats.get("Avg_Corners_For"), 5.0)
        h_c_ag = _safe_float(home_stats.get("Avg_Corners_Against"), 5.0)
        a_c_for = _safe_float(away_stats.get("Avg_Corners_For"), 5.0)
        a_c_ag = _safe_float(away_stats.get("Avg_Corners_Against"), 5.0)

        exp_home_corners = round((h_c_for + a_c_ag) / 2.0, 2)
        exp_away_corners = round((a_c_for + h_c_ag) / 2.0, 2)
        exp_total_corners = round(exp_home_corners + exp_away_corners, 2)
    else:
        exp_home = round(((h_att + a_def) / 2.0) + 1.5, 1)
        exp_away = round(((a_att + h_def) / 2.0) - 0.5, 1)
        home_1plus_pct = 0.0
        away_1plus_pct = 0.0
        exp_home_corners = 0.0
        exp_away_corners = 0.0
        exp_total_corners = 0.0

    return {
        "exp_home_score": exp_home,
        "exp_away_score": exp_away,
        "exp_total_score": round(exp_home + exp_away, 2),
        "home_1plus_pct": home_1plus_pct,
        "away_1plus_pct": away_1plus_pct,
        "exp_home_corners": exp_home_corners,
        "exp_away_corners": exp_away_corners,
        "exp_total_corners": exp_total_corners,
    }


def _build_football_prediction_prompt(match_dossiers: List[str]) -> str:
    """Dedicated quantitative Football prediction prompt with 5-tier analytical hierarchy."""
    return f"""
    You are an elite quantitative Football analyst focused on high-probability value picks across all global leagues.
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
    - Team To Score 1+ Goal Market: Compare the Home team's home scoring efficiency vs. Away team's away clean-sheet/conceding rate against the Away team's away scoring efficiency vs. Home team's home conceding rate (calibrated with the Poisson 1+ goal baseline). Output 'Home' or 'Away' in team_to_score_1plus and its realistic scoring probability percentage (1–100) in team_to_score_1plus_prob.
    - Half-Time & Low-Line Goal Logic: Only recommend 'Over 1.5' or 'ht_goals_ou' = 'Over 0.5' when the Home team's home scoring/conceding rates and Away team's away scoring/conceding rates align strongly with historical Over 0.5/1.5 frequencies.
    - Only assign confidence_score above 80 when Primary Venue Splits (Priority 1), Combined Stats (Priority 2), and Last 5–10 Form (Priority 3) align strongly with the quantitative baseline.
    - Ensure strict internal consistency across all markets:
      * If goals_ou_3_5 is 'Over 3.5', both goals_ou_2_5 and goals_ou_1_5 must be 'Over'; if goals_ou_1_5 is 'Under 1.5', both goals_ou_2_5 and goals_ou_3_5 must be 'Under'.
      * If one_x_two_pick is 'Home', double_chance must be '1X' or '12' and draw_no_bet must be 'Home DNB'.
      * If one_x_two_pick is 'Away', double_chance must be 'X2' or '12' and draw_no_bet must be 'Away DNB'.
      * If corners_ou_10_5 is 'Over 10.5', both 9.5 and 8.5 must be 'Over'; if corners_ou_8_5 is 'Under 8.5', both 9.5 and 10.5 must be 'Under'.
    """


def _build_basketball_prediction_prompt(match_dossiers: List[str]) -> str:
    """Dedicated quantitative Basketball prediction prompt."""
    return f"""
    You are an elite quantitative Basketball analyst. Evaluate each matchup below using home/away scoring
    splits, offensive and defensive points-per-game efficiency, last-5 scoring momentum, pace, and
    star player injury availability.

    {chr(10).join(match_dossiers)}

    Basketball Prediction Rules:
    - Preserve exact Match_ID strings.
    - moneyline_pick must be 'Home' or 'Away', with win_probs summing to 100% (e.g. 'H: 64% | A: 36%').
    - spread_pick must align with your projected scoring margin (e.g. 'Home -4.5' or 'Away +3.5').
    - total_points_ou must specify the projected Game Total Points line and direction (e.g. 'Over 226.5 Points' or 'Under 214.5 Points').
    - both_teams_100_plus must reflect whether both teams project above 100 points ('Yes' or 'No').
    """


def generate_predictions_for_scheduled() -> int:
    """
    Compare Home vs Away club stats for all Scheduled fixtures in the active league
    using sport-isolated prompts and Pydantic schemas, then write to 'Predictions_Log'.
    """
    db = SheetsDB()
    cfg = db.get_config()
    sport = cfg.get("SPORT", "Football")
    league_name = cfg.get("LEAGUE_NAME", "Premier League (England)")
    is_football = sport.lower() == "football"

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
                "Home_Team": h_name,
                "Away_Team": a_name,
            }

            if is_football:
                dossier = (
                    f"Match_ID: {m_id} | Date: {fx['Match_Date']} | Fixture: {h_name} (Home) vs {a_name} (Away)\n"
                    f"  - Quant Baseline -> Exp Home Goals: {quant['exp_home_score']} (Poisson 1+ Goal: {quant['home_1plus_pct']}%), "
                    f"Exp Away Goals: {quant['exp_away_score']} (Poisson 1+ Goal: {quant['away_1plus_pct']}%), "
                    f"Exp Total Goals: {quant['exp_total_score']}, Exp Total Corners: {quant['exp_total_corners']} "
                    f"(H: {quant['exp_home_corners']} vs A: {quant['exp_away_corners']})\n"
                    f"  - [Priority 1 Venue Splits] {h_name} (Home-only): {h_stats.get('Home_Split_Stats', 'N/A')} | HT Rates: {h_stats.get('HT_Goal_Rates', 'N/A')}\n"
                    f"  - [Priority 1 Venue Splits] {a_name} (Away-only): {a_stats.get('Away_Split_Stats', 'N/A')} | HT Rates: {a_stats.get('HT_Goal_Rates', 'N/A')}\n"
                    f"  - [Priority 2 Combined Season] {h_name}: Played={h_stats.get('Played', '?')}, W-D-L={h_stats.get('Wins', '?')}-{h_stats.get('Draws', '?')}-{h_stats.get('Losses', '?')}, Goals={h_stats.get('Goals_Or_Pts_For', '?')}/{h_stats.get('Goals_Or_Pts_Against', '?')}, Corners={h_stats.get('Avg_Corners_For', '?')}/{h_stats.get('Avg_Corners_Against', '?')}\n"
                    f"  - [Priority 2 Combined Season] {a_name}: Played={a_stats.get('Played', '?')}, W-D-L={a_stats.get('Wins', '?')}-{a_stats.get('Draws', '?')}-{a_stats.get('Losses', '?')}, Goals={a_stats.get('Goals_Or_Pts_For', '?')}/{a_stats.get('Goals_Or_Pts_Against', '?')}, Corners={a_stats.get('Avg_Corners_For', '?')}/{a_stats.get('Avg_Corners_Against', '?')}\n"
                    f"  - [Priority 3 Multi-Comp Form] {h_name}: Form={h_stats.get('Form_Last5', '?')} (Avg {h_stats.get('Avg_For_Last5', '?')}/{h_stats.get('Avg_Against_Last5', '?')}) | {a_name}: Form={a_stats.get('Form_Last5', '?')} (Avg {a_stats.get('Avg_For_Last5', '?')}/{a_stats.get('Avg_Against_Last5', '?')})\n"
                    f"  - [Priority 4 Standings & News] {h_name} (Rank #{h_stats.get('League_Rank', '?')}): {h_stats.get('Injury_News_Summary', 'None')} | {a_name} (Rank #{a_stats.get('League_Rank', '?')}): {a_stats.get('Injury_News_Summary', 'None')}\n"
                    f"  - [Priority 5 H2H History] {fx.get('H2H_Summary', 'No H2H data')}"
                )
            else:
                dossier = (
                    f"Match_ID: {m_id} | Date: {fx['Match_Date']} | Matchup: {h_name} (Home) vs {a_name} (Away)\n"
                    f"  - Basketball Quant Baseline -> Exp Home Pts: {quant['exp_home_score']}, Exp Away Pts: {quant['exp_away_score']}, "
                    f"Exp Game Total: {quant['exp_total_score']}\n"
                    f"  - {h_name} (Rank #{h_stats.get('League_Rank', '?')}): {h_stats.get('Home_Split_Stats', '')} | Overall W-L={h_stats.get('Wins', '?')}-{h_stats.get('Losses', '?')}, "
                    f"Last5 Avg={h_stats.get('Avg_For_Last5', '?')}/{h_stats.get('Avg_Against_Last5', '?')}, "
                    f"Form={h_stats.get('Form_Last5', '?')}, Roster News={h_stats.get('Injury_News_Summary', 'None')}\n"
                    f"  - {a_name} (Rank #{a_stats.get('League_Rank', '?')}): {a_stats.get('Away_Split_Stats', '')} | Overall W-L={a_stats.get('Wins', '?')}-{a_stats.get('Losses', '?')}, "
                    f"Last5 Avg={a_stats.get('Avg_For_Last5', '?')}/{a_stats.get('Avg_Against_Last5', '?')}, "
                    f"Form={a_stats.get('Form_Last5', '?')}, Roster News={a_stats.get('Injury_News_Summary', 'None')}\n"
                    f"  - H2H History: {fx.get('H2H_Summary', 'No H2H data')}"
                )

            match_dossiers.append(dossier)

        if is_football:
            prompt = _build_football_prediction_prompt(match_dossiers)
            schema_cls = FootballBatchPredictions
        else:
            prompt = _build_basketball_prediction_prompt(match_dossiers)
            schema_cls = BasketballBatchPredictions

        response = generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema_cls,
                temperature=0.2,
            ),
        )

        if is_football:
            parsed_fb: FootballBatchPredictions = response.parsed
            for pred in parsed_fb.predictions:
                meta = fixture_meta.get(pred.match_id)
                if not meta:
                    continue
                team_label = meta["Home_Team"] if pred.team_to_score_1plus == "Home" else meta["Away_Team"]
                prob_clamped = max(1, min(100, int(pred.team_to_score_1plus_prob)))
                all_prediction_rows.append({
                    "Match_ID": pred.match_id,
                    "Match_Date": meta["Match_Date"],
                    "League": meta["League"],
                    "Fixture": meta["Fixture"],
                    "1X2_Pick": pred.one_x_two_pick,
                    "1X2_Probs": pred.one_x_two_probs,
                    "Double_Chance": pred.double_chance,
                    "Draw_No_Bet": pred.draw_no_bet,
                    "Goals_Or_Pts_OU_Main": pred.goals_ou_main,
                    "HT_Goals_OU": pred.ht_goals_ou,
                    "Goals_OU_1_5": pred.goals_ou_1_5,
                    "Goals_OU_2_5": pred.goals_ou_2_5,
                    "Goals_OU_3_5": pred.goals_ou_3_5,
                    "BTTS_Pick": pred.btts_pick,
                    "Team_To_Score_1Plus": f"{pred.team_to_score_1plus}: {team_label} ({prob_clamped}%)",
                    "Corners_OU_8_5": pred.corners_ou_8_5,
                    "Corners_OU_9_5": pred.corners_ou_9_5,
                    "Corners_OU_10_5": pred.corners_ou_10_5,
                    "Most_Corners_Pick": pred.most_corners_pick,
                    "Confidence_Score": pred.confidence_score,
                    "Tactical_Reasoning": pred.tactical_reasoning,
                    "Outcome_Grade": "PENDING",
                })
        else:
            parsed_bb: BasketballBatchPredictions = response.parsed
            for pred in parsed_bb.predictions:
                meta = fixture_meta.get(pred.match_id)
                if not meta:
                    continue
                all_prediction_rows.append({
                    "Match_ID": pred.match_id,
                    "Match_Date": meta["Match_Date"],
                    "League": meta["League"],
                    "Fixture": meta["Fixture"],
                    "1X2_Pick": pred.moneyline_pick,
                    "1X2_Probs": pred.win_probs,
                    "Double_Chance": "N/A",
                    "Draw_No_Bet": pred.spread_pick,
                    "Goals_Or_Pts_OU_Main": pred.total_points_ou,
                    "HT_Goals_OU": "N/A",
                    "Goals_OU_1_5": "N/A",
                    "Goals_OU_2_5": "N/A",
                    "Goals_OU_3_5": "N/A",
                    "BTTS_Pick": f"Both Teams 100+ Pts: {pred.both_teams_100_plus}",
                    "Team_To_Score_1Plus": "N/A",
                    "Corners_OU_8_5": "N/A",
                    "Corners_OU_9_5": "N/A",
                    "Corners_OU_10_5": "N/A",
                    "Most_Corners_Pick": "N/A",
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