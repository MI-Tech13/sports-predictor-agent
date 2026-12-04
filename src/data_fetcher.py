from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
import requests
from pydantic import BaseModel, Field
from google.genai import types
from google.genai.errors import APIError
from src.config import generate_with_fallback
from src.sheets_db import SheetsDB

# Built-in league directory (Sport -> League Code -> ESPN Slug & Display Name)
LEAGUE_DIRECTORY = {
    "Football": {
        # England
        "PL": {"slug": "eng.1", "name": "Premier League (England)"},
        "ELC": {"slug": "eng.2", "name": "EFL Championship (England)"},
        "EL1": {"slug": "eng.3", "name": "EFL League One (England)"},
        "EL2": {"slug": "eng.4", "name": "EFL League Two (England)"},
        # Spain
        "LL": {"slug": "esp.1", "name": "La Liga (Spain)"},
        "LL2": {"slug": "esp.2", "name": "La Liga 2 (Spain)"},
        # Germany
        "BL": {"slug": "ger.1", "name": "Bundesliga (Germany)"},
        "BL2": {"slug": "ger.2", "name": "2. Bundesliga (Germany)"},
        # Italy
        "SA": {"slug": "ita.1", "name": "Serie A (Italy)"},
        "SB": {"slug": "ita.2", "name": "Serie B (Italy)"},
        # France
        "L1": {"slug": "fra.1", "name": "Ligue 1 (France)"},
        # Belgium
        "BEL": {"slug": "bel.1", "name": "Belgian Pro League (Belgium)"},
        # Scotland
        "SCO": {"slug": "sco.1", "name": "Scottish Premiership (Scotland)"},
        # Netherlands
        "NED1": {"slug": "ned.1", "name": "Eredivisie (Netherlands)"},
        "NED2": {"slug": "ned.2", "name": "Eerste Divisie (Netherlands)"},
        # Denmark
        "DEN": {"slug": "den.1", "name": "Danish Superliga (Denmark)"},
        # Turkey
        "TUR": {"slug": "tur.1", "name": "Turkish Süper Lig (Turkey)"},
        # Sweden
        "SWE": {"slug": "swe.1", "name": "Swedish Allsvenskan (Sweden)"},
        # Continental & Local
        "UCL": {"slug": "uefa.champions", "name": "UEFA Champions League"},
        "NPFL": {"slug": "nga.1", "name": "Nigeria Premier Football League"},
    },
    "Basketball": {
        "NBA": {"slug": "nba", "name": "NBA"},
        "NCAA": {"slug": "mens-college-basketball", "name": "NCAA Men's Basketball"},
        "WNBA": {"slug": "wnba", "name": "WNBA"},
    },
}


# =========================================================
# SPORT-ISOLATED PYDANTIC ENRICHMENT SCHEMAS
# =========================================================
class FootballClubIntel(BaseModel):
    club_name: str
    league_rank: int = Field(description="Current league table rank (1-based; 0 if cup)")
    played: int = Field(description="Total league games played this season")
    wins: int = Field(description="Total wins this season")
    draws: int = Field(description="Total draws this season")
    losses: int = Field(description="Total losses this season")
    goals_for: int = Field(description="Total goals scored this season")
    goals_against: int = Field(description="Total goals conceded this season")
    home_split_stats: str = Field(
        description="Home-only record & averages e.g. 'Home: 8P 6W-1D-1L, GF:18 GA:6, Avg GF:2.25 GA:0.75, FT O1.5:88%'"
    )
    away_split_stats: str = Field(
        description="Away-only record & averages e.g. 'Away: 8P 3W-2D-3L, GF:11 GA:12, Avg GF:1.38 GA:1.50, FT O1.5:75%'"
    )
    ht_goal_rates: str = Field(
        description="Half-Time goal frequencies e.g. 'Home HT O0.5: 78% | Home HT O1.5: 38% | Away HT O0.5: 71% | Away HT O1.5: 33%'"
    )
    avg_for_last5: float = Field(description="Average goals scored per match across last 5-10 multi-comp matches")
    avg_against_last5: float = Field(description="Average goals conceded per match across last 5-10 multi-comp matches")
    avg_corners_for: float = Field(description="Average corners won per league match")
    avg_corners_against: float = Field(description="Average corners conceded per league match")
    form_last5: str = Field(description="Last 5-8 multi-competition results string e.g. 'W-W-D-L-W-W'")
    injury_news_summary: str = Field(description="Concise squad injury, suspension, and motivation summary")


class FootballLeagueIntelBatch(BaseModel):
    clubs: List[FootballClubIntel]


class BasketballTeamIntel(BaseModel):
    club_name: str
    league_rank: int = Field(description="Current conference/league standing rank")
    played: int = Field(description="Total games played this season")
    wins: int = Field(description="Total wins this season")
    losses: int = Field(description="Total losses this season")
    pts_for: int = Field(description="Total points scored this season")
    pts_against: int = Field(description="Total points allowed this season")
    home_split_stats: str = Field(description="Home record & scoring e.g. 'Home: 12-3, PPG: 118.4, Opp PPG: 109.2'")
    away_split_stats: str = Field(description="Away record & scoring e.g. 'Away: 8-7, PPG: 112.1, Opp PPG: 113.5'")
    avg_for_last5: float = Field(description="Average points scored per game over last 5 games")
    avg_against_last5: float = Field(description="Average points allowed per game over last 5 games")
    form_last5: str = Field(description="Last 5 game results e.g. 'W-W-L-W-L'")
    injury_news_summary: str = Field(description="Concise star player injury and rotation report")


class BasketballLeagueIntelBatch(BaseModel):
    clubs: List[BasketballTeamIntel]


class FixtureH2HItem(BaseModel):
    match_id: str = Field(description="Exact Match_ID provided")
    h2h_summary: str = Field(
        description="Concise last-5 head-to-head summary e.g. 'Last 5 H2H: Home 3W-1D-1L, Avg Goals 2.8, O1.5 in 4/5, BTTS 3/5'"
    )


class FixtureH2HBatch(BaseModel):
    matchups: List[FixtureH2HItem]


def _espn_sport_path(sport: str) -> str:
    return "soccer" if sport.lower() == "football" else "basketball"


def fetch_fixtures_for_window(sport: str, league_code: str, days_ahead: int = 7) -> List[Dict[str, Any]]:
    """
    Fetch scheduled (and recent yesterday) fixtures for the chosen sport and league
    across [yesterday .. today + days_ahead] using daily YYYYMMDD queries on ESPN's
    scoreboard API so dense 24-team leagues never hit the 100-event monthly cap.
    """
    sport_leagues = LEAGUE_DIRECTORY.get(sport, {})
    league_info = sport_leagues.get(league_code)
    if not league_info:
        raise ValueError(f"Unsupported league code '{league_code}' for sport '{sport}'.")

    sport_path = _espn_sport_path(sport)
    slug = league_info["slug"]
    league_name = league_info["name"]

    now_utc = datetime.now(timezone.utc)
    start_dt = (now_utc - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    end_dt = (now_utc + timedelta(days=int(days_ahead))).replace(hour=23, minute=59, second=59, microsecond=0)

    day_buckets: List[str] = []
    cursor = start_dt
    while cursor <= end_dt + timedelta(days=1):
        day_buckets.append(cursor.strftime("%Y%m%d"))
        cursor += timedelta(days=1)

    url = f"https://site.api.espn.com/apis/site/v2/sports/{sport_path}/{slug}/scoreboard"
    seen_ids = set()
    fixtures: List[Dict[str, Any]] = []

    for ymd in day_buckets:
        resp = requests.get(url, params={"dates": ymd, "limit": 100}, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        for event in data.get("events", []):
            raw_id = str(event.get("id", ""))
            if not raw_id or raw_id in seen_ids:
                continue

            raw_date = event.get("date", "")
            try:
                event_dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
            except ValueError:
                continue

            if not (start_dt <= event_dt <= end_dt):
                continue

            seen_ids.add(raw_id)
            match_id = f"{sport[:3].upper()}_{league_code}_{raw_id}"
            match_date = event_dt.strftime("%Y-%m-%d %H:%M UTC")
            comp = event.get("competitions", [{}])[0]
            competitors = comp.get("competitors", [])
            if len(competitors) < 2:
                continue

            home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

            status_type = event.get("status", {}).get("type", {})
            state = status_type.get("state", "pre")
            status_label = "Completed" if state == "post" else ("Live" if state == "in" else "Scheduled")

            home_score = home.get("score", "") if state == "post" else ""
            away_score = away.get("score", "") if state == "post" else ""

            fixtures.append({
                "Match_ID": match_id,
                "Sport": sport,
                "League": league_name,
                "Match_Date": match_date,
                "Home_Team": home["team"]["displayName"],
                "Away_Team": away["team"]["displayName"],
                "Status": status_label,
                "Actual_Home_Score": home_score,
                "Actual_Away_Score": away_score,
                "Actual_HT_Score": "",
                "Actual_Total_Corners": "",
                "H2H_Summary": "",
                "Settled": "NO" if status_label != "Completed" else "PENDING",
            })

    fixtures.sort(key=lambda x: x["Match_Date"])
    return fixtures


def fetch_espn_standings(sport: str, league_code: str) -> Dict[str, Dict[str, Any]]:
    """Fetch official live overall + Home/Away venue splits from ESPN's v2 standings API."""
    league_info = LEAGUE_DIRECTORY.get(sport, {}).get(league_code)
    if not league_info:
        return {}

    sport_path = _espn_sport_path(sport)
    slug = league_info["slug"]
    url = f"https://site.api.espn.com/apis/v2/sports/{sport_path}/{slug}/standings"

    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return {}

    standings_map: Dict[str, Dict[str, Any]] = {}

    def _extract_entries(node: Dict[str, Any]):
        if "standings" in node and "entries" in node["standings"]:
            for idx, entry in enumerate(node["standings"]["entries"], start=1):
                team_name = entry.get("team", {}).get("displayName", "")
                stats_num = {s["name"]: s.get("value", 0) for s in entry.get("stats", []) if "name" in s}
                stats_disp = {
                    (s.get("type") or s.get("name")): s.get("displayValue", "")
                    for s in entry.get("stats", [])
                }

                home_rec = stats_disp.get("home") or stats_disp.get("Home") or ""
                away_rec = stats_disp.get("road") or stats_disp.get("away") or stats_disp.get("Away") or ""

                if team_name:
                    standings_map[team_name] = {
                        "rank": int(stats_num.get("rank", idx)),
                        "played": int(stats_num.get("gamesPlayed", 0)),
                        "wins": int(stats_num.get("wins", 0)),
                        "draws": int(stats_num.get("ties", 0)),
                        "losses": int(stats_num.get("losses", 0)),
                        "for": int(stats_num.get("pointsFor", 0)),
                        "against": int(stats_num.get("pointsAgainst", 0)),
                        "home_record_raw": home_rec,
                        "away_record_raw": away_rec,
                    }
        for child in node.get("children", []):
            _extract_entries(child)

    _extract_entries(data)
    return standings_map


def _build_football_enrichment_prompt(
    today_str: str,
    league_name: str,
    unique_teams: List[str],
    standings_context: str,
) -> str:
    """Dedicated Football prompt gathering venue splits, HT 0.5/1.5 rates, multi-comp form, and corners."""
    return f"""
    Today's date is {today_str}. Provide structured current-season Football analytics for
    these {league_name} clubs: {", ".join(unique_teams)}.

    Verified Live Standings & Venue Snapshot:
    {standings_context}

    Football Data Collection Rules:
    - Return one structured entry per club using the exact club name provided.
    - Prefer the Verified Live Standings & Venue Snapshot numbers where provided.
    - home_split_stats: Provide Home-only matches played, W-D-L, goals scored/conceded, average goals scored/conceded at home, and Full-Time Over 0.5 & Over 1.5 goal percentages at home (e.g. 'Home: 8P 6W-1D-1L, GF:18 GA:6, Avg:2.25/0.75, FT O0.5:100% O1.5:88%').
    - away_split_stats: Provide Away-only matches played, W-D-L, goals scored/conceded, average goals scored/conceded away, and Full-Time Over 0.5 & Over 1.5 goal percentages away (e.g. 'Away: 8P 3W-2D-3L, GF:10 GA:12, Avg:1.25/1.50, FT O0.5:88% O1.5:75%').
    - ht_goal_rates: Provide Half-Time (1st Half) Over 0.5 and Over 1.5 goal frequencies for Home matches and Away matches (e.g. 'Home HT O0.5: 75% O1.5: 38% | Away HT O0.5: 71% O1.5: 29%').
    - avg_for_last5 & avg_against_last5: Average goals scored/conceded across their last 5 to 10 matches across all competitions (league + cups).
    - avg_corners_for & avg_corners_against: Accurate seasonal average corners won and conceded per league match.
    - form_last5: Last 5–8 multi-competition results string (e.g. 'W-W-D-L-W-W') and concise injury/motivation notes.
    """


def _build_basketball_enrichment_prompt(
    today_str: str,
    league_name: str,
    unique_teams: List[str],
    standings_context: str,
) -> str:
    """Dedicated Basketball prompt gathering Home/Away scoring splits, form, and roster injuries."""
    return f"""
    Today's date is {today_str}. Provide structured current-season Basketball analytics for
    these {league_name} teams: {", ".join(unique_teams)}.

    Verified Live Standings & Venue Snapshot:
    {standings_context}

    Basketball Data Collection Rules:
    - Return one structured entry per team using the exact team name provided.
    - Prefer the Verified Live Standings & Venue Snapshot numbers where provided.
    - home_split_stats: Home-only W-L record and average points scored/allowed at home.
    - away_split_stats: Away-only W-L record and average points scored/allowed on the road.
    - Provide last-5 game scoring/allowing averages, form string, and star player injury/rotation report.
    """


def fetch_and_enrich_clubs(
    sport: str,
    league_code: str,
    league_name: str,
    team_names: List[str],
) -> List[Dict[str, Any]]:
    """Combine live ESPN standings & venue splits with sport-isolated Gemini intelligence."""
    if not team_names:
        return []

    unique_teams = sorted(set(team_names))
    live_standings = fetch_espn_standings(sport, league_code)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    is_football = sport.lower() == "football"

    standings_context = "\n".join(
        f"- {t}: {live_standings[t]}" if t in live_standings else f"- {t}: (lookup current season stats)"
        for t in unique_teams
    )

    if is_football:
        prompt = _build_football_enrichment_prompt(today_str, league_name, unique_teams, standings_context)
        schema_cls = FootballLeagueIntelBatch
    else:
        prompt = _build_basketball_enrichment_prompt(today_str, league_name, unique_teams, standings_context)
        schema_cls = BasketballLeagueIntelBatch

    try:
        response = generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
                response_mime_type="application/json",
                response_schema=schema_cls,
                temperature=0.1,
            ),
        )
    except (APIError, RuntimeError):
        response = generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema_cls,
                temperature=0.1,
            ),
        )

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    club_rows: List[Dict[str, Any]] = []

    if is_football:
        parsed_fb: FootballLeagueIntelBatch = response.parsed
        for c in parsed_fb.clubs:
            st = live_standings.get(c.club_name, {})
            club_id = f"{sport[:3].upper()}_{league_name.replace(' ', '_')}_{c.club_name.replace(' ', '_')}"
            club_rows.append({
                "Club_ID": club_id,
                "Sport": sport,
                "League": league_name,
                "League_Rank": st.get("rank", c.league_rank),
                "Club_Name": c.club_name,
                "Played": st.get("played", c.played),
                "Wins": st.get("wins", c.wins),
                "Draws": st.get("draws", c.draws),
                "Losses": st.get("losses", c.losses),
                "Goals_Or_Pts_For": st.get("for", c.goals_for),
                "Goals_Or_Pts_Against": st.get("against", c.goals_against),
                "Home_Split_Stats": c.home_split_stats,
                "Away_Split_Stats": c.away_split_stats,
                "HT_Goal_Rates": c.ht_goal_rates,
                "Avg_For_Last5": round(c.avg_for_last5, 2),
                "Avg_Against_Last5": round(c.avg_against_last5, 2),
                "Avg_Corners_For": round(c.avg_corners_for, 2),
                "Avg_Corners_Against": round(c.avg_corners_against, 2),
                "Form_Last5": c.form_last5,
                "Injury_News_Summary": c.injury_news_summary,
                "Updated_At": now_str,
            })
    else:
        parsed_bb: BasketballLeagueIntelBatch = response.parsed
        for c in parsed_bb.clubs:
            st = live_standings.get(c.club_name, {})
            club_id = f"{sport[:3].upper()}_{league_name.replace(' ', '_')}_{c.club_name.replace(' ', '_')}"
            club_rows.append({
                "Club_ID": club_id,
                "Sport": sport,
                "League": league_name,
                "League_Rank": st.get("rank", c.league_rank),
                "Club_Name": c.club_name,
                "Played": st.get("played", c.played),
                "Wins": st.get("wins", c.wins),
                "Draws": 0,
                "Losses": st.get("losses", c.losses),
                "Goals_Or_Pts_For": st.get("for", c.pts_for),
                "Goals_Or_Pts_Against": st.get("against", c.pts_against),
                "Home_Split_Stats": c.home_split_stats,
                "Away_Split_Stats": c.away_split_stats,
                "HT_Goal_Rates": "N/A",
                "Avg_For_Last5": round(c.avg_for_last5, 2),
                "Avg_Against_Last5": round(c.avg_against_last5, 2),
                "Avg_Corners_For": 0.0,
                "Avg_Corners_Against": 0.0,
                "Form_Last5": c.form_last5,
                "Injury_News_Summary": c.injury_news_summary,
                "Updated_At": now_str,
            })

    return club_rows


def enrich_fixtures_with_h2h(sport: str, league_name: str, fixtures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fetch last-5 Head-to-Head (H2H) history for scheduled matchups to feed Priority 5."""
    scheduled = [f for f in fixtures if f.get("Status") == "Scheduled"]
    if not scheduled:
        return fixtures

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    match_lines = [
        f"- Match_ID: {f['Match_ID']} | {f['Home_Team']} (Home) vs {f['Away_Team']} (Away)"
        for f in scheduled
    ]

    prompt = f"""
    Today's date is {today_str}. For each {league_name} ({sport}) matchup below, summarize the
    last 5 direct Head-to-Head (H2H) meetings between the two sides (W-D-L record, average total
    goals/points, and Over 1.5 / BTTS or scoring trend):

    {chr(10).join(match_lines)}

    Preserve exact Match_ID strings.
    """

    try:
        response = generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
                response_mime_type="application/json",
                response_schema=FixtureH2HBatch,
                temperature=0.1,
            ),
        )
    except (APIError, RuntimeError):
        response = generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=FixtureH2HBatch,
                temperature=0.1,
            ),
        )

    parsed: FixtureH2HBatch = response.parsed
    h2h_map = {item.match_id: item.h2h_summary for item in parsed.matchups}
    for f in fixtures:
        if f["Match_ID"] in h2h_map:
            f["H2H_Summary"] = h2h_map[f["Match_ID"]]
    return fixtures


def sync_league_data(
    sport: Optional[str] = None,
    league_code: Optional[str] = None,
    days_ahead: Optional[int] = None,
) -> Dict[str, Any]:
    """End-to-end Step 2 runner: fetches fixtures + H2H + venue-split club intel and writes to Google Sheets."""
    db = SheetsDB()
    cfg = db.get_config()
    sport = sport or cfg.get("SPORT", "Football")
    league_code = league_code or cfg.get("LEAGUE_CODE", "PL")
    days_ahead = int(days_ahead if days_ahead is not None else cfg.get("DAYS_AHEAD", 7))

    league_name = LEAGUE_DIRECTORY.get(sport, {}).get(league_code, {}).get("name", league_code)
    print(f"[Step 2] Syncing {sport} — {league_name} (next {days_ahead} days)...")

    fixtures = fetch_fixtures_for_window(sport, league_code, days_ahead)
    fixtures = enrich_fixtures_with_h2h(sport, league_name, fixtures)
    saved_fixtures = db.upsert_rows("Fixtures_Raw", "Match_ID", fixtures)
    print(f" -> Upserted {saved_fixtures} fixtures (with H2H) into 'Fixtures_Raw'.")

    teams: List[str] = []
    for f in fixtures:
        teams.extend([f["Home_Team"], f["Away_Team"]])

    club_rows = fetch_and_enrich_clubs(sport, league_code, league_name, teams)
    saved_clubs = db.upsert_rows("Clubs_DB", "Club_ID", club_rows)
    print(f" -> Upserted {saved_clubs} club profiles (with Home/Away splits & HT rates) into 'Clubs_DB'.")

    db.stamp_last_updated()
    return {"fixtures_synced": saved_fixtures, "clubs_synced": saved_clubs}


if __name__ == "__main__":
    sync_league_data()