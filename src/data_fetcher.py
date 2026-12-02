from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
import requests
from pydantic import BaseModel, Field
from google.genai import types
from google.genai.errors import APIError
from src.config import generate_with_fallback
from src.sheets_db import SheetsDB

# Built-in league directory (Sport -> League Code -> ESPN Slug & Display Name)
LEAGUE_DIRECTORY = {
    "Football": {
        "PL": {"slug": "eng.1", "name": "Premier League"},
        "LL": {"slug": "esp.1", "name": "La Liga"},
        "BL": {"slug": "ger.1", "name": "Bundesliga"},
        "SA": {"slug": "ita.1", "name": "Serie A"},
        "L1": {"slug": "fra.1", "name": "Ligue 1"},
        "UCL": {"slug": "uefa.champions", "name": "UEFA Champions League"},
        "NPFL": {"slug": "nga.1", "name": "Nigeria Premier Football League"},
    },
    "Basketball": {
        "NBA": {"slug": "nba", "name": "NBA"},
        "NCAA": {"slug": "mens-college-basketball", "name": "NCAA Men's Basketball"},
        "WNBA": {"slug": "wnba", "name": "WNBA"},
    },
}


class ClubWebIntel(BaseModel):
    club_name: str
    played: int = Field(description="Total league games played this season")
    wins: int = Field(description="Total wins this season")
    draws: int = Field(description="Total draws this season (0 for Basketball)")
    losses: int = Field(description="Total losses this season")
    goals_or_pts_for: int = Field(description="Total goals (Football) or points (Basketball) scored this season")
    goals_or_pts_against: int = Field(description="Total goals or points conceded this season")
    avg_for_last5: float = Field(description="Average goals or points scored per match over the last 5 matches")
    avg_against_last5: float = Field(description="Average goals or points conceded per match over the last 5 matches")
    avg_corners_for: float = Field(description="Average corners won per match (Football only; 0.0 for Basketball)")
    avg_corners_against: float = Field(description="Average corners conceded per match (Football only; 0.0 for Basketball)")
    form_last5: str = Field(description="Last 5 match results string e.g. 'W-D-W-L-W'")
    injury_news_summary: str = Field(description="Concise summary of current injuries, suspensions, and tactical form")


class LeagueIntelBatch(BaseModel):
    clubs: List[ClubWebIntel]


def _espn_sport_path(sport: str) -> str:
    return "soccer" if sport.lower() == "football" else "basketball"


def fetch_fixtures_for_window(sport: str, league_code: str, days_ahead: int = 7) -> List[Dict[str, Any]]:
    """
    Fetch scheduled (and recent yesterday) fixtures for the chosen sport and league
    across [yesterday .. today + days_ahead] using ESPN's public scoreboard API.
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

    month_buckets: List[str] = []
    cursor = start_dt.replace(day=1)
    while cursor <= end_dt:
        ym = cursor.strftime("%Y%m")
        if ym not in month_buckets:
            month_buckets.append(ym)
        if cursor.month == 12:
            cursor = cursor.replace(year=cursor.year + 1, month=1)
        else:
            cursor = cursor.replace(month=cursor.month + 1)

    url = f"https://site.api.espn.com/apis/site/v2/sports/{sport_path}/{slug}/scoreboard"
    seen_ids = set()
    fixtures: List[Dict[str, Any]] = []

    for ym in month_buckets:
        resp = requests.get(url, params={"dates": ym, "limit": 100}, timeout=20)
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
                "Actual_Total_Corners": "",
                "Settled": "NO" if status_label != "Completed" else "PENDING",
            })

    fixtures.sort(key=lambda x: x["Match_Date"])
    return fixtures


def fetch_espn_standings(sport: str, league_code: str) -> Dict[str, Dict[str, Any]]:
    """Fetch official live standings from ESPN's public v2 standings endpoint."""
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
            for entry in node["standings"]["entries"]:
                team_name = entry.get("team", {}).get("displayName", "")
                stats = {s["name"]: s.get("value", 0) for s in entry.get("stats", []) if "name" in s}
                if team_name:
                    standings_map[team_name] = {
                        "played": int(stats.get("gamesPlayed", 0)),
                        "wins": int(stats.get("wins", 0)),
                        "draws": int(stats.get("ties", 0)),
                        "losses": int(stats.get("losses", 0)),
                        "for": int(stats.get("pointsFor", 0)),
                        "against": int(stats.get("pointsAgainst", 0)),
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
    """Dedicated Football club scouting, corners, and squad injury prompt."""
    return f"""
    Today's date is {today_str}. Provide structured current-season Football analytics for
    these {league_name} clubs: {", ".join(unique_teams)}.

    Verified Live Standings Snapshot:
    {standings_context}

    Football Scouting Rules:
    - Return one structured entry per club using the exact club name provided.
    - Prefer the Verified Live Standings Snapshot numbers where provided.
    - Provide accurate seasonal average corners won (avg_corners_for) and corners conceded
      (avg_corners_against) per league match.
    - Provide recent last-5 league form string (e.g. 'W-D-W-L-W'), avg_for_last5 (goals scored/game),
      avg_against_last5 (goals conceded/game), and concise key player injury/suspension news.
    """


def _build_basketball_enrichment_prompt(
    today_str: str,
    league_name: str,
    unique_teams: List[str],
    standings_context: str,
) -> str:
    """Dedicated Basketball roster efficiency, pace, and injury report prompt."""
    return f"""
    Today's date is {today_str}. Provide structured current-season Basketball analytics for
    these {league_name} teams: {", ".join(unique_teams)}.

    Verified Live Standings Snapshot:
    {standings_context}

    Basketball Scouting Rules:
    - Return one structured entry per team using the exact team name provided.
    - Prefer the Verified Live Standings Snapshot numbers where provided.
    - Set draws=0, avg_corners_for=0.0, and avg_corners_against=0.0 since this is Basketball.
    - Provide recent last-5 game form string (e.g. 'W-W-L-W-L'), avg_for_last5 (points scored/game),
      avg_against_last5 (points allowed/game), and concise star player injury/rotation status.
    """


def fetch_and_enrich_clubs(
    sport: str,
    league_code: str,
    league_name: str,
    team_names: List[str],
) -> List[Dict[str, Any]]:
    """
    Combine real-time ESPN standings with sport-specific Gemini structured analysis
    (using Google Search grounding when permitted on the API tier, with automatic fallback).
    """
    if not team_names:
        return []

    unique_teams = sorted(set(team_names))
    live_standings = fetch_espn_standings(sport, league_code)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    standings_context = "\n".join(
        f"- {t}: {live_standings[t]}" if t in live_standings else f"- {t}: (lookup current season stats)"
        for t in unique_teams
    )

    if sport.lower() == "football":
        prompt = _build_football_enrichment_prompt(today_str, league_name, unique_teams, standings_context)
    else:
        prompt = _build_basketball_enrichment_prompt(today_str, league_name, unique_teams, standings_context)

    try:
        response = generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
                response_mime_type="application/json",
                response_schema=LeagueIntelBatch,
                temperature=0.1,
            ),
        )
    except (APIError, RuntimeError):
        # Fallback without Search Grounding if restricted on Free Tier
        response = generate_with_fallback(
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=LeagueIntelBatch,
                temperature=0.1,
            ),
        )

    parsed: LeagueIntelBatch = response.parsed
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    club_rows: List[Dict[str, Any]] = []

    for c in parsed.clubs:
        st = live_standings.get(c.club_name, {})
        club_id = f"{sport[:3].upper()}_{league_name.replace(' ', '_')}_{c.club_name.replace(' ', '_')}"
        club_rows.append({
            "Club_ID": club_id,
            "Sport": sport,
            "League": league_name,
            "Club_Name": c.club_name,
            "Played": st.get("played", c.played),
            "Wins": st.get("wins", c.wins),
            "Draws": st.get("draws", c.draws),
            "Losses": st.get("losses", c.losses),
            "Goals_Or_Pts_For": st.get("for", c.goals_or_pts_for),
            "Goals_Or_Pts_Against": st.get("against", c.goals_or_pts_against),
            "Avg_For_Last5": round(c.avg_for_last5, 2),
            "Avg_Against_Last5": round(c.avg_against_last5, 2),
            "Avg_Corners_For": round(c.avg_corners_for, 2),
            "Avg_Corners_Against": round(c.avg_corners_against, 2),
            "Form_Last5": c.form_last5,
            "Injury_News_Summary": c.injury_news_summary,
            "Updated_At": now_str,
        })

    return club_rows


def sync_league_data() -> Dict[str, Any]:
    """End-to-end Step 2 runner: reads Config, fetches fixtures + club intel, writes to Google Sheets."""
    db = SheetsDB()
    cfg = db.get_config()
    sport = cfg.get("SPORT", "Football")
    league_code = cfg.get("LEAGUE_CODE", "PL")
    days_ahead = int(cfg.get("DAYS_AHEAD", 7))

    league_name = LEAGUE_DIRECTORY.get(sport, {}).get(league_code, {}).get("name", league_code)
    print(f"[Step 2] Syncing {sport} — {league_name} (next {days_ahead} days)...")

    fixtures = fetch_fixtures_for_window(sport, league_code, days_ahead)
    saved_fixtures = db.upsert_rows("Fixtures_Raw", "Match_ID", fixtures)
    print(f" -> Upserted {saved_fixtures} fixtures into 'Fixtures_Raw'.")

    teams: List[str] = []
    for f in fixtures:
        teams.extend([f["Home_Team"], f["Away_Team"]])

    club_rows = fetch_and_enrich_clubs(sport, league_code, league_name, teams)
    saved_clubs = db.upsert_rows("Clubs_DB", "Club_ID", club_rows)
    print(f" -> Upserted {saved_clubs} club profiles into 'Clubs_DB'.")

    db.stamp_last_updated()
    return {"fixtures_synced": saved_fixtures, "clubs_synced": saved_clubs}


if __name__ == "__main__":
    sync_league_data()