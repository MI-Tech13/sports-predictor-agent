from datetime import datetime, timezone
from typing import Any, Dict, List
import pandas as pd
from src.config import get_spreadsheet

TAB_HEADERS: Dict[str, List[str]] = {
    "Config": ["Key", "Value"],
    "Clubs_DB": [
        "Club_ID",
        "Sport",
        "League",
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
    ],
    "Fixtures_Raw": [
        "Match_ID",
        "Sport",
        "League",
        "Match_Date",
        "Home_Team",
        "Away_Team",
        "Status",
        "Actual_Home_Score",
        "Actual_Away_Score",
        "Actual_HT_Score",
        "Actual_Total_Corners",
        "H2H_Summary",
        "Settled",
    ],
    "Predictions_Log": [
        "Match_ID",
        "Match_Date",
        "League",
        "Fixture",
        "1X2_Pick",
        "1X2_Probs",
        "Double_Chance",
        "Draw_No_Bet",
        "Goals_Or_Pts_OU_Main",
        "HT_Goals_OU",
        "Goals_OU_1_5",
        "Goals_OU_2_5",
        "Goals_OU_3_5",
        "BTTS_Pick",
        "Team_To_Score_1Plus",
        "Corners_OU_8_5",
        "Corners_OU_9_5",
        "Corners_OU_10_5",
        "Most_Corners_Pick",
        "Confidence_Score",
        "Tactical_Reasoning",
        "Outcome_Grade",
    ],
}

DEFAULT_CONFIG: Dict[str, str] = {
    "SPORT": "Football",
    "LEAGUE_CODE": "PL",
    "LEAGUE_NAME": "Premier League",
    "DAYS_AHEAD": "7",
    "LAST_UPDATED": "Never",
}


class SheetsDB:
    """Wrapper around Google Sheets tabs with automatic schema header reconciliation."""

    def __init__(self) -> None:
        self.sheet = get_spreadsheet()
        self._ensure_tabs_and_headers()

    def _ensure_tabs_and_headers(self) -> None:
        existing_titles = {ws.title: ws for ws in self.sheet.worksheets()}
        for tab_name, expected_headers in TAB_HEADERS.items():
            if tab_name not in existing_titles:
                ws = self.sheet.add_worksheet(title=tab_name, rows=1000, cols=len(expected_headers) + 2)
                ws.update("A1", [expected_headers])
                if tab_name == "Config":
                    ws.update("A2", [[k, v] for k, v in DEFAULT_CONFIG.items()])
            else:
                ws = existing_titles[tab_name]
                current_headers = ws.row_values(1)
                if not current_headers:
                    ws.update("A1", [expected_headers])
                else:
                    missing = [h for h in expected_headers if h not in current_headers]
                    if missing:
                        merged = current_headers + missing
                        ws.update("A1", [merged])

    def get_config(self) -> Dict[str, str]:
        ws = self.sheet.worksheet("Config")
        rows = ws.get_all_values()
        cfg = dict(DEFAULT_CONFIG)
        for row in rows[1:]:
            if len(row) >= 2 and row[0].strip():
                cfg[row[0].strip()] = row[1].strip()
        return cfg

    def update_config(self, updates: Dict[str, Any]) -> None:
        cfg = self.get_config()
        for k, v in updates.items():
            cfg[str(k)] = str(v)
        ws = self.sheet.worksheet("Config")
        ws.clear()
        ws.update("A1", [["Key", "Value"]] + [[k, v] for k, v in cfg.items()])

    def stamp_last_updated(self) -> None:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        self.update_config({"LAST_UPDATED": now_str})

    def get_table_df(self, tab_name: str) -> pd.DataFrame:
        ws = self.sheet.worksheet(tab_name)
        records = ws.get_all_records()
        expected = TAB_HEADERS.get(tab_name, [])
        if not records:
            return pd.DataFrame(columns=expected)
        df = pd.DataFrame(records)
        for col in expected:
            if col not in df.columns:
                df[col] = ""
        return df

    def upsert_rows(self, tab_name: str, key_col: str, rows: List[Dict[str, Any]]) -> int:
        if not rows:
            return 0
        ws = self.sheet.worksheet(tab_name)
        headers = ws.row_values(1) or TAB_HEADERS[tab_name]
        existing_records = ws.get_all_records()

        index_by_key: Dict[str, Dict[str, Any]] = {}
        ordered_keys: List[str] = []
        for rec in existing_records:
            k = str(rec.get(key_col, "")).strip()
            if k:
                index_by_key[k] = rec
                ordered_keys.append(k)

        for new_row in rows:
            k = str(new_row.get(key_col, "")).strip()
            if not k:
                continue
            if k in index_by_key:
                # Preserve existing H2H_Summary or Settled if new_row leaves them blank
                merged = dict(index_by_key[k])
                for col, val in new_row.items():
                    if val != "" or col not in ("H2H_Summary", "Actual_Total_Corners"):
                        merged[col] = val
                index_by_key[k] = merged
            else:
                index_by_key[k] = new_row
                ordered_keys.append(k)

        matrix = [headers]
        for k in ordered_keys:
            rec = index_by_key[k]
            matrix.append([rec.get(h, "") for h in headers])

        ws.clear()
        ws.update("A1", matrix)
        return len(rows)