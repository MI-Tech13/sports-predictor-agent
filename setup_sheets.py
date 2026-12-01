from datetime import datetime, timezone
from src.config import get_spreadsheet

SCHEMA = {
    "Config": [
        "Setting_Key",
        "Setting_Value",
    ],
    "Clubs_DB": [
        "Club_ID",
        "Sport",
        "League",
        "Club_Name",
        "Played",
        "Wins",
        "Draws",
        "Losses",
        "Goals_Or_Pts_For",
        "Goals_Or_Pts_Against",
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
        "Actual_Total_Corners",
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
        "Goals_OU_1_5",
        "Goals_OU_2_5",
        "Goals_OU_3_5",
        "BTTS_Pick",
        "Corners_OU_8_5",
        "Corners_OU_9_5",
        "Corners_OU_10_5",
        "Most_Corners_Pick",
        "Confidence_Score",
        "Tactical_Reasoning",
        "Outcome_Grade",
    ],
}

DEFAULT_CONFIG_ROWS = [
    ["SPORT", "Football"],
    ["LEAGUE_CODE", "PL"],
    ["LEAGUE_NAME", "Premier League"],
    ["DAYS_AHEAD", "7"],
    ["LAST_UPDATED", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")],
]


def initialize_database():
    print("Connecting to Google Sheets...")
    sheet = get_spreadsheet()
    existing_titles = {ws.title: ws for ws in sheet.worksheets()}

    for tab_name, headers in SCHEMA.items():
        if tab_name in existing_titles:
            ws = existing_titles[tab_name]
            print(f"Tab '{tab_name}' already exists — updating headers...")
        else:
            ws = sheet.add_worksheet(title=tab_name, rows=1000, cols=len(headers))
            print(f"Created tab '{tab_name}'.")

        ws.update(range_name="A1", values=[headers])
        ws.format("1:1", {"textFormat": {"bold": True}})

    # Populate default Config settings if empty below header
    config_ws = sheet.worksheet("Config")
    if len(config_ws.get_all_values()) <= 1:
        config_ws.update(range_name="A2", values=DEFAULT_CONFIG_ROWS)
        print("Populated default rows in 'Config'.")

    # Remove default 'Sheet1' if it still exists and is empty
    if "Sheet1" in existing_titles and len(sheet.worksheets()) > 1:
        sheet.del_worksheet(existing_titles["Sheet1"])
        print("Removed unused 'Sheet1'.")

    print("\nSuccess! Your Google Sheet database is initialized and ready.")


if __name__ == "__main__":
    initialize_database()