from datetime import datetime, timezone
from typing import Any, Dict, List
import pandas as pd
from src.config import get_spreadsheet


class SheetsDB:
    """Clean read/upsert wrapper around Sports_AI_Predictor_DB."""

    def __init__(self):
        self.sheet = get_spreadsheet()

    def _ws(self, tab_name: str):
        return self.sheet.worksheet(tab_name)

    def get_config(self) -> Dict[str, str]:
        """Return Config tab key-value pairs as a dictionary."""
        rows = self._ws("Config").get_all_records()
        return {str(r["Setting_Key"]).strip(): str(r["Setting_Value"]).strip() for r in rows if r.get("Setting_Key")}

    def update_config(self, updates: Dict[str, Any]) -> None:
        """Update or insert key-value settings in Config tab."""
        ws = self._ws("Config")
        records = ws.get_all_values()
        key_to_row = {row[0].strip(): idx + 1 for idx, row in enumerate(records) if row}

        for key, val in updates.items():
            str_val = str(val)
            if key in key_to_row:
                ws.update_cell(key_to_row[key], 2, str_val)
            else:
                ws.append_row([key, str_val], value_input_option="USER_ENTERED")

    def get_table_df(self, tab_name: str) -> pd.DataFrame:
        """Load any tab into a pandas DataFrame."""
        records = self._ws(tab_name).get_all_records()
        if not records:
            headers = self._ws(tab_name).row_values(1)
            return pd.DataFrame(columns=headers)
        return pd.DataFrame(records)

    def upsert_rows(self, tab_name: str, key_col: str, rows: List[Dict[str, Any]]) -> int:
        """
        Upsert a list of row dicts into tab_name keyed by `key_col`.
        Updates matching existing rows in place and batch-appends new rows.
        """
        if not rows:
            return 0

        ws = self._ws(tab_name)
        all_values = ws.get_all_values()
        if not all_values:
            raise ValueError(f"Tab '{tab_name}' is missing header row.")

        headers = all_values[0]
        if key_col not in headers:
            raise ValueError(f"Key column '{key_col}' not found in '{tab_name}' headers: {headers}")

        key_idx = headers.index(key_col)
        existing_key_to_row_num = {}
        for row_num, row_vals in enumerate(all_values[1:], start=2):
            if len(row_vals) > key_idx and str(row_vals[key_idx]).strip():
                existing_key_to_row_num[str(row_vals[key_idx]).strip()] = row_num

        new_rows_to_append = []
        batch_updates = []

        for item in rows:
            row_key = str(item.get(key_col, "")).strip()
            if not row_key:
                continue

            ordered_row = [item.get(col, "") for col in headers]

            if row_key in existing_key_to_row_num:
                r_num = existing_key_to_row_num[row_key]
                end_col_letter = self._col_letter(len(headers))
                batch_updates.append({
                    "range": f"A{r_num}:{end_col_letter}{r_num}",
                    "values": [ordered_row],
                })
            else:
                new_rows_to_append.append(ordered_row)

        if batch_updates:
            ws.batch_update(batch_updates, value_input_option="USER_ENTERED")

        if new_rows_to_append:
            ws.append_rows(new_rows_to_append, value_input_option="USER_ENTERED")

        return len(batch_updates) + len(new_rows_to_append)

    @staticmethod
    def _col_letter(n: int) -> str:
        """Convert 1-based column index to Excel/Sheets column letter (e.g., 20 -> T)."""
        result = ""
        while n > 0:
            n, remainder = divmod(n - 1, 26)
            result = chr(65 + remainder) + result
        return result

    def stamp_last_updated(self) -> None:
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.update_config({"LAST_UPDATED": now_str})