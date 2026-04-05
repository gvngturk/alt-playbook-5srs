from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


WORKBOOK_NAME = "ALT_Playbook_latest_cleaned_updated.xlsx"


class WorkbookImporter:
    def __init__(self, workbook_path: str | Path) -> None:
        self.workbook_path = Path(workbook_path)
        if not self.workbook_path.exists():
            raise FileNotFoundError(f"Workbook not found: {self.workbook_path}")

    def load_sheets(self) -> Dict[str, pd.DataFrame]:
        xl = pd.ExcelFile(self.workbook_path)
        sheets: Dict[str, pd.DataFrame] = {}
        for sheet_name in xl.sheet_names:
            if sheet_name == "Match_Log":
                sheets[sheet_name] = pd.read_excel(self.workbook_path, sheet_name=sheet_name, header=2)
            elif sheet_name == "LIVE_MODEL":
                sheets[sheet_name] = pd.read_excel(self.workbook_path, sheet_name=sheet_name, header=3)
            elif sheet_name == "Dashboard":
                sheets[sheet_name] = pd.read_excel(self.workbook_path, sheet_name=sheet_name, header=None)
            else:
                sheets[sheet_name] = pd.read_excel(self.workbook_path, sheet_name=sheet_name)
        return sheets

    def load_match_log(self) -> pd.DataFrame:
        df = pd.read_excel(self.workbook_path, sheet_name="Match_Log", header=2)
        df = df.dropna(how="all")
        return df

    def load_live_model(self) -> pd.DataFrame:
        df = pd.read_excel(self.workbook_path, sheet_name="LIVE_MODEL", header=3)
        df = df.dropna(how="all")
        return df

    def dashboard_metrics(self) -> Dict[str, float]:
        match_log = self.load_match_log()
        bet_count = int(match_log["Match ID"].notna().sum())
        wins = int((match_log["Result (W/L/P)"] == "Win").sum())
        losses = int((match_log["Result (W/L/P)"] == "Loss").sum())
        pushes = int((match_log["Result (W/L/P)"] == "Push").sum())
        win_rate = round((wins / bet_count) * 100, 1) if bet_count else 0.0
        total_pl = float(match_log["Profit/Loss (TL)"].fillna(0).sum())
        avg_stake = float(match_log["Stake (TL)"].dropna().mean()) if match_log["Stake (TL)"].notna().any() else 0.0
        return {
            "Total Bets": bet_count,
            "Wins": wins,
            "Losses": losses,
            "Pushes": pushes,
            "Win Rate %": win_rate,
            "Net P/L (TL)": round(total_pl, 2),
            "Avg Stake (TL)": round(avg_stake, 2),
        }
