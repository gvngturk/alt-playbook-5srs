from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Any

import pandas as pd


def export_bundle_to_excel(bundle: Dict[str, List[Dict[str, Any]]], output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        for sheet_name, rows in bundle.items():
            df = pd.DataFrame(rows)
            if df.empty:
                df = pd.DataFrame(columns=['empty'])
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
    return output
