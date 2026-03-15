"""
lineage.py — LineageTracker: append-only audit trail stored in logs/lineage.json.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional

LINEAGE_PATH = Path("logs/lineage.json")


class LineageTracker:
    """Append-only lineage journal stored as a JSON array."""

    def __init__(self, path: Path = LINEAGE_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: List[dict] = []
        if self.path.exists():
            with open(self.path) as f:
                self._entries = json.load(f)

    def _append(self, entry: dict):
        entry["recorded_at"] = datetime.now().isoformat()
        self._entries.append(entry)
        with open(self.path, "w") as f:
            json.dump(self._entries, f, indent=2)

    def record_ingestion(
        self,
        source: str,
        raw_path: str,
        rows: int,
        checksum: str,
        ingested_at: str,
    ):
        self._append({
            "event": "ingestion",
            "source": source,
            "raw_path": raw_path,
            "rows": rows,
            "checksum_sha256": checksum,
            "ingested_at": ingested_at,
        })

    def record_transformation(
        self,
        stage: str,
        inputs: List[str],
        outputs: List[str],
        operation: str,
        rows_before: int,
        rows_after: int,
    ):
        self._append({
            "event": "transformation",
            "stage": stage,
            "inputs": inputs,
            "outputs": outputs,
            "operation": operation,
            "rows_before": rows_before,
            "rows_after": rows_after,
        })

    def record_feature_computation(
        self,
        feature_group: str,
        input_files: List[str],
        output_path: str,
        version: int,
        row_count: int,
    ):
        self._append({
            "event": "feature_computation",
            "feature_group": feature_group,
            "input_files": input_files,
            "output_path": output_path,
            "version": version,
            "row_count": row_count,
        })

    def record_training(
        self,
        model_type: str,
        feature_version: int,
        train_rows: int,
        metrics: dict,
        model_path: str,
    ):
        self._append({
            "event": "training",
            "model_type": model_type,
            "feature_version": feature_version,
            "train_rows": train_rows,
            "metrics": metrics,
            "model_path": model_path,
        })

    def print_lineage_summary(self):
        print(f"\n=== Lineage Summary ({len(self._entries)} entries) ===")
        for i, entry in enumerate(self._entries, 1):
            event = entry.get("event", "?")
            recorded = entry.get("recorded_at", "?")
            if event == "ingestion":
                detail = f"source={entry.get('source')} rows={entry.get('rows')}"
            elif event == "transformation":
                detail = (
                    f"stage={entry.get('stage')} "
                    f"{entry.get('rows_before')} -> {entry.get('rows_after')} rows"
                )
            elif event == "feature_computation":
                detail = f"group={entry.get('feature_group')} v{entry.get('version')} rows={entry.get('row_count')}"
            elif event == "training":
                detail = f"model={entry.get('model_type')} metrics={entry.get('metrics')}"
            else:
                detail = str(entry)
            print(f"  {i:3}. [{event:22}] {detail}")
            print(f"       recorded_at: {recorded}")
