"""
validate.py — Validation entry point.
Loads latest partitions, profiles + validates, writes HTML report.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from ingestion.ingest_csv import setup_logging
from storage.data_lake import get_latest_partition
from validation.profiler import profile_dataframe, detect_outliers_iqr, generate_profile_report
from validation.validator import validate_dataset

REPORTS_DIR = Path("reports")
LOGS_DIR = Path("logs")


def load_dataset(source: str, data_type: str, fallback_path: str = None) -> pd.DataFrame:
    """Load the latest partition for a source/type, with optional fallback."""
    partition = get_latest_partition(source, data_type)
    if partition:
        csv_files = list(partition.glob("*.csv"))
        if csv_files:
            return pd.read_csv(csv_files[0])

    if fallback_path and Path(fallback_path).exists():
        return pd.read_csv(fallback_path)

    return None


def main():
    setup_logging()
    log = logging.getLogger("ingest_csv")

    # Also write to validation.log
    val_handler = logging.FileHandler(LOGS_DIR / "validation.log")
    val_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    )
    log.addHandler(val_handler)

    log.info("=== RecoMart Data Validation Pipeline ===")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load datasets ────────────────────────────────────────────────────────
    raw_dir = Path("data/raw/synthetic")
    datasets = {
        "users": None,
        "products": None,
        "clickstream": None,
        "purchases": None,
    }

    for name in datasets:
        df = load_dataset("synthetic", name, fallback_path=str(raw_dir / f"{name}.csv"))
        if df is None:
            log.warning(f"Dataset '{name}' not found, skipping.")
        else:
            datasets[name] = df
            log.info(f"Loaded '{name}': {len(df):,} rows")

    # ── Profile + validate ───────────────────────────────────────────────────
    profiles = []
    validation_results = []
    has_critical_violations = False

    for name, df in datasets.items():
        if df is None:
            continue

        log.info(f"Profiling '{name}'...")
        profile = profile_dataframe(df, name)
        profiles.append(profile)

        log.info(f"Validating '{name}'...")
        result = validate_dataset(df, name)
        validation_results.append(result)

        if result["violations"]:
            has_critical_violations = True
            for v in result["violations"]:
                log.warning(f"[{name}] VIOLATION: {v}")

        for w in result["warnings"]:
            log.warning(f"[{name}] WARNING: {w}")

        # Outlier detection for key numeric columns
        outlier_targets = {
            "clickstream": ["duration_seconds"],
            "purchases": ["rating", "unit_price", "total_price"],
            "products": ["price", "avg_rating"],
        }
        for col in outlier_targets.get(name, []):
            if col in df.columns:
                outlier_info = detect_outliers_iqr(df, col)
                if outlier_info["outlier_count"] > 0:
                    log.warning(
                        f"[{name}] OUTLIER ({col}): {outlier_info['outlier_count']} "
                        f"outliers ({outlier_info['outlier_pct']}%) outside "
                        f"[{outlier_info['lower_bound']}, {outlier_info['upper_bound']}]"
                    )

    # ── HTML report ──────────────────────────────────────────────────────────
    html = generate_profile_report(profiles)

    # Append validation summary section
    summary_html = "<div class='section'><h2>Validation Results</h2><table>"
    summary_html += "<tr><th>Dataset</th><th>Rows</th><th>Status</th><th>Violations</th><th>Warnings</th></tr>"
    for r in validation_results:
        status = (
            "<span class='badge-ok'>PASS</span>"
            if r["passed"]
            else "<span class='badge-error'>FAIL</span>"
        )
        vlist = "<br>".join(r["violations"]) or "None"
        wlist = "<br>".join(r["warnings"]) or "None"
        summary_html += (
            f"<tr><td>{r['name']}</td><td>{r['rows']:,}</td><td>{status}</td>"
            f"<td style='font-size:0.8em'>{vlist}</td>"
            f"<td style='font-size:0.8em'>{wlist}</td></tr>"
        )
    summary_html += "</table></div>"

    html = html.replace("</body>", summary_html + "</body>")

    report_path = REPORTS_DIR / "data_quality_report.html"
    with open(report_path, "w") as f:
        f.write(html)

    log.info(f"HTML report saved to {report_path}")

    # ── Save validation JSON ─────────────────────────────────────────────────
    val_json_path = REPORTS_DIR / "validation_results.json"
    with open(val_json_path, "w") as f:
        json.dump(
            {"run_at": datetime.now().isoformat(), "results": validation_results},
            f,
            indent=2,
        )

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n=== Validation Summary ===")
    for r in validation_results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  [{status}] {r['name']}: {r['violation_count']} violations, {r['warning_count']} warnings")

    print(f"\nHTML report: {report_path}")

    if has_critical_violations:
        log.warning("Critical violations found. Pipeline may produce unreliable results.")
        sys.exit(1)
    else:
        log.info("All datasets passed validation.")


if __name__ == "__main__":
    main()
