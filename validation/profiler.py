"""
profiler.py — Data profiling: nulls, statistics, outlier detection, HTML report.
"""

from typing import Optional
import numpy as np
import pandas as pd


def profile_dataframe(df: pd.DataFrame, name: str) -> dict:
    """
    Generate a comprehensive profile of a DataFrame.
    Returns a dict with shape, dtypes, null stats, duplicates, numeric/categorical stats.
    """
    n_rows, n_cols = df.shape
    null_counts = df.isnull().sum().to_dict()
    null_pct = {col: round(cnt / n_rows * 100, 2) for col, cnt in null_counts.items()}
    duplicate_count = int(df.duplicated().sum())

    # Numeric stats
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_stats = {}
    for col in numeric_cols:
        s = df[col].dropna()
        numeric_stats[col] = {
            "mean": round(float(s.mean()), 4) if len(s) else None,
            "median": round(float(s.median()), 4) if len(s) else None,
            "std": round(float(s.std()), 4) if len(s) else None,
            "min": round(float(s.min()), 4) if len(s) else None,
            "max": round(float(s.max()), 4) if len(s) else None,
            "q25": round(float(s.quantile(0.25)), 4) if len(s) else None,
            "q75": round(float(s.quantile(0.75)), 4) if len(s) else None,
        }

    # Categorical stats
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    categorical_stats = {}
    for col in cat_cols:
        s = df[col].dropna()
        vc = s.value_counts()
        categorical_stats[col] = {
            "unique_count": int(s.nunique()),
            "top_value": str(vc.index[0]) if len(vc) else None,
            "top_freq": int(vc.iloc[0]) if len(vc) else None,
            "top_5": {str(k): int(v) for k, v in vc.head(5).items()},
        }

    memory_mb = round(df.memory_usage(deep=True).sum() / 1024 / 1024, 3)

    return {
        "name": name,
        "rows": n_rows,
        "cols": n_cols,
        "columns": list(df.columns),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "null_counts": null_counts,
        "null_pct": null_pct,
        "duplicate_count": duplicate_count,
        "duplicate_pct": round(duplicate_count / n_rows * 100, 2),
        "numeric_stats": numeric_stats,
        "categorical_stats": categorical_stats,
        "memory_usage_mb": memory_mb,
    }


def detect_outliers_iqr(df: pd.DataFrame, column: str) -> dict:
    """
    Detect outliers using the IQR method for a numeric column.
    Returns bounds and outlier count/percentage.
    """
    s = df[column].dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = s[(s < lower) | (s > upper)]
    return {
        "column": column,
        "q1": round(float(q1), 4),
        "q3": round(float(q3), 4),
        "iqr": round(float(iqr), 4),
        "lower_bound": round(float(lower), 4),
        "upper_bound": round(float(upper), 4),
        "outlier_count": int(len(outliers)),
        "outlier_pct": round(len(outliers) / len(s) * 100, 2) if len(s) else 0.0,
    }


def generate_profile_report(profiles: list) -> str:
    """
    Generate an HTML report from a list of profile dicts.
    Returns HTML string with inline CSS.
    """
    css = """
    <style>
      body { font-family: Arial, sans-serif; margin: 20px; background: #f8f9fa; }
      h1 { color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }
      h2 { color: #2980b9; margin-top: 30px; }
      h3 { color: #7f8c8d; }
      table { border-collapse: collapse; width: 100%; margin-bottom: 20px; background: white; }
      th { background: #3498db; color: white; padding: 8px 12px; text-align: left; }
      td { padding: 6px 12px; border-bottom: 1px solid #dee2e6; }
      tr:nth-child(even) { background: #f2f2f2; }
      .badge-ok { background: #27ae60; color: white; padding: 2px 8px; border-radius: 12px; }
      .badge-warn { background: #e67e22; color: white; padding: 2px 8px; border-radius: 12px; }
      .badge-error { background: #e74c3c; color: white; padding: 2px 8px; border-radius: 12px; }
      .section { background: white; padding: 15px; margin-bottom: 20px;
                 border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.1); }
      .stat { display: inline-block; background: #ecf0f1; padding: 6px 12px;
              border-radius: 6px; margin: 4px; font-size: 0.9em; }
    </style>
    """

    html = f"<html><head><meta charset='utf-8'><title>RecoMart Data Quality Report</title>{css}</head><body>"
    html += "<h1>RecoMart — Data Quality Report</h1>"
    html += f"<p>Generated: <strong>{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</strong></p>"

    for profile in profiles:
        name = profile["name"]
        html += f"<div class='section'><h2>{name}</h2>"
        html += f"""
        <div>
          <span class='stat'>Rows: <strong>{profile['rows']:,}</strong></span>
          <span class='stat'>Cols: <strong>{profile['cols']}</strong></span>
          <span class='stat'>Duplicates: <strong>{profile['duplicate_count']:,}
            ({profile['duplicate_pct']}%)</strong></span>
          <span class='stat'>Memory: <strong>{profile['memory_usage_mb']} MB</strong></span>
        </div>
        """

        # Null summary table
        html += "<h3>Null Value Summary</h3><table>"
        html += "<tr><th>Column</th><th>Dtype</th><th>Null Count</th><th>Null %</th><th>Status</th></tr>"
        for col in profile["columns"]:
            null_c = profile["null_counts"].get(col, 0)
            null_p = profile["null_pct"].get(col, 0.0)
            dtype = profile["dtypes"].get(col, "?")
            if null_p == 0:
                badge = "<span class='badge-ok'>OK</span>"
            elif null_p < 5:
                badge = "<span class='badge-warn'>WARN</span>"
            else:
                badge = "<span class='badge-error'>HIGH</span>"
            html += f"<tr><td>{col}</td><td>{dtype}</td><td>{null_c:,}</td><td>{null_p}%</td><td>{badge}</td></tr>"
        html += "</table>"

        # Numeric stats
        if profile["numeric_stats"]:
            html += "<h3>Numeric Column Statistics</h3><table>"
            html += "<tr><th>Column</th><th>Mean</th><th>Median</th><th>Std</th><th>Min</th><th>Max</th></tr>"
            for col, stats in profile["numeric_stats"].items():
                html += (
                    f"<tr><td>{col}</td><td>{stats['mean']}</td><td>{stats['median']}</td>"
                    f"<td>{stats['std']}</td><td>{stats['min']}</td><td>{stats['max']}</td></tr>"
                )
            html += "</table>"

        html += "</div>"

    html += "</body></html>"
    return html
