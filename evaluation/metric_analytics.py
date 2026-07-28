from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def get_latest_dir(output_folder: str, technique_type: str) -> Path:
    root = Path(output_folder) / "details" / technique_type

    if not root.exists():
        raise FileNotFoundError(f"Not found: {root}")

    dirs = [p for p in root.iterdir() if p.is_dir()]
    if not dirs:
        raise FileNotFoundError(f"No subdirs in: {root}")

    return sorted(dirs, key=lambda p: p.name)[-1]


def load_details_df(output_folder: str, technique_type: str) -> pd.DataFrame:
    latest_dir = get_latest_dir(output_folder, technique_type)

    files = sorted(latest_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet in: {latest_dir}")

    return pd.read_parquet(files[-1])


def _cat(doc: Any) -> str | None:
    if not isinstance(doc, dict):
        return None

    spec = doc.get("specific")
    if isinstance(spec, dict) and spec.get("category") is not None:
        return str(spec["category"])

    if doc.get("category") is not None:
        return str(doc["category"])

    return None


def _score(metric: Any, key: str = "llm-judge-accuracy") -> float | None:
    if isinstance(metric, dict):
        v = metric.get(key)
        if v is None:
            return None
        try:
            return float(v)
        except Exception:
            return None
    return None


def build_cat_stats(
    df: pd.DataFrame,
    doc_col: str = "doc",
    metric_col: str = "metric",
    judge_key: str = "llm-judge-accuracy",
) -> pd.DataFrame:
    work = df.copy()

    work["category"] = work[doc_col].apply(_cat)
    work["score"] = work[metric_col].apply(lambda x: _score(x, judge_key))

    work = work.dropna(subset=["category", "score"])

    avg_col = f"avg_{judge_key}"

    stats = (
        work.groupby("category", as_index=False)
        .agg(
            n=("category", "size"),
            **{avg_col: ("score", "mean")},
        )
        .sort_values(["n", avg_col], ascending=[False, False])
        .reset_index(drop=True)
    )

    return stats


def calc_averages(
    stats: pd.DataFrame,
    score_col: str = "avg_llm-judge-accuracy",
    weight_col: str = "n",
) -> tuple[float, float]:
    if stats.empty:
        print("No data")
        return 0.0, 0.0

    if score_col not in stats.columns:
        raise ValueError(f"Column '{score_col}' not found in DataFrame")

    if weight_col not in stats.columns:
        raise ValueError(
            f"Column '{weight_col}' not found in DataFrame. Available columns: {list(stats.columns)}"
        )

    values = stats[score_col]
    weights = stats[weight_col]

    total_weight = weights.sum()
    weighted_avg = (values * weights).sum() / total_weight if total_weight else 0.0
    macro_avg = values.mean()

    return float(weighted_avg), float(macro_avg)


def append_summary_rows(
    stats: pd.DataFrame,
    score_col: str = "avg_llm-judge-accuracy",
    weight_col: str = "n",
) -> pd.DataFrame:
    if stats.empty:
        return stats.copy()

    weighted_avg, macro_avg = calc_averages(
        stats=stats,
        score_col=score_col,
        weight_col=weight_col,
    )

    total_n = int(stats[weight_col].sum())

    summary_rows = pd.DataFrame(
        [
            {
                "category": "TOTAL",
                weight_col: total_n,
                score_col: None,
            },
            {
                "category": "WEIGHTED_AVG",
                weight_col: None,
                score_col: weighted_avg,
            },
            {
                "category": "MACRO_AVG",
                weight_col: None,
                score_col: macro_avg,
            },
        ]
    )

    return pd.concat([stats, summary_rows], ignore_index=True)


def save_cat_json(
    stats: pd.DataFrame,
    output_folder: str,
    technique_type: str,
    filename: str = "category_avg_score.json",
    round_digits: int = 8,
) -> Path:
    latest_dir = get_latest_dir(output_folder, technique_type)

    score_cols = [c for c in stats.columns if c.startswith("avg_")]
    if not score_cols:
        raise ValueError(f"No avg_* column found in stats. Columns: {list(stats.columns)}")

    score_col = score_cols[0]

    normal_rows = stats[~stats["category"].isin(["TOTAL", "WEIGHTED_AVG", "MACRO_AVG"])].copy()

    total_n = int(normal_rows["n"].sum()) if not normal_rows.empty else 0
    weighted_avg, macro_avg = calc_averages(
        normal_rows,
        score_col=score_col,
        weight_col="n",
    )

    rows = []
    for _, row in normal_rows.iterrows():
        n_val = row["n"]
        score_val = row[score_col]

        rows.append(
            {
                "category": str(row["category"]),
                "n": int(n_val),
                score_col: round(float(score_val), round_digits),
            }
        )

    data = {
        "summary": {
            "total_n": total_n,
            "weighted_avg": round(float(weighted_avg), round_digits),
            "macro_avg": round(float(macro_avg), round_digits),
        },
        "rows": rows,
    }

    out_path = latest_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return out_path