"""Evaluate naive Day-Ahead LMP baselines (D-1 same hour, D-7 same hour).

Metrics:
  - MAE ($/MWh)
  - RMSE ($/MWh)
  - Pinball loss at q=0.50 ($/MWh, equals 0.5 * MAE)
  - Negative-price recall (actual < $0 and predicted < $0)
  - Spike recall (actual > $100 and predicted > $100)

Breakdowns:
  - Overall
  - Peak vs. Off-Peak hours
  - Meteorological season (DJF, MAM, JJA, SON)

Usage:
  python src/baselines.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES_PATH = Path("data/processed/features_hourly.parquet")
REPORTS_DIR = Path("reports")
SPIKE_THRESHOLD = 100.0


def _season(month: pd.Series) -> pd.Series:
    return month.map(
        {
            12: "Winter (DJF)",
            1: "Winter (DJF)",
            2: "Winter (DJF)",
            3: "Spring (MAM)",
            4: "Spring (MAM)",
            5: "Spring (MAM)",
            6: "Summer (JJA)",
            7: "Summer (JJA)",
            8: "Summer (JJA)",
            9: "Fall (SON)",
            10: "Fall (SON)",
            11: "Fall (SON)",
        }
    )


def _compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float | int | None]:
    err = y_true - y_pred
    abs_err = err.abs()
    mae = float(abs_err.mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    pinball_50 = float(0.5 * mae)

    neg_actual = y_true < 0.0
    neg_count = int(neg_actual.sum())
    neg_recall = float(((y_pred < 0.0) & neg_actual).sum() / neg_count) if neg_count > 0 else None

    spike_actual = y_true > SPIKE_THRESHOLD
    spike_count = int(spike_actual.sum())
    spike_recall = float(((y_pred > SPIKE_THRESHOLD) & spike_actual).sum() / spike_count) if spike_count > 0 else None

    return {
        "n": int(len(y_true)),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "pinball_p50": round(pinball_50, 3),
        "neg_count": neg_count,
        "neg_recall": round(neg_recall, 3) if neg_recall is not None else None,
        "spike_count": spike_count,
        "spike_recall": round(spike_recall, 3) if spike_recall is not None else None,
    }


def evaluate_baselines(features_path: Path = FEATURES_PATH, out_dir: Path = REPORTS_DIR) -> dict:
    df = pd.read_parquet(features_path)
    eval_df = df.dropna(subset=["da_lmp", "da_lmp_lag_24h", "da_lmp_lag_168h"]).copy()
    eval_df["season"] = _season(eval_df["month"])
    eval_df["period"] = np.where(eval_df["is_peak_hour"] == 1, "Peak", "Off-Peak")

    models = {
        "naive_d1": "da_lmp_lag_24h",
        "naive_d7": "da_lmp_lag_168h",
    }

    results: dict = {
        "eval_rows": int(len(eval_df)),
        "start_utc": str(eval_df["interval_start"].min()),
        "end_utc": str(eval_df["interval_start"].max()),
        "spike_threshold": SPIKE_THRESHOLD,
        "overall": {},
        "by_period": {},
        "by_season": {},
    }

    for name, pred_col in models.items():
        results["overall"][name] = _compute_metrics(eval_df["da_lmp"], eval_df[pred_col])
        results["by_period"][name] = {
            k: _compute_metrics(grp["da_lmp"], grp[pred_col])
            for k, grp in eval_df.groupby("period")
        }
        results["by_season"][name] = {
            k: _compute_metrics(grp["da_lmp"], grp[pred_col])
            for k, grp in eval_df.groupby("season")
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "baseline_metrics.json"
    out_file.write_text(json.dumps(results, indent=2) + "\n")

    print(f"Evaluated {len(eval_df):,} hourly rows ({results['start_utc']} -> {results['end_utc']})\n")
    print("OVERALL:")
    print(f"  {'Model':<12} {'MAE':>8} {'RMSE':>8} {'Pinball50':>10} {'NegRec':>8} {'SpikeRec':>9}")
    for name in models:
        m = results["overall"][name]
        nr = f"{m['neg_recall']:.3f}" if m["neg_recall"] is not None else "n/a"
        sr = f"{m['spike_recall']:.3f}" if m["spike_recall"] is not None else "n/a"
        print(f"  {name:<12} {m['mae']:>8.2f} {m['rmse']:>8.2f} {m['pinball_p50']:>10.2f} {nr:>8} {sr:>9}")

    print("\nBY PERIOD:")
    for name in models:
        print(f"  [{name}]")
        for period in ("Peak", "Off-Peak"):
            m = results["by_period"][name][period]
            print(f"    {period:<10} n={m['n']:>5}  MAE=${m['mae']:>6.2f}  RMSE=${m['rmse']:>6.2f}")

    print("\nBY SEASON:")
    for name in models:
        print(f"  [{name}]")
        for s in ("Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Fall (SON)"):
            if s in results["by_season"][name]:
                m = results["by_season"][name][s]
                print(f"    {s:<14} n={m['n']:>5}  MAE=${m['mae']:>6.2f}  RMSE=${m['rmse']:>6.2f}")

    print(f"\nSaved metrics -> {out_file}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate naive D-1 and D-7 baselines.")
    parser.add_argument("--features-path", type=Path, default=FEATURES_PATH)
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    evaluate_baselines(args.features_path, args.out_dir)


if __name__ == "__main__":
    main()
