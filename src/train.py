"""Train LightGBM quantile models (P10/P50/P90) with walk-forward CV.

Compares:
  1. naive_d1:        D-1 same hour DA LMP
  2. naive_d7:        D-7 same hour DA LMP
  3. lgbm_direct:     LightGBM quantile models predicting total DA LMP directly
  4. lgbm_components: Separate LightGBM quantile models for MEC (Energy),
                      MCC (Congestion), and MLC (Loss), summed to total LMP

Uses expanding-window walk-forward validation (initial train = 180 days,
step/test = 30 days) — never random k-fold. Also refits final models on all
available rows and saves them to `models/` for Phase 4 daily forecasting.

Usage:
  python src/train.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from joblib import Parallel, delayed
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from features import get_feature_columns

try:
    import lightgbm as lgb  # type: ignore[import-not-found]
    HAS_LGBM = True
except (ImportError, OSError):
    lgb = None
    HAS_LGBM = False

FEATURES_PATH = Path("data/processed/features_hourly.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

QUANTILES = (0.10, 0.50, 0.90)
COMPONENTS = ("da_energy", "da_congestion", "da_loss")
SPIKE_THRESHOLD = 100.0

LGBM_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

HGB_PARAMS = dict(
    max_iter=350,
    learning_rate=0.05,
    max_leaf_nodes=31,
    min_samples_leaf=40,
    l2_regularization=5.0,
    max_features=0.8,
    random_state=42,
)

logger = logging.getLogger(__name__)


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


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def _evaluate_predictions(
    y_true: pd.Series,
    p50: pd.Series,
    p10: pd.Series | None = None,
    p90: pd.Series | None = None,
) -> dict[str, float | int | None]:
    yt = y_true.to_numpy(dtype=float)
    yp = p50.to_numpy(dtype=float)
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    pb50 = _pinball_loss(yt, yp, 0.50)

    neg_mask = yt < 0.0
    neg_cnt = int(neg_mask.sum())
    neg_rec = float(np.sum((yp < 0.0) & neg_mask) / neg_cnt) if neg_cnt > 0 else None

    spk_mask = yt > SPIKE_THRESHOLD
    spk_cnt = int(spk_mask.sum())
    spk_rec = float(np.sum((yp > SPIKE_THRESHOLD) & spk_mask) / spk_cnt) if spk_cnt > 0 else None

    out: dict[str, float | int | None] = {
        "n": int(len(yt)),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "pinball_p50": round(pb50, 3),
        "neg_count": neg_cnt,
        "neg_recall": round(neg_rec, 3) if neg_rec is not None else None,
        "spike_count": spk_cnt,
        "spike_recall": round(spk_rec, 3) if spk_rec is not None else None,
    }

    if p10 is not None and p90 is not None:
        lo = p10.to_numpy(dtype=float)
        hi = p90.to_numpy(dtype=float)
        out["pinball_p10"] = round(_pinball_loss(yt, lo, 0.10), 3)
        out["pinball_p90"] = round(_pinball_loss(yt, hi, 0.90), 3)
        out["pinball_avg"] = round(float(np.mean([out["pinball_p10"], out["pinball_p50"], out["pinball_p90"]])), 3)
        out["coverage_80"] = round(float(np.mean((yt >= lo) & (yt <= hi))), 3)
        out["avg_width"] = round(float(np.mean(hi - lo)), 2)
    return out


def _resolve_engine(engine: str) -> str:
    if engine == "auto":
        if HAS_LGBM:
            return "lgbm"
        logger.warning("LightGBM unavailable (missing libomp.dylib on macOS); falling back to sklearn HistGradientBoostingRegressor.")
        return "hgb"
    if engine == "lgbm" and not HAS_LGBM:
        raise RuntimeError("LightGBM requested but unavailable (install libomp via Homebrew: brew install libomp).")
    return engine


def _fit_quantile_model(X_train: pd.DataFrame, y_train: pd.Series, alpha: float, engine: str):
    if engine == "lgbm":
        model = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **LGBM_PARAMS)
    else:
        model = HistGradientBoostingRegressor(loss="quantile", quantile=alpha, **HGB_PARAMS)
    model.fit(X_train, y_train)
    return model


def _build_walk_forward_folds(
    unique_dates: list,
    initial_train_days: int = 180,
    test_days: int = 30,
) -> list[tuple[list, list]]:
    folds: list[tuple[list, list]] = []
    idx = initial_train_days
    while idx < len(unique_dates):
        train_d = unique_dates[:idx]
        test_d = unique_dates[idx : idx + test_days]
        if len(test_d) < 5:
            break
        folds.append((train_d, test_d))
        idx += test_days
    return folds


def _make_diagnostic_plot(
    oof: pd.DataFrame,
    metrics: dict,
    importances: pd.Series,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), gridspec_kw={"height_ratios": [1.0, 1.2, 1.1]})

    # 1. Seasonal MAE comparison
    seasons = ["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Fall (SON)"]
    model_names = ["naive_d1", "lgbm_direct", "lgbm_components"]
    labels = ["Naive D-1", "LGBM Direct", "LGBM Components"]
    x = np.arange(len(seasons))
    w = 0.25
    ax = axes[0]
    for i, (m_name, lbl) in enumerate(zip(model_names, labels)):
        vals = [metrics["by_season"][m_name].get(s, {}).get("mae", np.nan) for s in seasons]
        ax.bar(x + (i - 1) * w, vals, width=w, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(seasons)
    ax.set_ylabel("MAE ($/MWh)")
    ax.set_title("Walk-Forward Out-of-Sample MAE by Season (MINN.HUB DA LMP)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 2. Sample 7-day window (last 168 OOF hours)
    sample = oof.tail(168).copy()
    ct_time = sample["interval_start"].dt.tz_convert("America/Chicago")
    ax = axes[1]
    ax.fill_between(
        ct_time,
        sample["direct_p10"],
        sample["direct_p90"],
        alpha=0.25,
        label="Direct P10–P90",
    )
    ax.plot(ct_time, sample["da_lmp"], linewidth=1.6, label="Actual DA LMP", color="black")
    ax.plot(ct_time, sample["direct_p50"], linewidth=1.3, linestyle="--", label="Direct P50")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_ylabel("LMP ($/MWh)")
    ax.set_title("Sample 7-Day Out-of-Sample Forecast vs. Actual (America/Chicago)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    # 3. Top 15 feature importances (direct P50, final model)
    top = importances.sort_values(ascending=True).tail(15)
    ax = axes[2]
    ax.barh(top.index, top.values)
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top 15 Features — Direct P50 ({metrics['engine'].upper()} Final Model)")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _run_one_fold(
    f_idx: int,
    df: pd.DataFrame,
    feat_cols: list[str],
    train_d: list,
    test_d: list,
    engine: str,
) -> tuple[int, pd.DataFrame, str]:
    tr_mask = df["operating_date"].isin(train_d)
    te_mask = df["operating_date"].isin(test_d)

    X_tr, X_te = df.loc[tr_mask, feat_cols], df.loc[te_mask, feat_cols]
    y_tr = df.loc[tr_mask, "da_lmp"]
    lag24_tr = df.loc[tr_mask, "da_lmp_lag_24h"]
    lag24_te = df.loc[te_mask, "da_lmp_lag_24h"].to_numpy(dtype=float)

    fold_out = df.loc[
        te_mask,
        [
            "interval_start",
            "operating_date",
            "month",
            "is_peak_hour",
            "da_lmp",
            "da_energy",
            "da_congestion",
            "da_loss",
            "da_lmp_lag_24h",
            "da_lmp_lag_168h",
        ],
    ].copy()
    fold_out["fold"] = f_idx

    # 1. Direct total LMP quantile models
    raw_direct = {}
    for q in QUANTILES:
        q_lbl = f"p{int(q * 100)}"
        m = _fit_quantile_model(X_tr, y_tr, q, engine)
        raw_direct[q_lbl] = m.predict(X_te)
    arr = np.sort(np.column_stack([raw_direct["p10"], raw_direct["p50"], raw_direct["p90"]]), axis=1)
    fold_out["direct_p10"], fold_out["direct_p50"], fold_out["direct_p90"] = arr[:, 0], arr[:, 1], arr[:, 2]

    # 2. Direct residual (predict delta vs D-1 same hour so trees extrapolate in spikes/negatives)
    y_tr_res = y_tr - lag24_tr
    raw_dres = {}
    for q in QUANTILES:
        q_lbl = f"p{int(q * 100)}"
        m = _fit_quantile_model(X_tr, y_tr_res, q, engine)
        raw_dres[q_lbl] = lag24_te + m.predict(X_te)
    darr = np.sort(np.column_stack([raw_dres["p10"], raw_dres["p50"], raw_dres["p90"]]), axis=1)
    fold_out["direct_resid_p10"], fold_out["direct_resid_p50"], fold_out["direct_resid_p90"] = darr[:, 0], darr[:, 1], darr[:, 2]

    # 3. Separate MEC + MCC + MLC quantile models summed
    comp_sum = {f"p{int(q * 100)}": np.zeros(len(X_te), dtype=float) for q in QUANTILES}
    # 4. Separate residual MEC + MCC + MLC quantile models summed
    comp_res_sum = {f"p{int(q * 100)}": np.zeros(len(X_te), dtype=float) for q in QUANTILES}

    for comp in COMPONENTS:
        yc_tr = df.loc[tr_mask, comp]
        comp_lag_col = f"{comp}_lag_24h"
        clag_tr = df.loc[tr_mask, comp_lag_col]
        clag_te = df.loc[te_mask, comp_lag_col].to_numpy(dtype=float)
        yc_tr_res = yc_tr - clag_tr

        for q in QUANTILES:
            q_lbl = f"p{int(q * 100)}"
            mc = _fit_quantile_model(X_tr, yc_tr, q, engine)
            pred = mc.predict(X_te)
            fold_out[f"{comp}_{q_lbl}"] = pred
            comp_sum[q_lbl] += pred

            mcr = _fit_quantile_model(X_tr, yc_tr_res, q, engine)
            pred_r = clag_te + mcr.predict(X_te)
            fold_out[f"{comp}_resid_{q_lbl}"] = pred_r
            comp_res_sum[q_lbl] += pred_r

    carr = np.sort(np.column_stack([comp_sum["p10"], comp_sum["p50"], comp_sum["p90"]]), axis=1)
    fold_out["comp_p10"], fold_out["comp_p50"], fold_out["comp_p90"] = carr[:, 0], carr[:, 1], carr[:, 2]

    crarr = np.sort(np.column_stack([comp_res_sum["p10"], comp_res_sum["p50"], comp_res_sum["p90"]]), axis=1)
    fold_out["comp_resid_p10"], fold_out["comp_resid_p50"], fold_out["comp_resid_p90"] = crarr[:, 0], crarr[:, 1], crarr[:, 2]

    fold_mae_n = float(np.mean(np.abs(fold_out["da_lmp"] - fold_out["da_lmp_lag_24h"])))
    fold_mae_c = float(np.mean(np.abs(fold_out["da_lmp"] - fold_out["comp_p50"])))
    fold_mae_cr = float(np.mean(np.abs(fold_out["da_lmp"] - fold_out["comp_resid_p50"])))
    msg = (
        f"Fold {f_idx:2d} ({test_d[0]} -> {test_d[-1]}, n={len(fold_out)}) | "
        f"MAE: naive=${fold_mae_n:.2f} | comp=${fold_mae_c:.2f} | comp_resid=${fold_mae_cr:.2f}"
    )
    return f_idx, fold_out, msg


def train_and_evaluate(
    features_path: Path = FEATURES_PATH,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    initial_train_days: int = 180,
    test_days: int = 30,
    engine: str = "auto",
    n_jobs: int = -1,
) -> dict:
    engine = _resolve_engine(engine)
    df = pd.read_parquet(features_path)
    df = df.sort_values("interval_start").reset_index(drop=True)
    # Require lags (first 7 days) + MTLF (first day)
    df = df.dropna(subset=["da_lmp", "da_lmp_lag_168h", "lf_lrz1_mtlf"]).reset_index(drop=True)

    feat_cols = get_feature_columns(df)
    unique_dates = sorted(df["operating_date"].unique())
    folds = _build_walk_forward_folds(unique_dates, initial_train_days, test_days)
    logger.info(
        "Engine: %s | Dataset: %d rows (%d operating days), %d features, %d folds (n_jobs=%d)",
        engine,
        len(df),
        len(unique_dates),
        len(feat_cols),
        len(folds),
        n_jobs,
    )

    fold_results = Parallel(n_jobs=n_jobs)(
        delayed(_run_one_fold)(f_idx, df, feat_cols, train_d, test_d, engine)
        for f_idx, (train_d, test_d) in enumerate(folds, start=1)
    )
    fold_results.sort(key=lambda x: x[0])
    for _, _, msg in fold_results:
        logger.info("%s", msg)
    oof_frames = [x[1] for x in fold_results]

    oof = pd.concat(oof_frames, ignore_index=True)
    oof["season"] = _season(oof["month"])
    oof["period"] = np.where(oof["is_peak_hour"] == 1, "Peak", "Off-Peak")

    reports_dir.mkdir(parents=True, exist_ok=True)
    oof_path = reports_dir / "oof_predictions.parquet"
    oof.to_parquet(oof_path, index=False)

    specs = {
        "naive_d1": ("da_lmp_lag_24h", None, None),
        "naive_d7": ("da_lmp_lag_168h", None, None),
        "lgbm_direct": ("direct_p50", "direct_p10", "direct_p90"),
        "direct_resid": ("direct_resid_p50", "direct_resid_p10", "direct_resid_p90"),
        "lgbm_components": ("comp_p50", "comp_p10", "comp_p90"),
        "comp_resid": ("comp_resid_p50", "comp_resid_p10", "comp_resid_p90"),
    }

    metrics: dict = {
        "engine": engine,
        "oof_rows": int(len(oof)),
        "folds": len(folds),
        "initial_train_days": initial_train_days,
        "test_days": test_days,
        "start_utc": str(oof["interval_start"].min()),
        "end_utc": str(oof["interval_start"].max()),
        "spike_threshold": SPIKE_THRESHOLD,
        "overall": {},
        "by_period": {},
        "by_season": {},
    }

    for name, (p50_c, p10_c, p90_c) in specs.items():
        metrics["overall"][name] = _evaluate_predictions(
            oof["da_lmp"],
            oof[p50_c],
            oof[p10_c] if p10_c else None,
            oof[p90_c] if p90_c else None,
        )
        metrics["by_period"][name] = {
            k: _evaluate_predictions(
                grp["da_lmp"],
                grp[p50_c],
                grp[p10_c] if p10_c else None,
                grp[p90_c] if p90_c else None,
            )
            for k, grp in oof.groupby("period")
        }
        metrics["by_season"][name] = {
            k: _evaluate_predictions(
                grp["da_lmp"],
                grp[p50_c],
                grp[p10_c] if p10_c else None,
                grp[p90_c] if p90_c else None,
            )
            for k, grp in oof.groupby("season")
        }

    metrics_path = reports_dir / "model_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    # Fit final models on all available data for Phase 4 daily runner
    models_dir.mkdir(parents=True, exist_ok=True)
    X_all = df[feat_cols]
    y_all = df["da_lmp"]
    importances: pd.Series | None = None
    for q in QUANTILES:
        q_lbl = f"p{int(q * 100)}"
        m = _fit_quantile_model(X_all, y_all, q, engine)
        joblib.dump(m, models_dir / f"model_direct_{q_lbl}.joblib")
        if q_lbl == "p50":
            if engine == "lgbm":
                importances = pd.Series(m.feature_importances_, index=feat_cols)
            else:
                sample_idx = X_all.tail(1500)
                perm = permutation_importance(
                    m,
                    sample_idx,
                    y_all.tail(1500),
                    n_repeats=3,
                    random_state=42,
                    scoring="neg_mean_absolute_error",
                )
                importances = pd.Series(perm.importances_mean, index=feat_cols)

    for comp in COMPONENTS:
        yc_all = df[comp]
        yc_all_res = yc_all - df[f"{comp}_lag_24h"]
        for q in QUANTILES:
            q_lbl = f"p{int(q * 100)}"
            mc = _fit_quantile_model(X_all, yc_all, q, engine)
            joblib.dump(mc, models_dir / f"model_{comp}_{q_lbl}.joblib")
            mcr = _fit_quantile_model(X_all, yc_all_res, q, engine)
            joblib.dump(mcr, models_dir / f"model_{comp}_resid_{q_lbl}.joblib")

    y_all_res = y_all - df["da_lmp_lag_24h"]
    for q in QUANTILES:
        q_lbl = f"p{int(q * 100)}"
        mr = _fit_quantile_model(X_all, y_all_res, q, engine)
        joblib.dump(mr, models_dir / f"model_direct_resid_{q_lbl}.joblib")

    (models_dir / "feature_cols.json").write_text(json.dumps(feat_cols, indent=2) + "\n")
    (models_dir / "model_meta.json").write_text(json.dumps({"engine": engine, "quantiles": list(QUANTILES), "components": list(COMPONENTS)}, indent=2) + "\n")

    # Save diagnostic plot
    if importances is not None:
        plot_path = reports_dir / "phase3_diagnostics.png"
        _make_diagnostic_plot(oof, metrics, importances, plot_path)
        logger.info("Saved diagnostic plot -> %s", plot_path)

    # Pretty console summary
    print(f"\nWalk-Forward OOF Summary ({len(oof):,} rows, {len(folds)} folds: {metrics['start_utc']} -> {metrics['end_utc']})")
    print(f"  {'Model':<17} {'MAE':>7} {'RMSE':>7} {'PB10':>6} {'PB50':>6} {'PB90':>6} {'Cov80':>7} {'NegRec':>7} {'SpkRec':>7}")
    for name in specs:
        m = metrics["overall"][name]
        pb10 = f"{m['pinball_p10']:.2f}" if "pinball_p10" in m else "   n/a"
        pb90 = f"{m['pinball_p90']:.2f}" if "pinball_p90" in m else "   n/a"
        cov = f"{m['coverage_80']:.3f}" if "coverage_80" in m else "   n/a"
        nr = f"{m['neg_recall']:.3f}" if m["neg_recall"] is not None else "   n/a"
        sr = f"{m['spike_recall']:.3f}" if m["spike_recall"] is not None else "   n/a"
        print(f"  {name:<17} {m['mae']:>7.2f} {m['rmse']:>7.2f} {pb10:>6} {m['pinball_p50']:>6.2f} {pb90:>6} {cov:>7} {nr:>7} {sr:>7}")

    print("\nBY SEASON (MAE $/MWh):")
    print(f"  {'Season':<14} {'Naive D-1':>10} {'Direct':>10} {'DirResid':>10} {'Comp':>10} {'CompResid':>10}")
    for s in ("Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Fall (SON)"):
        nd = metrics["by_season"]["naive_d1"].get(s, {}).get("mae", float("nan"))
        ld = metrics["by_season"]["lgbm_direct"].get(s, {}).get("mae", float("nan"))
        ldr = metrics["by_season"]["direct_resid"].get(s, {}).get("mae", float("nan"))
        lc = metrics["by_season"]["lgbm_components"].get(s, {}).get("mae", float("nan"))
        lcr = metrics["by_season"]["comp_resid"].get(s, {}).get("mae", float("nan"))
        print(f"  {s:<14} {nd:>10.2f} {ld:>10.2f} {ldr:>10.2f} {lc:>10.2f} {lcr:>10.2f}")

    print("\nBY PERIOD (MAE $/MWh):")
    print(f"  {'Period':<14} {'Naive D-1':>10} {'Direct':>10} {'DirResid':>10} {'Comp':>10} {'CompResid':>10}")
    for p in ("Peak", "Off-Peak"):
        nd = metrics["by_period"]["naive_d1"][p]["mae"]
        ld = metrics["by_period"]["lgbm_direct"][p]["mae"]
        ldr = metrics["by_period"]["direct_resid"][p]["mae"]
        lc = metrics["by_period"]["lgbm_components"][p]["mae"]
        lcr = metrics["by_period"]["comp_resid"][p]["mae"]
        print(f"  {p:<14} {nd:>10.2f} {ld:>10.2f} {ldr:>10.2f} {lc:>10.2f} {lcr:>10.2f}")

    print(f"\nSaved OOF -> {oof_path}")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved models -> {models_dir}/")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGBM quantile models with walk-forward CV.")
    parser.add_argument("--features-path", type=Path, default=FEATURES_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--initial-train-days", type=int, default=180)
    parser.add_argument("--test-days", type=int, default=30)
    parser.add_argument("--engine", choices=("auto", "lgbm", "hgb"), default="auto")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel worker count across walk-forward folds.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    train_and_evaluate(
        args.features_path,
        args.models_dir,
        args.reports_dir,
        args.initial_train_days,
        args.test_days,
        args.engine,
        args.n_jobs,
    )


if __name__ == "__main__":
    main()
