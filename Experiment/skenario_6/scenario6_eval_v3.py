"""Scenario 6 (Track B): Binary Unsupervised Anomaly & Zero-Day Novelty Detection (Non-PCA, 116 Features).

Evaluates 8 anomaly/novelty detection models across 3 conditions (Train in-sample, ZD, Gabungan)
and 2 threshold modes (Native vs MatchedRate at TARGET_ANOMALY_RATE=0.10).
"""

from __future__ import annotations

import gc
import inspect
import json
import os
import re
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
from pyod.models.copod import COPOD
from pyod.models.ecod import ECOD
from pyod.models.hbos import HBOS
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.svm import OneClassSVM

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

TRAIN_CLEAN_CSV = (
    REPO_ROOT
    / "Dataset"
    / "Preprocessed Dataset"
    / "Clean dataset binary class"
    / "kddcup99_10_percent_clean_binary.csv"
)
CONFIG_FALLBACK_PKL = (
    REPO_ROOT
    / "Preprocessing"
    / "Config Preprocessing"
    / "config_kddcup99_binary_preprocess.pkl"
)
TEST_RAW_LABELED_CSV = (
    REPO_ROOT
    / "Dataset"
    / "Preprocessed Dataset"
    / "True Answer Test Dataset"
    / "corrected_with_columns.csv"
)

CACHE_PKL = SCRIPT_DIR / "scenario6_trained_models_non_pca_v3.pkl"
OUT_DIR = SCRIPT_DIR / "outputs_scenario6_non_pca_v3"

RANDOM_STATE = 42
TARGET_ANOMALY_RATE = 0.10
OCSVM_MAX_SAMPLES: Optional[int] = 20000
DBSCAN_MAX_SAMPLES = 20000
EXPECTED_N_FEATURES = 116

MODEL_ORDER: List[str] = [
    "IsolationForest",
    "LOF_novelty",
    "OneClassSVM_RBF",
    "Nystroem_SGDOneClassSVM",
    "DBSCAN_CoreDist",
    "HBOS",
    "ECOD",
    "COPOD",
]

DEFAULT_MODEL_PARAMS: Dict[str, Dict[str, Any]] = {
    "IsolationForest": {
        "n_estimators": 200,
        "contamination": TARGET_ANOMALY_RATE,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "LOF_novelty": {
        "n_neighbors": 35,
        "contamination": TARGET_ANOMALY_RATE,
        "novelty": True,
        "n_jobs": -1,
    },
    "OneClassSVM_RBF": {
        "kernel": "rbf",
        "gamma": "scale",
        "nu": TARGET_ANOMALY_RATE,
    },
    "Nystroem_SGDOneClassSVM": {
        "nystroem": {
            "kernel": "rbf",
            "n_components": 300,
            "random_state": RANDOM_STATE,
        },
        "sgdoneclasssvm": {
            "nu": TARGET_ANOMALY_RATE,
            "random_state": RANDOM_STATE,
        },
    },
    "DBSCAN_CoreDist": {
        "eps": 1.5,
        "min_samples": 15,
        "n_jobs": -1,
    },
    "HBOS": {
        "n_bins": 20,
        "contamination": TARGET_ANOMALY_RATE,
    },
    "ECOD": {
        "contamination": TARGET_ANOMALY_RATE,
        "n_jobs": -1,
    },
    "COPOD": {
        "contamination": TARGET_ANOMALY_RATE,
        "n_jobs": -1,
    },
}

MODEL_ALIASES: Dict[str, List[str]] = {
    "IsolationForest": ["IsolationForest", "isolation_forest", "iforest", "IF"],
    "LOF_novelty": ["LOF_novelty", "LOF", "LocalOutlierFactor", "lof"],
    "OneClassSVM_RBF": ["OneClassSVM_RBF", "OneClassSVM", "OCSVM", "one_class_svm"],
    "Nystroem_SGDOneClassSVM": [
        "Nystroem_SGDOneClassSVM",
        "SGDOneClassSVM",
        "Nystroem",
    ],
    "DBSCAN_CoreDist": ["DBSCAN_CoreDist", "DBSCAN", "dbscan"],
    "HBOS": ["HBOS", "hbos"],
    "ECOD": ["ECOD", "ecod"],
    "COPOD": ["COPOD", "copod"],
}


# ---------------------------------------------------------------------------
# Helpers: Metric formatting (Pylance-safe float/int casting), RAM & Labels
# ---------------------------------------------------------------------------
def r4(val: Any) -> float:
    """Wrap scalar metric with float(...) before round(..., 4) to avoid Pylance warnings."""
    return round(float(val), 4)


def clean_label_series(series: pd.Series) -> pd.Series:
    """Normalize attack string labels: strip bytes prefix, whitespace, trailing dots, lowercase."""
    return (
        series.astype(str)
        .str.replace(r"^b'|'$", "", regex=True)
        .str.strip()
        .str.rstrip(".")
        .str.lower()
    )


def find_scale_or_config_pkl() -> Tuple[Path, str]:
    """Locate scale.pkl in workspace, or fall back to config_kddcup99_binary_preprocess.pkl."""
    scale_matches = sorted(REPO_ROOT.rglob("scale.pkl"))
    if scale_matches:
        return scale_matches[0], "scale.pkl"
    if CONFIG_FALLBACK_PKL.exists():
        return CONFIG_FALLBACK_PKL, "config_kddcup99_binary_preprocess.pkl (fallback: scale.pkl tidak ditemukan)"
    raise FileNotFoundError(
        "Tidak ditemukan file scale.pkl maupun config_kddcup99_binary_preprocess.pkl di workspace."
    )


def extract_feature_columns_from_cfg(cfg: Any) -> List[str]:
    """Extract ordered 116 feature column names from scale/config pickle without refitting."""
    if isinstance(cfg, dict) and "feature_columns" in cfg:
        return [str(c) for c in cfg["feature_columns"]]
    if hasattr(cfg, "feature_names_in_"):
        return [str(c) for c in cfg.feature_names_in_]
    raise ValueError("Objek scale/config pickle tidak memiliki daftar 'feature_columns' atau 'feature_names_in_'.")


def find_preprocessed_test_files() -> Optional[Path]:
    """Check if a pre-transformed 116-feature test CSV already exists in workspace."""
    candidates = [
        p
        for p in REPO_ROOT.rglob("*.csv")
        if ("test" in p.name.lower())
        and ("clean" in p.name.lower() or "scaled" in p.name.lower() or "preproc" in p.name.lower())
        and ("outputs_scenario6" not in str(p))
    ]
    for p in sorted(candidates):
        try:
            cols = pd.read_csv(p, nrows=1).columns.tolist()
            if len(cols) >= EXPECTED_N_FEATURES:
                return p
        except Exception:
            continue
    return None


def apply_saved_config_no_refit(df_raw: pd.DataFrame, cfg: dict) -> Tuple[np.ndarray, pd.Series]:
    """Apply already-fitted preprocessing config (log1p + RobustScaler + OHE) without refitting."""
    df = df_raw.copy()

    raw_labels: Optional[pd.Series] = None
    for target_col in ("label", "labels", "attack_type"):
        if target_col in df.columns:
            raw_labels = clean_label_series(df[target_col])
            df = df.drop(columns=[target_col])
            break
    if raw_labels is None:
        raise ValueError("Kolom label ('label'/'labels'/'attack_type') tidak ditemukan pada file uji.")

    drop_existing = [c for c in cfg.get("constant_cols", []) if c in df.columns]
    if drop_existing:
        df = df.drop(columns=drop_existing)

    for c in cfg["cat_cols"]:
        df[c] = (
            df[c]
            .astype(str)
            .str.replace(r"^b'|'$", "", regex=True)
            .str.strip()
        )

    for c in cfg["num_cols"] + cfg["binary_cols"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    for c in cfg["skewed_cols"]:
        df[c] = np.log1p(np.clip(df[c], a_min=0.0, a_max=None))

    X_num = pd.DataFrame(
        cfg["scaler"].transform(df[cfg["num_cols"]]),
        columns=cfg["num_cols"],
        index=df.index,
    )
    X_cat = pd.DataFrame(
        cfg["ohe"].transform(df[cfg["cat_cols"]]),
        columns=cfg["ohe"].get_feature_names_out(cfg["cat_cols"]),
        index=df.index,
    )

    X_aligned = pd.concat([X_num, df[cfg["binary_cols"]], X_cat], axis=1)
    expected_cols = [str(c) for c in cfg["feature_columns"]]
    X_aligned = X_aligned.reindex(columns=expected_cols, fill_value=0.0)
    assert list(X_aligned.columns) == expected_cols, "Urutan kolom fitur uji tidak sesuai dengan config!"
    return X_aligned.to_numpy(dtype=np.float32), raw_labels


# ---------------------------------------------------------------------------
# Scenario 1 Parameter Lookup (Priority: JSON > CSV > MD/ipynb/log)
# ---------------------------------------------------------------------------
def _get_total_rss_bytes(proc: psutil.Process) -> int:
    total = int(proc.memory_info().rss)
    try:
        for child in proc.children(recursive=True):
            try:
                total += int(child.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total


def measure_fit_with_memory(fit_fn: Any) -> Tuple[Any, float, float, str]:
    """Run fit_fn(), measuring wall time with perf_counter and peak RAM via psutil RSS delta (fallback tracemalloc)."""
    gc.collect()
    try:
        proc = psutil.Process(os.getpid())
        base_rss = _get_total_rss_bytes(proc)
        peak_rss = base_rss
        stop_event = threading.Event()

        def _sampler() -> None:
            nonlocal peak_rss
            while not stop_event.is_set():
                cur = _get_total_rss_bytes(proc)
                if cur > peak_rss:
                    peak_rss = cur
                stop_event.wait(0.02)

        sampler_thread = threading.Thread(target=_sampler, daemon=True)
        sampler_thread.start()
        t0 = time.perf_counter()
        try:
            result = fit_fn()
        finally:
            elapsed = time.perf_counter() - t0
            cur_end = _get_total_rss_bytes(proc)
            if cur_end > peak_rss:
                peak_rss = cur_end
            stop_event.set()
            sampler_thread.join(timeout=1.0)

        peak_mb = max(0.0, float(peak_rss - base_rss) / (1024.0 * 1024.0))
        return result, r4(elapsed), r4(peak_mb), "psutil_rss_delta"
    except Exception:
        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            result = fit_fn()
        finally:
            elapsed = time.perf_counter() - t0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        peak_mb = float(peak_bytes) / (1024.0 * 1024.0)
        return result, r4(elapsed), r4(peak_mb), "tracemalloc_fallback"


def _whitelist_for_class(cls: Any) -> set[str]:
    return set(inspect.signature(cls.__init__).parameters.keys()) - {"self", "args", "kwargs"}


def _extract_scenario1_candidates() -> List[Tuple[int, Path]]:
    """Find Scenario 1 output files ordered by priority: JSON (0) > CSV (1) > MD/ipynb/log (2)."""
    prio_map = {".json": 0, ".csv": 1, ".md": 2, ".ipynb": 2, ".log": 2, ".txt": 2}
    found: List[Tuple[int, Path]] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(REPO_ROOT)).lower()
        if "outputs_scenario6" in rel or ".git" in rel:
            continue
        if re.search(r"(skenario|scenario)[\s_\-]*1\b", rel):
            ext = p.suffix.lower()
            if ext in prio_map:
                found.append((prio_map[ext], p))
    found.sort(key=lambda item: (item[0], str(item[1])))
    return found


def _parse_json_for_model(data: Any, model_name: str) -> Optional[Dict[str, Any]]:
    aliases = [a.lower() for a in MODEL_ALIASES.get(model_name, [model_name])]
    if isinstance(data, dict):
        # Direct match or rate-keyed dict (prefer "0.1" / "0.10" if rate-keyed)
        for rate_key in ("0.1", "0.10", "best", "best_params"):
            if rate_key in data and isinstance(data[rate_key], dict):
                sub = _parse_json_for_model(data[rate_key], model_name)
                if sub:
                    return sub
        for k, v in data.items():
            if str(k).lower() in aliases and isinstance(v, dict):
                return dict(v)
        for v in data.values():
            if isinstance(v, (dict, list)):
                sub = _parse_json_for_model(v, model_name)
                if sub:
                    return sub
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                m_val = str(item.get("model", item.get("Model", ""))).lower()
                if m_val in aliases:
                    params_field = item.get("params", item.get("best_params", item))
                    if isinstance(params_field, dict):
                        return dict(params_field)
    return None


def _parse_csv_for_model(path: Path, model_name: str) -> Optional[Dict[str, Any]]:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    model_col = next((c for c in df.columns if c.lower() in {"model", "model_name", "estimator"}), None)
    if not model_col:
        return None
    aliases = {a.lower() for a in MODEL_ALIASES.get(model_name, [model_name])}
    sub = df[df[model_col].astype(str).str.lower().isin(aliases)]
    if sub.empty:
        return None
    score_col = next(
        (c for c in ["pr_auc", "PR_AUC", "f1", "F1", "roc_auc", "ROC_AUC", "best_objective"] if c in sub.columns),
        None,
    )
    if score_col:
        sub = sub.sort_values(score_col, ascending=False)
    row = sub.iloc[0].to_dict()
    if "params" in row and isinstance(row["params"], str):
        try:
            return json.loads(row["params"].replace("'", '"'))
        except Exception:
            pass
    return {str(k): v for k, v in row.items() if pd.notna(v)}


def resolve_model_parameters() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Resolve parameters for all 8 models from Scenario 1 outputs (if present) or Section 2 defaults."""
    candidates = _extract_scenario1_candidates()
    print(f"[PARAM] Kandidat file output Skenario 1 ditemukan: {len(candidates)}")
    if not candidates:
        print("[PARAM] Tidak ada file/output Skenario 1 di workspace; seluruh model memakai default bagian 2.")

    whitelists: Dict[str, set[str]] = {
        "IsolationForest": _whitelist_for_class(IsolationForest),
        "LOF_novelty": _whitelist_for_class(LocalOutlierFactor),
        "OneClassSVM_RBF": _whitelist_for_class(OneClassSVM),
        "DBSCAN_CoreDist": _whitelist_for_class(DBSCAN),
        "HBOS": _whitelist_for_class(HBOS),
        "ECOD": _whitelist_for_class(ECOD),
        "COPOD": _whitelist_for_class(COPOD),
    }
    nys_wl = _whitelist_for_class(Nystroem)
    sgd_wl = _whitelist_for_class(SGDOneClassSVM)

    resolved_params: Dict[str, Dict[str, Any]] = {}
    params_audit: Dict[str, Any] = {
        "scenario1_files_found": [str(p.relative_to(REPO_ROOT)) for _, p in candidates],
        "note": (
            "Tidak ada hasil/output Skenario 1 di workspace; seluruh parameter memakai default bagian 2."
            if not candidates
            else "Parameter diambil dari hasil terbaik Skenario 1 (prioritas JSON > CSV > MD/ipynb/log) dengan whitelist argumen."
        ),
        "models": {},
    }

    for model_name in MODEL_ORDER:
        defaults = json.loads(json.dumps(DEFAULT_MODEL_PARAMS[model_name]))
        raw_found: Optional[Dict[str, Any]] = None
        source_file: Optional[str] = None

        if model_name in {"IsolationForest", "LOF_novelty", "OneClassSVM_RBF", "Nystroem_SGDOneClassSVM", "DBSCAN_CoreDist"}:
            for prio, cpath in candidates:
                if prio == 0:
                    try:
                        jdata = json.loads(cpath.read_text(encoding="utf-8"))
                        raw_found = _parse_json_for_model(jdata, model_name)
                    except Exception:
                        raw_found = None
                elif prio == 1:
                    raw_found = _parse_csv_for_model(cpath, model_name)
                if raw_found:
                    source_file = f"scenario1:{cpath.name}"
                    break

        if model_name == "Nystroem_SGDOneClassSVM":
            param_sources: Dict[str, Dict[str, str]] = {
                "nystroem": {k: "default" for k in defaults["nystroem"]},
                "sgdoneclasssvm": {k: "default" for k in defaults["sgdoneclasssvm"]},
            }
            if raw_found and source_file:
                nys_src = raw_found.get("nystroem", raw_found)
                sgd_src = raw_found.get("sgdoneclasssvm", raw_found)
                if isinstance(nys_src, dict):
                    for k, v in nys_src.items():
                        if k in nys_wl and k != "kernel":
                            defaults["nystroem"][k] = v
                            param_sources["nystroem"][k] = source_file
                if isinstance(sgd_src, dict):
                    for k, v in sgd_src.items():
                        if k in sgd_wl:
                            defaults["sgdoneclasssvm"][k] = v
                            param_sources["sgdoneclasssvm"][k] = source_file
            resolved_params[model_name] = defaults
            params_audit["models"][model_name] = {
                "params": defaults,
                "sources": param_sources,
            }
        else:
            wl = whitelists[model_name]
            param_sources_flat: Dict[str, str] = {k: "default" for k in defaults}
            if raw_found and source_file:
                for k, v in raw_found.items():
                    if k in wl and not (model_name == "OneClassSVM_RBF" and k == "kernel") and not (model_name == "LOF_novelty" and k == "novelty"):
                        defaults[k] = v
                        param_sources_flat[k] = source_file
            resolved_params[model_name] = defaults
            params_audit["models"][model_name] = {
                "params": defaults,
                "sources": param_sources_flat,
            }

    return resolved_params, params_audit


# ---------------------------------------------------------------------------
# Scoring, Thresholding, and Evaluation
# ---------------------------------------------------------------------------
def compute_scores_and_native_preds(
    model_name: str,
    entry: Dict[str, Any],
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return standardized continuous anomaly scores (higher = more anomalous) and Native binary preds (0/1)."""
    if model_name == "DBSCAN_CoreDist":
        nn_core: NearestNeighbors = entry["nn_core"]
        eps = float(entry["params"]["eps"])
        dists, _ = nn_core.kneighbors(X, n_neighbors=1, return_distance=True)
        scores = dists.ravel().astype(np.float64)
        native_preds = (scores > eps).astype(int)
        return scores, native_preds

    model = entry["model"]
    if model_name in {"HBOS", "ECOD", "COPOD"}:
        scores = np.asarray(model.decision_function(X), dtype=np.float64)
        # Equivalent to PyOD predict(X): (decision_function(X) > threshold_)
        native_preds = (scores > float(model.threshold_)).astype(int)
        return scores, native_preds

    # Scikit-learn models (IsolationForest, LOF_novelty, OneClassSVM_RBF, Nystroem_SGDOneClassSVM):
    # decision_function < 0 => -1 (anomaly), so -decision_function > 0 => 1 (anomaly)
    scores = -np.asarray(model.decision_function(X), dtype=np.float64)
    native_preds = (scores > 0.0).astype(int)
    return scores, native_preds


def robust_unit_scale_from_stats(arr: np.ndarray, p1: float, p99: float) -> np.ndarray:
    """Normalize scores using train 1st and 99th percentiles, clipped to [0, 1]."""
    if p99 <= p1:
        return np.zeros(len(arr), dtype=np.float32)
    return np.clip((arr - p1) / (p99 - p1), 0.0, 1.0).astype(np.float32)


def eval_binary_slice(y_true: np.ndarray, scores: np.ndarray, preds: np.ndarray) -> Dict[str, Any]:
    """Compute binary metrics using continuous scores for PR_AUC/ROC_AUC and binary preds for threshold metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    denom_neg = float(fp + tn)
    fpr = float(fp) / denom_neg if denom_neg > 0.0 else 0.0
    tnr = float(tn) / denom_neg if denom_neg > 0.0 else 0.0
    return {
        "Pred_Anomaly_Rate": r4(np.mean(preds)),
        "Precision": r4(precision_score(y_true, preds, zero_division=0)),
        "Recall": r4(recall_score(y_true, preds, zero_division=0)),
        "TNR": r4(tnr),
        "F1": r4(f1_score(y_true, preds, zero_division=0)),
        "FPR": r4(fpr),
        "PR_AUC": r4(average_precision_score(y_true, scores)),
        "ROC_AUC": r4(roc_auc_score(y_true, scores)),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def format_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a clean GitHub-flavored Markdown table without tabulate."""
    headers = [str(c) for c in df.columns]
    rows_str: List[List[str]] = []
    for row in df.itertuples(index=False, name=None):
        formatted_cells: List[str] = []
        for val in row:
            if isinstance(val, (float, np.floating)):
                formatted_cells.append(f"{float(val):.4f}")
            elif isinstance(val, (int, np.integer)):
                formatted_cells.append(str(int(val)))
            else:
                formatted_cells.append(str(val))
        rows_str.append(formatted_cells)

    widths = [len(h) for h in headers]
    for r in rows_str:
        for i, cell in enumerate(r):
            if len(cell) > widths[i]:
                widths[i] = len(cell)

    def _fmt_row(cells: List[str]) -> str:
        return "| " + " | ".join(cells[i].ljust(widths[i]) for i in range(len(cells))) + " |"

    sep_cells = []
    for i in range(len(headers)):
        is_num = pd.api.types.is_numeric_dtype(df.iloc[:, i])
        dashes = "-" * max(3, widths[i])
        sep_cells.append((dashes[:-1] + ":") if is_num else (":" + dashes[1:]))

    lines = [_fmt_row(headers), "| " + " | ".join(sep_cells) + " |"]
    lines.extend(_fmt_row(r) for r in rows_str)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plotting (6 PNGs @ 300 DPI)
# ---------------------------------------------------------------------------
def generate_all_plots(
    summary_df: pd.DataFrame,
    zd_df: pd.DataFrame,
    pred_table: pd.DataFrame,
    score_train_dict: Dict[str, np.ndarray],
    score_test_dict: Dict[str, np.ndarray],
    matched_preds_test: Dict[str, np.ndarray],
    norm_test_dict: Dict[str, np.ndarray],
    y_train: np.ndarray,
    y_test: np.ndarray,
    is_zd: np.ndarray,
    zd_mask: np.ndarray,
    out_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    matched_df = summary_df[summary_df["Threshold_Mode"] == "MatchedRate"].copy()
    models_sorted = matched_df["Model"].tolist()

    # Palette & linestyles for 8 models
    palette = sns.color_palette("tab10", n_colors=len(MODEL_ORDER))
    linestyles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (5, 2, 1, 2)), (0, (1, 1))]
    model_styles = {
        m: {"color": palette[i], "linestyle": linestyles[i % len(linestyles)]}
        for i, m in enumerate(MODEL_ORDER)
    }

    # -----------------------------------------------------------------------
    # Fig 1: F1, PR_AUC, ROC_AUC, Recall, TNR for Train vs ZD vs Gabungan (8 models, MatchedRate)
    # -----------------------------------------------------------------------
    metrics_to_plot = ["F1", "PR_AUC", "ROC_AUC", "Recall", "TNR"]
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.5))
    axes_flat = axes.ravel()
    cond_labels = [
        ("Train", "Train (In-Sample)"),
        ("ZD", "ZD (subset Gabungan)"),
        ("Gabungan", "Gabungan (All Test)"),
    ]
    for ax, metric in zip(axes_flat[:5], metrics_to_plot):
        records = []
        for row in matched_df.itertuples(index=False):
            m_name = str(getattr(row, "Model"))
            for c_key, c_lbl in cond_labels:
                records.append({
                    "Model": m_name,
                    "Kondisi": c_lbl,
                    "Nilai": float(getattr(row, f"{c_key}_{metric}")),
                })
        plot_df = pd.DataFrame(records)
        sns.barplot(
            data=plot_df,
            x="Model",
            y="Nilai",
            hue="Kondisi",
            palette=["#4a5568", "#d97706", "#2563eb"],
            ax=ax,
        )
        ax.set_ylim(0.0, 1.08)
        ax.set_title(f"{metric} (MatchedRate @ 10% Train Quantile)", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=32, labelsize=8.5)
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    # 6th panel: Generalization Gap (Delta_PR_AUC & Delta_F1) + legend
    ax_gap = axes_flat[5]
    gap_records = []
    for row in matched_df.itertuples(index=False):
        m_name = str(getattr(row, "Model"))
        gap_records.append({"Model": m_name, "Gap": "Delta_PR_AUC (ZD - Train)", "Nilai": float(getattr(row, "Delta_PR_AUC"))})
        gap_records.append({"Model": m_name, "Gap": "Delta_F1 (ZD - Train)", "Nilai": float(getattr(row, "Delta_F1"))})
    gap_df = pd.DataFrame(gap_records)
    sns.barplot(data=gap_df, x="Model", y="Nilai", hue="Gap", palette=["#0d9488", "#e11d48"], ax=ax_gap)
    ax_gap.axhline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax_gap.set_title("Generalization Gap (ZD - Train, MatchedRate)", fontsize=11, fontweight="bold")
    ax_gap.set_xlabel("")
    ax_gap.set_ylabel("Selisih (ZD - Train)")
    ax_gap.tick_params(axis="x", rotation=32, labelsize=8.5)
    ax_gap.legend(fontsize=8, loc="best")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995), frameon=True, fontsize=10)
    fig.suptitle(
        "Evaluasi 8 Model Skenario 6 Non-PCA (116 Fitur): Train (In-Sample) vs ZD (subset Gabungan) vs Gabungan",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_3conditions_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Fig 2: PR and ROC curves for 8 models across 3 conditions (3 rows x 2 cols)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 16.5))
    slices = [
        ("Train (In-Sample)", y_train, score_train_dict, None),
        ("ZD (Unseen Zero-Day, subset Gabungan)", y_test[zd_mask], score_test_dict, zd_mask),
        ("Gabungan (Seluruh Data Uji)", y_test, score_test_dict, None),
    ]
    for row_idx, (cond_title, y_sl, s_dict, mask) in enumerate(slices):
        ax_pr = axes[row_idx, 0]
        ax_roc = axes[row_idx, 1]
        for m_name in models_sorted:
            s_sl = s_dict[m_name] if mask is None else s_dict[m_name][mask]
            st = model_styles[m_name]
            prec, rec, _ = precision_recall_curve(y_sl, s_sl)
            ap = float(average_precision_score(y_sl, s_sl))
            ax_pr.plot(rec, prec, color=st["color"], linestyle=st["linestyle"], linewidth=1.8, label=f"{m_name} (AP={ap:.3f})")

            fpr_arr, tpr_arr, _ = roc_curve(y_sl, s_sl)
            auc = float(roc_auc_score(y_sl, s_sl))
            ax_roc.plot(fpr_arr, tpr_arr, color=st["color"], linestyle=st["linestyle"], linewidth=1.8, label=f"{m_name} (AUC={auc:.3f})")

        baseline_pos = float(np.mean(y_sl))
        ax_pr.axhline(baseline_pos, color="gray", linestyle=":", linewidth=1.0, label=f"Baseline Pos ({baseline_pos:.3f})")
        ax_pr.set_title(f"Kurva Precision-Recall — {cond_title}", fontsize=11, fontweight="bold")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(0.0, 1.0)
        ax_pr.set_ylim(0.0, 1.02)
        ax_pr.legend(fontsize=7.5, loc="best")

        ax_roc.plot([0, 1], [0, 1], "k--", linewidth=0.9)
        ax_roc.set_title(f"Kurva ROC — {cond_title}", fontsize=11, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_xlim(0.0, 1.0)
        ax_roc.set_ylim(0.0, 1.02)
        ax_roc.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_pr_and_roc_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Fig 3: Heatmap Recall MatchedRate per Zero-Day attack x 8 models
    # -----------------------------------------------------------------------
    matched_cols = [f"{m}_MatchedRate" for m in models_sorted]
    heat_df = zd_df.set_index("attack_type")[matched_cols].copy()
    heat_df.columns = models_sorted
    heat_df.index = [
        f"{atk} (n={int(zd_df.loc[zd_df['attack_type'] == atk, 'count'].iloc[0])})"
        for atk in heat_df.index
    ]
    fig, ax = plt.subplots(figsize=(12.5, max(5.5, 0.44 * len(heat_df))))
    sns.heatmap(heat_df, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=1.0, linewidths=0.4, ax=ax)
    ax.set_title("Recall Zero-Day per Jenis Serangan (Mode MatchedRate @ 10% Train Quantile, 8 Model)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Jenis Serangan Zero-Day")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_zeroday_attack_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Fig 4: Confusion Matrix Grid on ZD condition (8 models, MatchedRate)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2))
    axes_flat = axes.ravel()
    y_zd = y_test[zd_mask]
    for ax, m_name in zip(axes_flat, models_sorted):
        cm = confusion_matrix(y_zd, matched_preds_test[m_name][zd_mask], labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Aktual 0", "Aktual 1"],
            ax=ax,
        )
        row_m = matched_df.loc[matched_df["Model"] == m_name].iloc[0]
        ax.set_title(
            f"{m_name}\nZD_F1={float(row_m['ZD_F1']):.3f} | Rec={float(row_m['ZD_Recall']):.3f} | FPR={float(row_m['ZD_FPR']):.3f}",
            fontsize=9.5,
        )
    fig.suptitle("Confusion Matrix Kondisi ZD (MatchedRate @ 10% Train Quantile) — 8 Model", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_confusion_matrices_zd.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Fig 5: Pred_Anomaly_Rate (Native vs MatchedRate) & KDE mean_norm_score
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    rate_df = summary_df[["Model", "Threshold_Mode", "Gabungan_Pred_Anomaly_Rate"]].copy()
    rate_df["Model"] = pd.Categorical(rate_df["Model"], categories=models_sorted, ordered=True)
    sns.barplot(
        data=rate_df,
        x="Model",
        y="Gabungan_Pred_Anomaly_Rate",
        hue="Threshold_Mode",
        palette={"Native": "#e11d48", "MatchedRate": "#2563eb"},
        ax=axes[0],
    )
    axes[0].axhline(TARGET_ANOMALY_RATE, color="black", linestyle="--", linewidth=1.1, label="Target Train Rate (0.10)")
    axes[0].set_title("Proporsi Prediksi Anomali Data Uji (Native vs MatchedRate)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Pred_Anomaly_Rate (Gabungan)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=30, labelsize=8.5)
    axes[0].legend(fontsize=8.5)

    traffic_group = np.where(y_test == 0, "Normal", np.where(is_zd, "Zero-Day Attack", "Known Attack"))
    dist_df = pd.DataFrame({
        "Kelompok": traffic_group,
        "Skor": pred_table["mean_norm_score"].to_numpy(dtype=np.float32),
    })
    sns.kdeplot(
        data=dist_df,
        x="Skor",
        hue="Kelompok",
        hue_order=["Normal", "Known Attack", "Zero-Day Attack"],
        common_norm=False,
        fill=True,
        alpha=0.35,
        ax=axes[1],
    )
    axes[1].set_title("Distribusi KDE mean_norm_score (Train p1-p99 Scaled)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("mean_norm_score (0–1)")
    axes[1].set_xlim(0.0, 1.0)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_score_distribution_and_threshold.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Fig 6: ZD_PR_AUC vs Fit_Time_s (log scale, size=Fit_PeakRAM_MB) & Scatter Nystroem vs IsolationForest
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))
    ram_vals = np.clip(matched_df["Fit_PeakRAM_MB"].to_numpy(dtype=float), 15.0, None)
    sizes = ram_vals * 0.45 + 60.0
    label_offsets = {
        "LOF_novelty": (-8, -14, "right"),
        "IsolationForest": (8, 5, "left"),
        "ECOD": (8, 12, "left"),
        "HBOS": (-8, 10, "right"),
        "DBSCAN_CoreDist": (8, -12, "left"),
        "COPOD": (8, 6, "left"),
        "OneClassSVM_RBF": (8, 5, "left"),
        "Nystroem_SGDOneClassSVM": (8, -6, "left"),
    }

    for idx, row in enumerate(matched_df.itertuples(index=False)):
        m_name = str(getattr(row, "Model"))
        xv = max(float(getattr(row, "Fit_Time_s")), 1e-2)
        yv = float(getattr(row, "ZD_PR_AUC"))
        sz = float(sizes[idx])
        axes[0].scatter(
            xv,
            yv,
            s=sz,
            color=model_styles[m_name]["color"],
            alpha=0.80,
            edgecolors="black",
            linewidth=0.9,
        )
        dx, dy, ha = label_offsets.get(m_name, (6, 5, "left"))
        axes[0].annotate(
            f"{m_name} ({float(getattr(row, 'Fit_PeakRAM_MB')):.1f} MB)",
            (xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.0,
        )
    axes[0].set_xscale("log")
    x_min = max(float(matched_df["Fit_Time_s"].min()) * 0.65, 1e-2)
    x_max = float(matched_df["Fit_Time_s"].max()) * 1.45
    axes[0].set_xlim(x_min, x_max)
    axes[0].set_ylim(0.38, 0.56)
    axes[0].set_xlabel("Fit_Time_s (detik, skala log)")
    axes[0].set_ylabel("ZD_PR_AUC")
    axes[0].set_title("Trade-off ZD_PR_AUC vs Fit Time (ukuran titik proporsional Fit_PeakRAM_MB)", fontsize=10.5, fontweight="bold")

    m_x = "Nystroem_SGDOneClassSVM"
    m_y = "IsolationForest"
    rng = np.random.default_rng(RANDOM_STATE)
    n_total = len(y_test)
    sample_idx = rng.choice(n_total, size=min(8000, n_total), replace=False) if n_total > 8000 else np.arange(n_total)
    scatter_df = pd.DataFrame({
        m_x: norm_test_dict[m_x][sample_idx],
        m_y: norm_test_dict[m_y][sample_idx],
        "Kelompok": traffic_group[sample_idx],
    })
    sns.scatterplot(
        data=scatter_df,
        x=m_x,
        y=m_y,
        hue="Kelompok",
        hue_order=["Normal", "Known Attack", "Zero-Day Attack"],
        alpha=0.45,
        s=15,
        linewidth=0.0,
        ax=axes[1],
    )
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_xlabel(f"norm_score: {m_x}")
    axes[1].set_ylabel(f"norm_score: {m_y}")
    axes[1].set_title(f"Sebaran norm_score: {m_x} vs {m_y}", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_scatter_tradeoffs.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Critical Markdown Report Generator (No tabulate)
# ---------------------------------------------------------------------------
def build_summary_markdown(
    summary_df: pd.DataFrame,
    zd_df: pd.DataFrame,
    params_audit: Dict[str, Any],
    train_shape: Tuple[int, int],
    test_shape: Tuple[int, int],
    n_normal_test: int,
    n_known_test: int,
    n_zd_test: int,
    ram_methods: Dict[str, str],
) -> str:
    matched_df = summary_df[summary_df["Threshold_Mode"] == "MatchedRate"].sort_values("ZD_PR_AUC", ascending=False).reset_index(drop=True)
    native_df = summary_df[summary_df["Threshold_Mode"] == "Native"].sort_values("ZD_PR_AUC", ascending=False).reset_index(drop=True)

    main_cols = [
        "Model", "Train_PR_AUC", "ZD_PR_AUC", "Gabungan_PR_AUC", "Delta_PR_AUC",
        "Train_F1", "ZD_F1", "Gabungan_F1", "Delta_F1",
        "ZD_Recall", "ZD_TNR", "ZD_FPR", "ZD_Precision", "ZD_ROC_AUC",
    ]
    native_cols = [
        "Model", "Gabungan_Pred_Anomaly_Rate", "Train_F1", "ZD_F1", "Gabungan_F1",
        "ZD_Recall", "ZD_TNR", "ZD_FPR", "ZD_Precision", "ZD_PR_AUC", "ZD_ROC_AUC",
    ]
    eff_cols = [
        "Model", "Fit_Rows", "Fit_Time_s", "Fit_PeakRAM_MB", "Infer_Time_s",
        "MatchedRate_Threshold", "Train_Pred_Anomaly_Rate", "Gabungan_Pred_Anomaly_Rate",
    ]

    top_zd_row = matched_df.iloc[0]
    top_zd_model = str(top_zd_row["Model"])
    top_zd_pr = float(top_zd_row["ZD_PR_AUC"])

    if_row = matched_df.loc[matched_df["Model"] == "IsolationForest"].iloc[0]
    nys_row = matched_df.loc[matched_df["Model"] == "Nystroem_SGDOneClassSVM"].iloc[0]
    if_nat = native_df.loc[native_df["Model"] == "IsolationForest"].iloc[0]
    nys_nat = native_df.loc[native_df["Model"] == "Nystroem_SGDOneClassSVM"].iloc[0]

    # Strongest & weakest zero-day attacks for IsolationForest and Nystroem_SGDOneClassSVM (MatchedRate)
    if_zd_s = zd_df.set_index("attack_type")["IsolationForest_MatchedRate"].sort_values(ascending=False)
    nys_zd_s = zd_df.set_index("attack_type")["Nystroem_SGDOneClassSVM_MatchedRate"].sort_values(ascending=False)

    outperformers = matched_df[
        (matched_df["Model"].isin(["IsolationForest", "Nystroem_SGDOneClassSVM"]) == False)
        & (matched_df["ZD_PR_AUC"] > max(float(if_row["ZD_PR_AUC"]), float(nys_row["ZD_PR_AUC"])))
    ]

    lines: List[str] = []
    lines.append("# Ringkasan Evaluasi Skenario 6 (Jalur B — Non-PCA, 116 Fitur)\n")
    lines.append("## 1. Disiplin Metodologis & Struktur Data\n")
    lines.append(f"- **Data Train (In-Sample)**: `{TRAIN_CLEAN_CSV.name}` dimensi `{train_shape}` (116 fitur hasil `log1p` + `RobustScaler` + `OneHotEncoder`, label biner `0/1`, tanpa PCA). Kondisi `Train` adalah referensi **in-sample** untuk mengukur *generalization gap* (`Delta_PR_AUC = ZD_PR_AUC - Train_PR_AUC`, `Delta_F1 = ZD_F1 - Train_F1`) terhadap data uji, **bukan** bukti kemampuan generalisasi.")
    lines.append(f"- **Data Test & Relasi Subset (`ZD ⊂ Gabungan`)**: `{TEST_RAW_LABELED_CSV.name}` dimensi `{test_shape}` yang ditransformasi menggunakan config terlatih `{CONFIG_FALLBACK_PKL.name}` tanpa *refit* (`{n_normal_test:,}` normal, `{n_known_test:,}` serangan dikenal, `{n_zd_test:,}` serangan zero-day dari 17 jenis serangan baru). Pada sisi uji, **`ZD` merupakan subset murni dari `Gabungan` (`ZD ⊂ Gabungan`)** dengan jumlah `{n_normal_test + n_zd_test:,}` baris (`normal` + zero-day) vs `{n_normal_test + n_known_test + n_zd_test:,}` baris total.")
    lines.append("- **Skor Kontinu untuk `ROC_AUC` dan `PR_AUC`**: Seluruh `ROC_AUC` dan `PR_AUC` dihitung dari skor anomali kontinu terstandarisasi (makin besar = makin anomali: `-decision_function` untuk scikit-learn, `decision_function` untuk PyOD, jarak Euclidean ke core sample terdekat untuk `DBSCAN_CoreDist`), bukan dari label prediksi biner `0/1` atau `-1/1`.")
    lines.append(f"- **Dua Mode Threshold (`Native` vs `MatchedRate`)**: `Native` memakai ambang bawaan masing-masing model, sedangkan `MatchedRate` memakai ambang kuantil `1 - {TARGET_ANOMALY_RATE:.2f}` (`{int((1 - TARGET_ANOMALY_RATE) * 100)}%`) yang dihitung **hanya dari skor data train tanpa label** (bebas *data leakage* uji) agar seluruh 8 model dibandingkan pada laju alarm setara (~10%).")
    lines.append(f"- **Sumber Parameter & Pengukuran RAM**: {params_audit['note']} Pengukuran `Fit_PeakRAM_MB` menggunakan metode `{', '.join(sorted(set(ram_methods.values())))}`.\n")

    lines.append("## 2. Ringkasan Performa Utama — Mode `MatchedRate` (Laju Alarm Setara ~10% Train Quantile)\n")
    lines.append(format_markdown_table(matched_df[main_cols]))
    lines.append("")

    lines.append("## 3. Ringkasan Performa — Mode `Native` (Prediksi Bawaan Tiap Model)\n")
    lines.append(format_markdown_table(native_df[native_cols]))
    lines.append("")

    lines.append("## 4. Efisiensi Komputasi & Ambang `MatchedRate`\n")
    lines.append(format_markdown_table(matched_df[eff_cols]))
    lines.append("")

    lines.append("## 5. Recall Serangan Zero-Day per Jenis Serangan (8 Model)\n")
    lines.append(format_markdown_table(zd_df))
    lines.append("")

    lines.append("## 6. Analisis Kritis: `Nystroem_SGDOneClassSVM` & `IsolationForest` vs Seluruh 8 Model\n")
    lines.append(
        f"1. **Perbandingan `Train` vs `ZD` vs `Gabungan` & *Generalization Gap***:\n"
        f"   - **`IsolationForest`** mencatat `Train_PR_AUC={float(if_row['Train_PR_AUC']):.4f}`, `Gabungan_PR_AUC={float(if_row['Gabungan_PR_AUC']):.4f}`, namun turun pada `ZD_PR_AUC={float(if_row['ZD_PR_AUC']):.4f}` (`Delta_PR_AUC={float(if_row['Delta_PR_AUC']):+.4f}`, `Delta_F1={float(if_row['Delta_F1']):+.4f}` pada mode `MatchedRate`). Penurunan ini menunjukkan bahwa fitur-fitur partisi acak yang memisahkan trafik serangan dikenal pada `Train`/`Gabungan` (yang didominasi DoS seperti `neptune`/`smurf`) tidak sepenuhnya menangkap karakter serangan zero-day yang lebih heterogen.\n"
        f"   - **`Nystroem_SGDOneClassSVM`** mencatat `Train_PR_AUC={float(nys_row['Train_PR_AUC']):.4f}`, `Gabungan_PR_AUC={float(nys_row['Gabungan_PR_AUC']):.4f}`, dan `ZD_PR_AUC={float(nys_row['ZD_PR_AUC']):.4f}` (`Delta_PR_AUC={float(nys_row['Delta_PR_AUC']):+.4f}`, `Delta_F1={float(nys_row['Delta_F1']):+.4f}` pada mode `MatchedRate`). Aproksimasi kernel RBF berdimensi 300 tetap cepat (`Fit_Time_s={float(nys_row['Fit_Time_s']):.4f}s`), namun representasi batas hyperplane globalnya mengalami penurunan tajam pada serangan baru yang mendekati wilayah normal."
    )
    db_row = matched_df.loc[matched_df["Model"] == "DBSCAN_CoreDist"].iloc[0]
    db_nat = native_df.loc[native_df["Model"] == "DBSCAN_CoreDist"].iloc[0]
    lines.append(
        f"2. **Sensitivitas Threshold `Native` vs `MatchedRate` & Trade-off `FPR` vs `Recall` pada Zero-Day**:\n"
        f"   - Pada `IsolationForest`, mode `Native` menghasilkan `Gabungan_Pred_Anomaly_Rate={float(if_nat['Gabungan_Pred_Anomaly_Rate']):.4f}` (`ZD_Recall={float(if_nat['ZD_Recall']):.4f}`, `ZD_FPR={float(if_nat['ZD_FPR']):.4f}`, `ZD_F1={float(if_nat['ZD_F1']):.4f}`), identik dengan `MatchedRate` (`Gabungan_Pred_Anomaly_Rate={float(if_row['Gabungan_Pred_Anomaly_Rate']):.4f}`, `MatchedRate_Threshold={float(if_row['MatchedRate_Threshold']):.4f}`) karena `contamination=0.10` bawaan scikit-learn memang mengkalibrasi `offset_` pada kuantil 90% skor latih.\n"
        f"   - Pada `Nystroem_SGDOneClassSVM`, mode `Native` menghasilkan `Gabungan_Pred_Anomaly_Rate={float(nys_nat['Gabungan_Pred_Anomaly_Rate']):.4f}` (`ZD_Recall={float(nys_nat['ZD_Recall']):.4f}`, `ZD_FPR={float(nys_nat['ZD_FPR']):.4f}`, `ZD_F1={float(nys_nat['ZD_F1']):.4f}`), sedikit lebih tinggi dibanding `MatchedRate` (`Gabungan_Pred_Anomaly_Rate={float(nys_row['Gabungan_Pred_Anomaly_Rate']):.4f}`, `ZD_FPR={float(nys_row['ZD_FPR']):.4f}`, `ZD_F1={float(nys_row['ZD_F1']):.4f}`).\n"
        f"   - Sebaliknya, pada model dengan ambang geometris/kepadatan seperti `DBSCAN_CoreDist` (`Native` memakai `eps=1.5` vs `MatchedRate` memakai kuantil latih `{float(db_row['MatchedRate_Threshold']):.4f}`), penyeragaman laju alarm latih ke 10% menaikkan `ZD_Recall` dari `{float(db_nat['ZD_Recall']):.4f}` (`Native`) ke `{float(db_row['ZD_Recall']):.4f}` (`MatchedRate`) dan `ZD_F1` dari `{float(db_nat['ZD_F1']):.4f}` ke `{float(db_row['ZD_F1']):.4f}` dengan trade-off kenaikan `ZD_FPR` dari `{float(db_nat['ZD_FPR']):.4f}` ke `{float(db_row['ZD_FPR']):.4f}`. Secara umum, lonjakan laju prediksi anomali pada `Gabungan` (~56% pada `IsolationForest`/`OneClassSVM_RBF`/`Nystroem_SGDOneClassSVM` dibanding 10% di `Train`) mencerminkan tingginya proporsi serangan dikenal di data uji (80.5% anomali aktual pada `Gabungan`), bukan *threshold drift*."
    )
    lines.append(
        f"3. **Serangan Zero-Day Terkuat dan Terlemah (`MatchedRate`)**:\n"
        f"   - **`IsolationForest`**: terkuat pada `{if_zd_s.index[0]}` (`Recall={float(if_zd_s.iloc[0]):.4f}`) dan `{if_zd_s.index[1]}` (`Recall={float(if_zd_s.iloc[1]):.4f}`); terlemah pada `{if_zd_s.index[-1]}` (`Recall={float(if_zd_s.iloc[-1]):.4f}`) serta serangan bervolume besar yang menyerupai trafik normal seperti `snmpgetattack` (`Recall={float(if_zd_s.get('snmpgetattack', 0.0)):.4f}`) dan `snmpguess` (`Recall={float(if_zd_s.get('snmpguess', 0.0)):.4f}`).\n"
        f"   - **`Nystroem_SGDOneClassSVM`**: terkuat pada `{nys_zd_s.index[0]}` (`Recall={float(nys_zd_s.iloc[0]):.4f}`) dan `{nys_zd_s.index[1]}` (`Recall={float(nys_zd_s.iloc[1]):.4f}`); terlemah pada `{nys_zd_s.index[-1]}` (`Recall={float(nys_zd_s.iloc[-1]):.4f}`) serta `snmpgetattack` (`Recall={float(nys_zd_s.get('snmpgetattack', 0.0)):.4f}`) / `snmpguess` (`Recall={float(nys_zd_s.get('snmpguess', 0.0)):.4f}`)."
    )
    if not outperformers.empty:
        out_desc = ", ".join(
            f"**`{str(r['Model'])}`** (`ZD_PR_AUC={float(r['ZD_PR_AUC']):.4f}`, `ZD_ROC_AUC={float(r['ZD_ROC_AUC']):.4f}`, `ZD_Recall@Matched={float(r['ZD_Recall']):.4f}`, `ZD_FPR@Matched={float(r['ZD_FPR']):.4f}`)"
            for _, r in outperformers.iterrows()
        )
        lines.append(
            f"4. **Evaluasi Objektif Model Lain yang Melampaui Keduanya pada `ZD_PR_AUC`**:\n"
            f"   - Secara objektif, terdapat model lain di antara 8 model yang melampaui baik `IsolationForest` (`ZD_PR_AUC={float(if_row['ZD_PR_AUC']):.4f}`) maupun `Nystroem_SGDOneClassSVM` (`ZD_PR_AUC={float(nys_row['ZD_PR_AUC']):.4f}`) pada `ZD_PR_AUC`, yaitu: {out_desc}. Peringkat teratas keseluruhan `ZD_PR_AUC` dipegang oleh **`{top_zd_model}`** (`{top_zd_pr:.4f}`)."
        )
    else:
        lines.append(
            f"4. **Evaluasi Objektif Peringkat `ZD_PR_AUC`**:\n"
            f"   - Tidak ada model lain yang melampaui kombinasi `IsolationForest` (`ZD_PR_AUC={float(if_row['ZD_PR_AUC']):.4f}`) dan `Nystroem_SGDOneClassSVM` (`ZD_PR_AUC={float(nys_row['ZD_PR_AUC']):.4f}`); peringkat teratas dipegang oleh **`{top_zd_model}`** (`{top_zd_pr:.4f}`)."
        )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== SKENARIO 6 (JALUR B — NON-PCA, 116 FITUR) v3 ===")

    # 1. Load config/scale PKL and verify 116 features
    cfg_path, cfg_desc = find_scale_or_config_pkl()
    cfg = joblib.load(cfg_path)
    expected_features = extract_feature_columns_from_cfg(cfg)
    print(f"[DATA] Config/Scale PKL: {cfg_path.name} ({cfg_desc}) | Jumlah fitur: {len(expected_features)}")
    assert len(expected_features) == EXPECTED_N_FEATURES, f"Diharapkan {EXPECTED_N_FEATURES} fitur, ditemukan {len(expected_features)}"

    # 2. Load preprocessed Train dataset (no refit, no PCA)
    df_train = pd.read_csv(TRAIN_CLEAN_CSV)
    train_feat_cols = [c for c in df_train.columns if c != "label"]
    assert train_feat_cols == expected_features, (
        "Jumlah/urutan 116 fitur pada data train tidak cocok dengan config/scale PKL!"
    )
    X_train = df_train[expected_features].to_numpy(dtype=np.float32)
    y_train = df_train["label"].to_numpy(dtype=int)
    print(
        f"[DATA] Train CSV: {TRAIN_CLEAN_CSV.name} | Dimensi full: {df_train.shape} | "
        f"X_train: {X_train.shape} | Normal(0): {int((y_train == 0).sum()):,} | Attack(1): {int((y_train == 1).sum()):,}"
    )

    # 3. Load Test dataset (prefer pre-transformed if present; else apply saved cfg without refitting)
    preproc_test_path = find_preprocessed_test_files()
    if preproc_test_path is not None:
        df_test = pd.read_csv(preproc_test_path)
        test_feat_cols = [c for c in df_test.columns if c in expected_features]
        assert test_feat_cols == expected_features, "Urutan 116 fitur test tidak cocok dengan config/scale PKL!"
        X_test = df_test[expected_features].to_numpy(dtype=np.float32)
        lbl_col = next(c for c in ("label", "labels", "attack_type") if c in df_test.columns)
        raw_labels_test = clean_label_series(df_test[lbl_col])
        print(f"[DATA] Preprocessed Test CSV: {preproc_test_path.name} | Dimensi: {df_test.shape} | X_test: {X_test.shape}")
    else:
        df_test_raw = pd.read_csv(TEST_RAW_LABELED_CSV)
        X_test, raw_labels_test = apply_saved_config_no_refit(df_test_raw, cfg)
        print(
            f"[DATA] Test Labeled CSV: {TEST_RAW_LABELED_CSV.name} | Dimensi mentah: {df_test_raw.shape} -> "
            f"X_test terverifikasi 116 fitur (tanpa refit): {X_test.shape}"
        )

    known_set = {str(x).strip().rstrip(".").lower() for x in cfg["known_attacks"]}
    y_test = (raw_labels_test != "normal").astype(int).to_numpy()
    is_zd = ((y_test == 1) & (~raw_labels_test.isin(known_set).to_numpy())).astype(bool)
    zd_mask = (y_test == 0) | is_zd
    n_normal_test = int((y_test == 0).sum())
    n_zd_test = int(is_zd.sum())
    n_known_test = int(((y_test == 1) & (~is_zd)).sum())
    print(
        f"[SLICE] Gabungan (seluruh test): {len(y_test):,} baris "
        f"(Normal={n_normal_test:,}, Known Attack={n_known_test:,}, Zero-Day Attack={n_zd_test:,})"
    )
    print(
        f"[SLICE] ZD ⊂ Gabungan (Normal + Zero-Day): {int(zd_mask.sum()):,} baris "
        f"(Normal={n_normal_test:,}, Zero-Day={n_zd_test:,})"
    )

    # 4. Resolve Scenario 1 params & save scenario6_params_used.json
    resolved_params, params_audit = resolve_model_parameters()
    params_json_path = OUT_DIR / "scenario6_params_used.json"
    params_json_path.write_text(json.dumps(params_audit, indent=2), encoding="utf-8")
    print(f"[PARAM] Tersimpan audit parameter ke: {params_json_path}")

    # 5. Load cache PKL if exists
    cache_bundle: Dict[str, Dict[str, Any]] = {}
    if CACHE_PKL.exists():
        loaded = joblib.load(CACHE_PKL)
        if isinstance(loaded, dict) and "models" in loaded:
            cache_bundle = loaded["models"]
            print(f"[CACHE] Cache v3 ditemukan ({len(cache_bundle)} entri): {CACHE_PKL.name}")

    updated_cache: Dict[str, Dict[str, Any]] = {}
    ram_methods: Dict[str, str] = {}
    score_train_dict: Dict[str, np.ndarray] = {}
    native_train_dict: Dict[str, np.ndarray] = {}

    for model_name in MODEL_ORDER:
        m_params = resolved_params[model_name]
        fit_rows_target = (
            min(OCSVM_MAX_SAMPLES, len(X_train))
            if (model_name == "OneClassSVM_RBF" and OCSVM_MAX_SAMPLES is not None)
            else (min(DBSCAN_MAX_SAMPLES, len(X_train)) if model_name == "DBSCAN_CoreDist" else len(X_train))
        )

        cached_entry = cache_bundle.get(model_name)
        cache_hit = (
            isinstance(cached_entry, dict)
            and cached_entry.get("params") == m_params
            and cached_entry.get("fit_rows") == fit_rows_target
            and cached_entry.get("n_features") == EXPECTED_N_FEATURES
            and "matched_threshold" in cached_entry
            and "train_norm_stats" in cached_entry
        )

        if cache_hit and cached_entry is not None:
            print(f"[CACHE HIT] {model_name}: memakai model terlatih dari {CACHE_PKL.name} (tanpa fit ulang)")
            entry = cached_entry
            if "train_scores" in entry and "train_native_preds" in entry:
                tr_scores = np.asarray(entry["train_scores"], dtype=np.float64)
                tr_native = np.asarray(entry["train_native_preds"], dtype=int)
            else:
                tr_scores, tr_native = compute_scores_and_native_preds(model_name, entry, X_train)
                entry["train_scores"] = tr_scores.astype(np.float32)
                entry["train_native_preds"] = tr_native.astype(np.uint8)
        else:
            if model_name == "OneClassSVM_RBF":
                if OCSVM_MAX_SAMPLES is not None and OCSVM_MAX_SAMPLES < len(X_train):
                    rng = np.random.default_rng(RANDOM_STATE)
                    sub_idx = rng.choice(len(X_train), size=OCSVM_MAX_SAMPLES, replace=False)
                    X_fit = X_train[sub_idx]
                else:
                    X_fit = X_train
                fit_rows = int(len(X_fit))

                def _fit_ocsvm() -> OneClassSVM:
                    return OneClassSVM(**m_params).fit(X_fit)

                fitted_obj, fit_time_s, peak_ram_mb, ram_method = measure_fit_with_memory(_fit_ocsvm)
                entry = {"model": fitted_obj, "nn_core": None}

            elif model_name == "DBSCAN_CoreDist":
                rng = np.random.default_rng(RANDOM_STATE)
                sub_idx = rng.choice(len(X_train), size=min(DBSCAN_MAX_SAMPLES, len(X_train)), replace=False)
                X_fit = X_train[sub_idx]
                fit_rows = int(len(X_fit))

                def _fit_dbscan_nn() -> Tuple[DBSCAN, NearestNeighbors, bool, int]:
                    db = DBSCAN(**m_params).fit(X_fit)
                    core_idx = db.core_sample_indices_
                    fallback_used = len(core_idx) == 0
                    if fallback_used:
                        print(
                            f"[WARN] DBSCAN_CoreDist: core_sample_indices_ kosong! Fallback ke seluruh {len(X_fit)} sampel fit."
                        )
                        core_pts = X_fit
                    else:
                        core_pts = db.components_
                    nn = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(core_pts)
                    return db, nn, fallback_used, int(len(core_pts))

                (db_obj, nn_obj, fb_used, n_core), fit_time_s, peak_ram_mb, ram_method = measure_fit_with_memory(_fit_dbscan_nn)
                print(f"[DBSCAN_CoreDist] Fit_Rows={fit_rows:,} | core_samples={n_core:,} | fallback={fb_used}")
                entry = {
                    "model": db_obj,
                    "nn_core": nn_obj,
                    "core_fallback": fb_used,
                    "n_core_samples": n_core,
                }

            else:
                fit_rows = int(len(X_train))

                def _fit_standard() -> Any:
                    if model_name == "IsolationForest":
                        return IsolationForest(**m_params).fit(X_train)
                    if model_name == "LOF_novelty":
                        return LocalOutlierFactor(**m_params).fit(X_train)
                    if model_name == "Nystroem_SGDOneClassSVM":
                        pipe = make_pipeline(
                            Nystroem(**m_params["nystroem"]),
                            SGDOneClassSVM(**m_params["sgdoneclasssvm"]),
                        )
                        return pipe.fit(X_train)
                    if model_name == "HBOS":
                        return HBOS(**m_params).fit(X_train)
                    if model_name == "ECOD":
                        return ECOD(**m_params).fit(X_train)
                    if model_name == "COPOD":
                        return COPOD(**m_params).fit(X_train)
                    raise ValueError(f"Model tidak dikenal: {model_name}")

                fitted_obj, fit_time_s, peak_ram_mb, ram_method = measure_fit_with_memory(_fit_standard)
                entry = {"model": fitted_obj, "nn_core": None}

            entry["params"] = m_params
            entry["fit_rows"] = fit_rows
            entry["n_features"] = EXPECTED_N_FEATURES
            entry["fit_stats"] = {
                "Fit_Rows": int(fit_rows),
                "Fit_Time_s": r4(fit_time_s),
                "Fit_PeakRAM_MB": r4(peak_ram_mb),
                "RAM_Method": ram_method,
            }

            print(
                f"[FIT] {model_name} | Fit_Rows={fit_rows:,} | Fit_Time={fit_time_s:.4f}s | "
                f"PeakRAM={peak_ram_mb:.4f} MB ({ram_method})"
            )

            tr_scores, tr_native = compute_scores_and_native_preds(model_name, entry, X_train)
            matched_thresh = float(np.quantile(tr_scores, 1.0 - TARGET_ANOMALY_RATE))
            p1, p99 = float(np.percentile(tr_scores, 1)), float(np.percentile(tr_scores, 99))
            entry["matched_threshold"] = matched_thresh
            entry["train_norm_stats"] = {"p1": p1, "p99": p99}
            entry["train_scores"] = tr_scores.astype(np.float32)
            entry["train_native_preds"] = tr_native.astype(np.uint8)

        ram_methods[model_name] = str(entry["fit_stats"]["RAM_Method"])
        score_train_dict[model_name] = tr_scores
        native_train_dict[model_name] = tr_native
        updated_cache[model_name] = entry

    joblib.dump({"models": updated_cache, "feature_columns": expected_features}, CACHE_PKL)
    print(f"[CACHE] Model terlatih, NearestNeighbors, ambang MatchedRate & statistik norm tersimpan ke: {CACHE_PKL.name}")

    # 6. Inference on Test + Evaluate 3 conditions x 2 threshold modes
    pred_table = pd.DataFrame({
        "row_id": np.arange(len(X_test), dtype=int),
        "attack_type": raw_labels_test.to_numpy(),
        "y_true": y_test.astype(int),
        "is_zeroday": is_zd.astype(int),
    })

    score_test_dict: Dict[str, np.ndarray] = {}
    native_test_dict: Dict[str, np.ndarray] = {}
    matched_test_dict: Dict[str, np.ndarray] = {}
    norm_test_dict: Dict[str, np.ndarray] = {}
    summary_rows: List[Dict[str, Any]] = []

    for model_name in MODEL_ORDER:
        entry = updated_cache[model_name]
        fit_stats = entry["fit_stats"]
        matched_thresh = float(entry["matched_threshold"])
        p1 = float(entry["train_norm_stats"]["p1"])
        p99 = float(entry["train_norm_stats"]["p99"])

        t0 = time.perf_counter()
        te_scores, te_native = compute_scores_and_native_preds(model_name, entry, X_test)
        infer_time_s = r4(time.perf_counter() - t0)

        tr_scores = score_train_dict[model_name]
        tr_native = native_train_dict[model_name]
        tr_matched = (tr_scores > matched_thresh).astype(int)
        te_matched = (te_scores > matched_thresh).astype(int)

        score_test_dict[model_name] = te_scores
        native_test_dict[model_name] = te_native
        matched_test_dict[model_name] = te_matched
        norm_scores_te = robust_unit_scale_from_stats(te_scores, p1, p99)
        norm_test_dict[model_name] = norm_scores_te

        pred_table[f"{model_name}_score"] = np.round(te_scores.astype(np.float64), 6)
        pred_table[f"{model_name}_pred_native"] = te_native.astype(int)
        pred_table[f"{model_name}_pred_matched"] = te_matched.astype(int)

        print(
            f"[INFER] {model_name} | Infer_Time={infer_time_s:.4f}s | "
            f"Native_Rate={float(np.mean(te_native)):.4f} | MatchedRate={float(np.mean(te_matched)):.4f} "
            f"(Thresh={matched_thresh:.4f})"
        )

        for mode_name, tr_p, te_p in [
            ("MatchedRate", tr_matched, te_matched),
            ("Native", tr_native, te_native),
        ]:
            tr_m = eval_binary_slice(y_train, tr_scores, tr_p)
            zd_m = eval_binary_slice(y_test[zd_mask], te_scores[zd_mask], te_p[zd_mask])
            all_m = eval_binary_slice(y_test, te_scores, te_p)

            row: Dict[str, Any] = {
                "Model": model_name,
                "Threshold_Mode": mode_name,
                "MatchedRate_Threshold": r4(matched_thresh),
                "Fit_Rows": int(fit_stats["Fit_Rows"]),
                "Fit_Time_s": r4(fit_stats["Fit_Time_s"]),
                "Fit_PeakRAM_MB": r4(fit_stats["Fit_PeakRAM_MB"]),
                "Infer_Time_s": infer_time_s,
                "Pred_Anomaly_Rate": r4(all_m["Pred_Anomaly_Rate"]),
                "Delta_PR_AUC": r4(zd_m["PR_AUC"] - tr_m["PR_AUC"]),
                "Delta_F1": r4(zd_m["F1"] - tr_m["F1"]),
            }
            for k, v in tr_m.items():
                row[f"Train_{k}"] = v
            for k, v in zd_m.items():
                row[f"ZD_{k}"] = v
            for k, v in all_m.items():
                row[f"Gabungan_{k}"] = v

            summary_rows.append(row)

    matched_cols_pred = [f"{m}_pred_matched" for m in MODEL_ORDER]
    pred_table["vote_count"] = pred_table[matched_cols_pred].sum(axis=1).astype(int)
    pred_table["mean_norm_score"] = np.round(
        np.mean(np.vstack([norm_test_dict[m] for m in MODEL_ORDER]), axis=0).astype(np.float64),
        6,
    )
    pred_csv_path = OUT_DIR / "scenario6_test_predictions_non_pca.csv"
    pred_table.to_csv(pred_csv_path, index=False)
    print(f"[EXPORT] Test predictions tersimpan ke: {pred_csv_path.name}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df["_mode_ord"] = summary_df["Threshold_Mode"].map({"MatchedRate": 0, "Native": 1})
    summary_df = (
        summary_df.sort_values(["_mode_ord", "ZD_PR_AUC"], ascending=[True, False])
        .drop(columns=["_mode_ord"])
        .reset_index(drop=True)
    )
    summary_csv_path = OUT_DIR / "scenario6_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"[EXPORT] Ringkasan metrik tersimpan ke: {summary_csv_path.name}")

    # 7. Zero-day recall by attack type (Native & MatchedRate for 8 models)
    zd_attacks = sorted(raw_labels_test[is_zd].unique().tolist())
    zd_rows: List[Dict[str, Any]] = []
    for atk in zd_attacks:
        atk_mask = (raw_labels_test == atk).to_numpy()
        r: Dict[str, Any] = {"attack_type": str(atk), "count": int(atk_mask.sum())}
        for m_name in MODEL_ORDER:
            r[f"{m_name}_Native"] = r4(np.mean(native_test_dict[m_name][atk_mask]))
            r[f"{m_name}_MatchedRate"] = r4(np.mean(matched_test_dict[m_name][atk_mask]))
        zd_rows.append(r)

    zd_df = pd.DataFrame(zd_rows).sort_values("count", ascending=False).reset_index(drop=True)
    zd_csv_path = OUT_DIR / "scenario6_zeroday_by_attack.csv"
    zd_df.to_csv(zd_csv_path, index=False)
    print(f"[EXPORT] Zero-day per serangan tersimpan ke: {zd_csv_path.name}")

    # 8. Critical Markdown report (manual formatting, no tabulate)
    summary_md_text = build_summary_markdown(
        summary_df=summary_df,
        zd_df=zd_df,
        params_audit=params_audit,
        train_shape=df_train.shape,
        test_shape=X_test.shape,
        n_normal_test=n_normal_test,
        n_known_test=n_known_test,
        n_zd_test=n_zd_test,
        ram_methods=ram_methods,
    )
    summary_md_path = OUT_DIR / "scenario6_summary.md"
    summary_md_path.write_text(summary_md_text, encoding="utf-8")
    print(f"[EXPORT] Laporan Markdown tersimpan ke: {summary_md_path.name}")

    # 9. 6 Charts @ 300 DPI
    generate_all_plots(
        summary_df=summary_df,
        zd_df=zd_df,
        pred_table=pred_table,
        score_train_dict=score_train_dict,
        score_test_dict=score_test_dict,
        matched_preds_test=matched_test_dict,
        norm_test_dict=norm_test_dict,
        y_train=y_train,
        y_test=y_test,
        is_zd=is_zd,
        zd_mask=zd_mask,
        out_dir=OUT_DIR,
    )
    print(f"[PLOT] Seluruh 6 grafik PNG 300 DPI tersimpan di: {OUT_DIR}")

    print("\n=== RINGKASAN MODE MATCHEDRATE (URUT ZD_PR_AUC) ===")
    cols_show = [
        "Model", "Fit_Rows", "Fit_Time_s", "Fit_PeakRAM_MB", "Infer_Time_s",
        "Train_PR_AUC", "ZD_PR_AUC", "Gabungan_PR_AUC", "Delta_PR_AUC",
        "Train_F1", "ZD_F1", "Gabungan_F1", "Delta_F1",
        "ZD_Recall", "ZD_FPR", "ZD_ROC_AUC",
    ]
    print(summary_df[summary_df["Threshold_Mode"] == "MatchedRate"][cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
