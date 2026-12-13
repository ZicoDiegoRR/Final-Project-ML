from pathlib import Path
import time
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    adjusted_mutual_info_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Sesuaikan nama file di folder data/ jika berbeda
DEDUP_FILE = DATA_DIR / "kddcup99_10_percent_dedup.csv"
DUP_FILE = DATA_DIR / "kddcup99_10_percent_with_dup.csv"

SEEDS = [42, 100, 2024, 777, 999]
SUBSAMPLE_SIZE = 15000  # Sampel stratified untuk model berat (Agglomerative, DBSCAN, LOF)
DROP_EXTRA = ["occurence"]  # Kosongkan [] jika ingin menyertakan kolom occurence


def load_and_preprocess(csv_path: Path):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])

    if "labels" in df.columns:
        s_lbl = df["labels"]
        if pd.api.types.is_numeric_dtype(s_lbl):
            y_bin = s_lbl.astype(int).values
        else:
            cleaned = (
                s_lbl.astype(str)
                .str.replace(r"^b'|'$", "", regex=True)
                .str.rstrip(".")
            )
            y_bin = (cleaned != "normal").astype(int).values
    elif "y_binary" in df.columns:
        y_bin = df["y_binary"].astype(int).values
    else:
        raise ValueError(f"Kolom label ('labels' atau 'y_binary') tidak ditemukan di {csv_path}")

    drop_cols = [c for c in ["labels", "y_binary", "y_multi", *DROP_EXTRA] if c in df.columns]
    X_raw = df.drop(columns=drop_cols)

    cat_cols = [c for c in ["protocol_type", "service", "flag"] if c in X_raw.columns]
    for c in cat_cols:
        X_raw[c] = (
            X_raw[c]
            .astype(str)
            .str.replace(r"^b'|'$", "", regex=True)
            .str.rstrip(".")
        )

    X_enc = pd.get_dummies(X_raw, columns=cat_cols, drop_first=False)

    t0 = time.perf_counter()
    X_scaled = StandardScaler().fit_transform(X_enc).astype(np.float32)
    prep_time = time.perf_counter() - t0
    return X_scaled, y_bin, prep_time


def cluster_to_binary_pred(labels: np.ndarray) -> np.ndarray:
    """Petakan cluster terbesar sebagai normal (0) dan sisanya (termasuk noise -1) sebagai serangan (1)."""
    uniq, counts = np.unique(labels, return_counts=True)
    if len(uniq) <= 1:
        return np.zeros(len(labels), dtype=int)
    normal_cluster = uniq[np.argmax(counts)]
    return (labels != normal_cluster).astype(int)


def eval_clustering(X, labels, y_bin, seed, sample_sil=10000):
    uniq = set(labels)
    n_clusters = len(uniq - {-1}) if -1 in uniq else len(uniq)
    noise_pct = float(np.mean(labels == -1) * 100) if -1 in uniq else 0.0

    sil = db = ch = np.nan
    valid_idx = labels != -1 if -1 in uniq else np.ones(len(labels), dtype=bool)
    X_v, lbl_v = X[valid_idx], labels[valid_idx]

    if len(np.unique(lbl_v)) >= 2 and len(lbl_v) > len(np.unique(lbl_v)):
        try:
            n_s = min(sample_sil, len(X_v))
            sil = silhouette_score(X_v, lbl_v, sample_size=n_s, random_state=seed)
            db = davies_bouldin_score(X_v, lbl_v)
            ch = calinski_harabasz_score(X_v, lbl_v)
        except Exception:
            pass

    y_pred_bin = cluster_to_binary_pred(labels)
    det = eval_binary_metrics(y_bin, y_pred_bin, scores=None)

    return {
        "n_clusters": n_clusters,
        "noise_pct": round(noise_pct, 4),
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
        "ari_bin": adjusted_rand_score(y_bin, labels),
        "ami_bin": adjusted_mutual_info_score(y_bin, labels),
        **det,
    }


def eval_binary_metrics(y_bin, y_pred_bin, scores=None):
    cm = confusion_matrix(y_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    out = {
        "precision": precision_score(y_bin, y_pred_bin, zero_division=0),
        "recall": recall_score(y_bin, y_pred_bin, zero_division=0),
        "f1_bin": f1_score(y_bin, y_pred_bin, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if scores is not None and len(np.unique(y_bin)) == 2:
        out["roc_auc"] = roc_auc_score(y_bin, scores)
        out["pr_auc"] = average_precision_score(y_bin, scores)
    return out


def get_stratified_sample(X, y, size, seed):
    if len(X) <= size:
        return X, y
    sss = StratifiedShuffleSplit(n_splits=1, test_size=size, random_state=seed)
    _, idx = next(sss.split(X, y))
    return X[idx], y[idx]


def run_tuning(X_scaled, y_bin, dataset_tag):
    X_sub, y_sub = get_stratified_sample(X_scaled, y_bin, SUBSAMPLE_SIZE, seed=42)
    rows = []

    # 1. K-Means
    for k in [2, 3, 5]:
        t0 = time.perf_counter()
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        model.fit(X_scaled)
        t1 = time.perf_counter()
        lbl = model.predict(X_scaled)
        t2 = time.perf_counter()
        rows.append({
            "dataset": dataset_tag, "model": "KMeans", "param": f"n_clusters={k}",
            "fit_time_s": t1 - t0, "score_time_s": t2 - t1, "total_time_s": t2 - t0,
            **eval_clustering(X_scaled, lbl, y_bin, 42),
        })

    # 2. GMM
    for comp in [2, 4]:
        t0 = time.perf_counter()
        gmm = GaussianMixture(n_components=comp, covariance_type="diag", max_iter=80, random_state=42)
        gmm.fit(X_scaled)
        t1 = time.perf_counter()
        lbl = gmm.predict(X_scaled)
        t2 = time.perf_counter()
        rows.append({
            "dataset": dataset_tag, "model": "GMM", "param": f"n_components={comp}",
            "fit_time_s": t1 - t0, "score_time_s": t2 - t1, "total_time_s": t2 - t0,
            **eval_clustering(X_scaled, lbl, y_bin, 42),
        })

    # 3. Isolation Forest
    for n_est in [50, 100]:
        t0 = time.perf_counter()
        iso = IsolationForest(n_estimators=n_est, max_samples=10000, contamination="auto", random_state=42, n_jobs=-1)
        iso.fit(X_scaled)
        t1 = time.perf_counter()
        sc = -iso.decision_function(X_scaled)
        pr = (iso.predict(X_scaled) == -1).astype(int)
        t2 = time.perf_counter()
        rows.append({
            "dataset": dataset_tag, "model": "IsolationForest", "param": f"n_estimators={n_est}",
            "fit_time_s": t1 - t0, "score_time_s": t2 - t1, "total_time_s": t2 - t0,
            "ari_bin": adjusted_rand_score(y_bin, pr),
            "ami_bin": adjusted_mutual_info_score(y_bin, pr),
            **eval_binary_metrics(y_bin, pr, sc),
        })

    # 4. Agglomerative (sampel stratified)
    for k in [2, 4]:
        t0 = time.perf_counter()
        lbl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_sub)
        t1 = time.perf_counter()
        rows.append({
            "dataset": dataset_tag, "model": "Agglomerative_strat", "param": f"n_clusters={k}",
            "fit_time_s": t1 - t0, "score_time_s": 0.0, "total_time_s": t1 - t0,
            **eval_clustering(X_sub, lbl, y_sub, 42),
        })

    # 5. DBSCAN (sampel stratified)
    for eps, ms in [(1.5, 10), (3.0, 10)]:
        t0 = time.perf_counter()
        lbl = DBSCAN(eps=eps, min_samples=ms, n_jobs=-1).fit_predict(X_sub)
        t1 = time.perf_counter()
        rows.append({
            "dataset": dataset_tag, "model": "DBSCAN_strat", "param": f"eps={eps},min_samples={ms}",
            "fit_time_s": t1 - t0, "score_time_s": 0.0, "total_time_s": t1 - t0,
            **eval_clustering(X_sub, lbl, y_sub, 42),
        })

    # 6. LOF (sampel stratified)
    for nn in [10, 20]:
        t0 = time.perf_counter()
        lof = LocalOutlierFactor(n_neighbors=nn, n_jobs=-1)
        pr = (lof.fit_predict(X_sub) == -1).astype(int)
        sc = -lof.negative_outlier_factor_
        t1 = time.perf_counter()
        rows.append({
            "dataset": dataset_tag, "model": "LOF_strat", "param": f"n_neighbors={nn}",
            "fit_time_s": t1 - t0, "score_time_s": 0.0, "total_time_s": t1 - t0,
            "ari_bin": adjusted_rand_score(y_sub, pr),
            "ami_bin": adjusted_mutual_info_score(y_sub, pr),
            **eval_binary_metrics(y_sub, pr, sc),
        })

    return pd.DataFrame(rows)


def pick_best_params(tune_df: pd.DataFrame):
    """Pilih parameter terbaik per model berdasarkan F1/ARI tertinggi."""
    best = {}
    for model_name, grp in tune_df.groupby("model"):
        metric_col = "f1_bin" if grp["f1_bin"].notna().any() else "ari_bin"
        best_row = grp.sort_values(metric_col, ascending=False).iloc[0]
        best[model_name] = best_row["param"]
    return best


def run_stability_5seeds(X_scaled, y_bin, dataset_tag, best_params):
    km_k = int(best_params.get("KMeans", "n_clusters=2").split("=")[1])
    gmm_c = int(best_params.get("GMM", "n_components=2").split("=")[1])
    iso_est = int(best_params.get("IsolationForest", "n_estimators=100").split("=")[1])
    agg_k = int(best_params.get("Agglomerative_strat", "n_clusters=2").split("=")[1])
    db_parts = dict(p.split("=") for p in best_params.get("DBSCAN_strat", "eps=3.0,min_samples=10").split(","))
    db_eps, db_ms = float(db_parts["eps"]), int(db_parts["min_samples"])
    lof_nn = int(best_params.get("LOF_strat", "n_neighbors=20").split("=")[1])

    stab_rows = []
    for seed in SEEDS:
        X_sub, y_sub = get_stratified_sample(X_scaled, y_bin, SUBSAMPLE_SIZE, seed=seed)

        t0 = time.perf_counter()
        km = KMeans(n_clusters=km_k, n_init=10, random_state=seed).fit(X_scaled)
        t1 = time.perf_counter()
        lbl_km = km.predict(X_scaled)
        t2 = time.perf_counter()
        stab_rows.append({
            "dataset": dataset_tag, "seed": seed, "model": "KMeans_full",
            "fit_time_s": t1 - t0, "score_time_s": t2 - t1, "total_time_s": t2 - t0,
            **eval_clustering(X_scaled, lbl_km, y_bin, seed),
        })

        t0 = time.perf_counter()
        gmm = GaussianMixture(n_components=gmm_c, covariance_type="diag", max_iter=80, random_state=seed).fit(X_scaled)
        t1 = time.perf_counter()
        lbl_gmm = gmm.predict(X_scaled)
        t2 = time.perf_counter()
        stab_rows.append({
            "dataset": dataset_tag, "seed": seed, "model": "GMM_full",
            "fit_time_s": t1 - t0, "score_time_s": t2 - t1, "total_time_s": t2 - t0,
            **eval_clustering(X_scaled, lbl_gmm, y_bin, seed),
        })

        t0 = time.perf_counter()
        iso = IsolationForest(n_estimators=iso_est, max_samples=10000, random_state=seed, n_jobs=-1).fit(X_scaled)
        t1 = time.perf_counter()
        sc_iso = -iso.decision_function(X_scaled)
        pr_iso = (iso.predict(X_scaled) == -1).astype(int)
        t2 = time.perf_counter()
        stab_rows.append({
            "dataset": dataset_tag, "seed": seed, "model": "IsolationForest_full",
            "fit_time_s": t1 - t0, "score_time_s": t2 - t1, "total_time_s": t2 - t0,
            "ari_bin": adjusted_rand_score(y_bin, pr_iso),
            "ami_bin": adjusted_mutual_info_score(y_bin, pr_iso),
            **eval_binary_metrics(y_bin, pr_iso, sc_iso),
        })

        t0 = time.perf_counter()
        lbl_agg = AgglomerativeClustering(n_clusters=agg_k, linkage="ward").fit_predict(X_sub)
        t1 = time.perf_counter()
        stab_rows.append({
            "dataset": dataset_tag, "seed": seed, "model": "Agglomerative_strat",
            "fit_time_s": t1 - t0, "score_time_s": 0.0, "total_time_s": t1 - t0,
            **eval_clustering(X_sub, lbl_agg, y_sub, seed),
        })

        t0 = time.perf_counter()
        lbl_db = DBSCAN(eps=db_eps, min_samples=db_ms, n_jobs=-1).fit_predict(X_sub)
        t1 = time.perf_counter()
        stab_rows.append({
            "dataset": dataset_tag, "seed": seed, "model": "DBSCAN_strat",
            "fit_time_s": t1 - t0, "score_time_s": 0.0, "total_time_s": t1 - t0,
            **eval_clustering(X_sub, lbl_db, y_sub, seed),
        })

        t0 = time.perf_counter()
        lof = LocalOutlierFactor(n_neighbors=lof_nn, n_jobs=-1)
        pr_lof = (lof.fit_predict(X_sub) == -1).astype(int)
        sc_lof = -lof.negative_outlier_factor_
        t1 = time.perf_counter()
        stab_rows.append({
            "dataset": dataset_tag, "seed": seed, "model": "LOF_strat",
            "fit_time_s": t1 - t0, "score_time_s": 0.0, "total_time_s": t1 - t0,
            "ari_bin": adjusted_rand_score(y_sub, pr_lof),
            "ami_bin": adjusted_mutual_info_score(y_sub, pr_lof),
            **eval_binary_metrics(y_sub, pr_lof, sc_lof),
        })

        print(f"[{dataset_tag}] Seed {seed} selesai.")

    return pd.DataFrame(stab_rows)


def main():
    datasets = []
    if DEDUP_FILE.exists():
        datasets.append(("tanpa_duplikat", DEDUP_FILE))
    if DUP_FILE.exists():
        datasets.append(("dengan_duplikat", DUP_FILE))

    if not datasets:
        raise FileNotFoundError(f"Tidak ada file dataset ditemukan di {DATA_DIR}")

    all_tune = []
    all_stab = []

    for tag, path in datasets:
        X_scaled, y_bin, prep_time = load_and_preprocess(path)
        print(f"\n=== [{tag}] Shape: {X_scaled.shape} | Preprocess: {prep_time:.2f}s ===")

        tune_df = run_tuning(X_scaled, y_bin, tag)
        best_params = pick_best_params(tune_df)
        print("Parameter terpilih:", best_params)

        stab_df = run_stability_5seeds(X_scaled, y_bin, tag, best_params)
        all_tune.append(tune_df)
        all_stab.append(stab_df)

    final_tune = pd.concat(all_tune, ignore_index=True)
    final_stab = pd.concat(all_stab, ignore_index=True)

    final_tune.to_csv(OUT_DIR / "skenario3_tuning.csv", index=False)
    final_stab.to_csv(OUT_DIR / "skenario3_stability_5seeds.csv", index=False)

    num_cols = [c for c in final_stab.select_dtypes(include=[np.number]).columns if c != "seed"]
    summary = final_stab.groupby(["dataset", "model"])[num_cols].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT_DIR / "skenario3_stability_summary.csv")

    print("\n=== RINGKASAN STABILITAS (MEAN & STD) ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()