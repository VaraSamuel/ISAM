# backend/app/pipeline.py
import os
import json
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import find_peaks, peak_prominences
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, fcluster


# Plotting long traces can get heavy; downsample for plotting only.
MAX_PLOT_POINTS = 2000


# -----------------------------
# URLs for artifacts served by FastAPI StaticFiles
# -----------------------------
def _artifact_url(run_id: str, rel_path: str) -> str:
    return f"/artifacts/{run_id}/{rel_path}".replace("\\", "/")


def _load_json(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, "r") as f:
        return json.load(f)


def _save_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# -----------------------------
# Time window helper (DYNAMIC: no fixed cap)
# -----------------------------
def _apply_time_window(
    X: np.ndarray,
    t: np.ndarray,
    t_start: float,
    t_end: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Apply a [t_start, t_end] time window, dynamically clamped to the data.

    Rules:
      - t_start >= 0
      - if t_end is None or < 0 => t_end = t[-1]
      - t_end <= t[-1]
      - ensure t_end >= t_start
      - if mask empty, return full arrays (better than empty)

    Returns:
      (Xw, tw, t_max_full, t_max_window)
    """
    if t.size == 0:
        return X, t, 0.0, 0.0

    t_max_full = float(t[-1])

    t_start = float(max(0.0, float(t_start)))

    if t_end is None or float(t_end) < 0:
        t_end = t_max_full
    else:
        t_end = float(t_end)
        t_end = min(t_end, t_max_full)

    t_end = float(max(t_start, t_end))

    mask = (t >= t_start) & (t <= t_end)
    if not np.any(mask):
        # no overlap → return full arrays (better than empty)
        return X, t, t_max_full, t_max_full

    tw = t[mask]
    t_max_window = float(tw[-1]) if tw.size else 0.0
    return X[:, mask], tw, t_max_full, t_max_window


# -----------------------------
# Excel -> traces
# -----------------------------
def read_excel_fast(path: str) -> pd.DataFrame:
    """pandas' default reader (openpyxl) parses the whole workbook as XML in
    pure Python, which is the single biggest cost in a run (~5s for a real
    ~2400-row file — profiled, not guessed). calamine is a Rust-based reader
    that's a drop-in replacement for .xlsx/.xls and produces an identical
    DataFrame, just ~13x faster in testing against real data.

    header=None so every row/column is returned as raw data — the caller
    (prepare_trace_dataframe) needs to inspect the literal first row/column
    itself to tell a raw ImageJ export apart from an already-cleaned sheet;
    pandas' default header=0 would silently eat a real data row on the
    latter."""
    return pd.read_excel(path, engine="calamine", header=None)


def _numeric_fraction(s: pd.Series) -> float:
    return float(pd.to_numeric(s, errors="coerce").notna().mean())


def _is_arithmetic_index(s: pd.Series) -> bool:
    """True if s is a constant-step sequence (e.g. ImageJ's leading frame
    index 1,2,3,...N) — a labeling column, not a signal."""
    vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    if len(vals) < 3 or np.isnan(vals).any():
        return False
    diffs = np.diff(vals)
    return bool(np.allclose(diffs, diffs[0]) and diffs[0] != 0)


def prepare_trace_dataframe(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Accepts either shape the lab actually produces:
      (a) a raw ImageJ "Multi Measure" export — one row per time frame, one
          column per ROI/neuron, a text header row of column labels
          ("Mean1", "Mean2", ...), and a leading frame-index column — or
      (b) an already-prepared sheet — one row per neuron, one column per
          time point, no header, no index column (this is what the rest of
          the pipeline has always assumed).
    Detects which one it got and returns a clean numeric DataFrame in shape
    (b) — neurons as rows, time as columns — plus a dict describing what was
    auto-stripped/transposed, so a run's provenance is visible in its
    summary rather than silently assumed.
    """
    info: Dict[str, Any] = {"header_row_removed": False, "index_col_removed": False, "transposed": False}
    df = df_raw.copy()

    # A text header row ("Mean1", "Mean2", ...) is the one unambiguous sign
    # this is a raw ImageJ export rather than an already-prepared sheet —
    # ImageJ's own orientation is time-as-rows, so this is also what decides
    # whether to transpose below.
    if df.shape[0] > 1 and _numeric_fraction(df.iloc[0]) < 0.5:
        df = df.iloc[1:].reset_index(drop=True)
        info["header_row_removed"] = True
        info["transposed"] = True

    # A leading index/label column (ImageJ's frame-number column, or a
    # non-numeric "Label" column) is stripped independently of the above.
    if df.shape[1] > 1:
        first_col = df.iloc[:, 0]
        if _numeric_fraction(first_col) < 0.5 or _is_arithmetic_index(first_col):
            df = df.iloc[:, 1:].reset_index(drop=True)
            info["index_col_removed"] = True

    if info["transposed"]:
        df = df.T.reset_index(drop=True)

    df.columns = range(df.shape[1])
    return df, info


def extract_traces_from_excel(df: pd.DataFrame, dt: float = 1.0) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """Returns (X, t, df_clean, import_info). df_clean is neurons-as-rows,
    time-as-columns and row-aligned with X — callers should use it (not the
    original df) for anything downstream that indexes by neuron, since a
    detected raw-ImageJ import gets transposed/stripped here."""
    df_clean, import_info = prepare_trace_dataframe(df)

    X = df_clean.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    T = X.shape[1]
    t = np.arange(T, dtype=float) * float(dt)
    return X, t, df_clean, import_info


# -----------------------------
# GLOBAL (whole-recording) z-score reference
# -----------------------------
def _compute_global_z_stats(X_full: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-neuron mean/std over the ENTIRE recording (all timepoints).
    Returns vectors length N.
    """
    if X_full.size == 0:
        return np.zeros((X_full.shape[0],), dtype=float), np.ones((X_full.shape[0],), dtype=float)

    mu = X_full.mean(axis=1).astype(float)
    sd = X_full.std(axis=1).astype(float)
    sd = np.maximum(sd, float(eps))
    return mu, sd


def _zscore_global_segment(Xw: np.ndarray, mu_global: np.ndarray, sd_global: np.ndarray) -> np.ndarray:
    """
    Global z-score of the WINDOW segment Xw using whole-recording mu/sd.
    """
    return (Xw - mu_global[:, None]) / sd_global[:, None]


# -----------------------------
# Activity metrics
# -----------------------------
def _compute_window_metrics(
    Xw: np.ndarray,
    t: np.ndarray,
    *,
    mu_global: np.ndarray,
    sd_global: np.ndarray,
    baseline_frac: float = 0.1,
    min_peaks: int = 1,
) -> Dict[str, np.ndarray]:
    """
    Compute per-cell metrics inside the window.

    max_z is GLOBAL (whole-recording) z-score max within the window.
    """
    N, T = Xw.shape
    if T == 0:
        zeros = np.zeros(N, dtype=float)
        return {
            "max_z": zeros,
            "auc": zeros,
            "mean_over_baseline": zeros,
            "prominence": zeros,
            "n_peaks": zeros,
        }

    baseline_frac = float(np.clip(baseline_frac, 0.01, 0.9))
    bT = max(1, int(np.floor(T * baseline_frac)))
    baseline = Xw[:, :bT].mean(axis=1, keepdims=True)

    Xrel = Xw - baseline

    Xz = _zscore_global_segment(Xw, mu_global=mu_global, sd_global=sd_global)
    max_z = Xz.max(axis=1)

    auc = np.trapz(Xrel, t, axis=1)
    mean_over_baseline = Xrel.mean(axis=1)

    prominence = np.zeros(N, dtype=float)
    n_peaks_vec = np.zeros(N, dtype=float)

    for i in range(N):
        y = Xrel[i]
        peaks, _ = find_peaks(y)
        n_peaks_vec[i] = float(len(peaks))
        if len(peaks) >= int(min_peaks):
            proms = peak_prominences(y, peaks)[0]
            prominence[i] = float(proms.max()) if len(proms) else 0.0
        else:
            prominence[i] = 0.0

    return {
        "max_z": max_z.astype(float),
        "auc": auc.astype(float),
        "mean_over_baseline": mean_over_baseline.astype(float),
        "prominence": prominence.astype(float),
        "n_peaks": n_peaks_vec.astype(float),
    }


def _total_time_sec_above_z(
    Xw: np.ndarray,
    z_thresh: float,
    dt: float,
    *,
    mu_global: np.ndarray,
    sd_global: np.ndarray,
) -> np.ndarray:
    """
    Per neuron, compute TOTAL time (sec) where GLOBAL z >= z_thresh.
    NOT necessarily continuous. This matches your Excel logic.
    """
    N, T = Xw.shape
    if T == 0:
        return np.zeros(N, dtype=float)

    Xz = _zscore_global_segment(Xw, mu_global=mu_global, sd_global=sd_global)
    above = Xz >= float(z_thresh)
    return above.sum(axis=1).astype(float) * float(dt)


def _active_mask_from_metrics(
    *,
    metrics: Dict[str, np.ndarray],
    activity_method: str,
    z_thresh: float,
    auc_thresh: float,
    mean_thresh: float,
    prom_thresh: float,
    min_peaks: int,
    Xw: Optional[np.ndarray] = None,
    dt: float = 1.0,
    min_above_sec: float = 10.0,
    mu_global: Optional[np.ndarray] = None,
    sd_global: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (active_mask, duration_like_sec).

    IMPORTANT:
      - z_duration now uses TOTAL time above threshold (not necessarily continuous),
        matching your Excel behavior.
      - Returned duration_like_sec is total_above_sec for z_duration.
    """
    method = (activity_method or "max_z").strip().lower()

    max_z = metrics["max_z"]
    auc = metrics["auc"]
    mean_over_baseline = metrics["mean_over_baseline"]
    prom = metrics["prominence"]
    n_peaks = metrics["n_peaks"]

    duration_like_sec = np.zeros_like(max_z, dtype=float)

    if method == "z_duration":
        if Xw is None or mu_global is None or sd_global is None:
            # fallback if we can't compute time-above correctly
            return (max_z >= float(z_thresh)), duration_like_sec

        total_above_sec = _total_time_sec_above_z(
            Xw,
            z_thresh=float(z_thresh),
            dt=float(dt),
            mu_global=mu_global,
            sd_global=sd_global,
        )
        active = total_above_sec >= float(min_above_sec)
        return active, total_above_sec

    if method == "max_z":
        return (max_z >= float(z_thresh)), duration_like_sec

    if method == "auc":
        return (auc >= float(auc_thresh)), duration_like_sec

    if method == "mean_over_baseline":
        return (mean_over_baseline >= float(mean_thresh)), duration_like_sec

    if method == "prominence":
        return ((prom >= float(prom_thresh)) & (n_peaks >= float(min_peaks))), duration_like_sec

    if method == "composite":
        dur_ok = np.zeros_like(max_z, dtype=bool)
        if Xw is not None and mu_global is not None and sd_global is not None and float(min_above_sec) > 0:
            duration_like_sec = _total_time_sec_above_z(
                Xw,
                z_thresh=float(z_thresh),
                dt=float(dt),
                mu_global=mu_global,
                sd_global=sd_global,
            )
            dur_ok = duration_like_sec >= float(min_above_sec)

        active = (
            (max_z >= float(z_thresh)) |
            (auc >= float(auc_thresh)) |
            (mean_over_baseline >= float(mean_thresh)) |
            ((prom >= float(prom_thresh)) & (n_peaks >= float(min_peaks))) |
            dur_ok
        )
        return active, duration_like_sec

    return (max_z >= float(z_thresh)), duration_like_sec


# -----------------------------
# Plot helpers
# -----------------------------
def _robust_ylim(Xc: np.ndarray) -> Tuple[float, float]:
    hi = float(np.percentile(Xc, 99.5)) if Xc.size else 1.0
    if hi <= 0:
        hi = float(np.max(Xc)) if Xc.size else 1.0
    return 0.0, max(hi * 1.08, 1.0)


def _downsample_for_plot(t: np.ndarray, Xc: np.ndarray, max_points: int = MAX_PLOT_POINTS) -> Tuple[np.ndarray, np.ndarray]:
    """
    Downsample along time axis for plotting only.
    Keeps shapes: t_ds [T'], Xc_ds [N, T'].
    """
    if t.size <= max_points or Xc.shape[1] <= max_points:
        return t, Xc

    idx = np.linspace(0, t.size - 1, max_points).astype(int)
    return t[idx], Xc[:, idx]


def plot_all_traces_png(Xc: np.ndarray, t: np.ndarray, out_path: str, title: str) -> None:
    t_plot, X_plot = _downsample_for_plot(t, Xc, max_points=MAX_PLOT_POINTS)
    y0, y1 = _robust_ylim(X_plot)

    fig = plt.figure(figsize=(10, 5.5))
    ax = plt.gca()
    ax.set_facecolor("white")

    for y in X_plot:
        ax.plot(t_plot, y, linewidth=1.3, alpha=0.25)

    ax.set_title(title, fontsize=20, fontweight="bold", pad=10)
    ax.set_xlabel("Time (s)", fontsize=14)
    ax.set_ylabel("Signal", fontsize=14)
    ax.set_ylim(y0, y1)
    ax.grid(True, alpha=0.6)

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_avg_trace_png(Xc: np.ndarray, t: np.ndarray, out_path: str, title: str) -> None:
    t_plot, X_plot = _downsample_for_plot(t, Xc, max_points=MAX_PLOT_POINTS)
    avg = X_plot.mean(axis=0) if X_plot.size else np.zeros_like(t_plot)
    y0, y1 = _robust_ylim(X_plot)

    fig = plt.figure(figsize=(10, 5.5))
    ax = plt.gca()
    ax.set_facecolor("white")

    ax.plot(t_plot, avg, linewidth=3.2)

    ax.set_title(title, fontsize=20, fontweight="bold", pad=10)
    ax.set_xlabel("Time (s)", fontsize=14)
    ax.set_ylabel("Signal", fontsize=14)
    ax.set_ylim(y0, y1)
    ax.grid(True, alpha=0.6)

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Clustering utilities
# -----------------------------
def _shape_cluster(Xc: np.ndarray, k: int = 3) -> np.ndarray:
    """
    Groups traces by the SHAPE of their response (transient vs. sustained
    vs. ramping vs. biphasic, etc.), not by their z-score magnitude.

    Pearson correlation distance (1 - r) between every pair of traces,
    agglomerated with complete linkage. Correlation distance ignores a pure
    amplitude/offset difference between two traces of identical shape (so a
    neuron peaking at z=3 and one peaking at z=10 with the same time course
    land in the same cluster, which plain Euclidean-distance k-means on raw
    z-scores does not guarantee). Complete linkage is used rather than the
    more common average linkage because average linkage chains badly on
    real calcium-imaging traces here — verified against a 813-neuron
    reference dataset, where average linkage collapsed >70% of neurons into
    a single cluster regardless of k, while complete linkage produced
    balanced clusters matching the shape families (transient / ramping /
    biphasic / delayed) seen in that reference.
    """
    n = Xc.shape[0]
    k_eff = max(1, min(k, n))
    if k_eff == 1 or n < 2:
        return np.zeros(n, dtype=int)

    # Pearson correlation is undefined for a perfectly flat (zero-variance)
    # trace; nudge with negligible noise so pdist never divides by zero.
    row_std = Xc.std(axis=1)
    if np.any(row_std < 1e-9):
        Xc = Xc + 1e-6 * np.random.RandomState(0).standard_normal(Xc.shape)

    D = pdist(Xc, metric="correlation")
    D = np.nan_to_num(D, nan=2.0)  # max possible correlation distance
    Z = linkage(D, method="complete")
    labels = fcluster(Z, t=k_eff, criterion="maxclust")
    return (labels - 1).astype(int)


def _make_child_keys(prefix: str, n_children: int) -> List[str]:
    if prefix == "":
        return [str(i + 1) for i in range(n_children)]
    return [f"{prefix}{i}" for i in range(n_children)]


def _cluster_root(
    *,
    X: np.ndarray,
    active_idx: np.ndarray,
    k: int,
) -> Dict[str, List[int]]:
    """
    Root clustering only. Safe if active_idx is empty.
    """
    if active_idx.size == 0:
        return {}

    Xc = X[active_idx]
    if Xc.shape[0] == 0:
        return {}

    labels = _shape_cluster(Xc, k=k)
    n_children = int(labels.max()) + 1 if labels.size else 0
    if n_children <= 0:
        return {}

    keys = _make_child_keys("", n_children)

    clusters: Dict[str, List[int]] = {}
    for i, key in enumerate(keys):
        members = active_idx[labels == i].tolist()
        clusters[key] = members
    return clusters


def _cluster_subdivide(
    *,
    X: np.ndarray,
    clusters: Dict[str, List[int]],
    key: str,
    k: int,
) -> Dict[str, List[int]]:
    """
    Replace one cluster key with its children clusters. Safe for small/empty.
    """
    idx_list = clusters.get(key, [])
    if len(idx_list) < 3:
        return clusters

    target_idx = np.array(idx_list, dtype=int)
    Xc = X[target_idx]
    if Xc.shape[0] == 0:
        return clusters

    labels = _shape_cluster(Xc, k=k)
    n_children = int(labels.max()) + 1 if labels.size else 0
    if n_children <= 0:
        return clusters

    children_keys = _make_child_keys(key, n_children)

    clusters = dict(clusters)
    clusters.pop(key, None)

    for i, ck in enumerate(children_keys):
        clusters[ck] = target_idx[labels == i].tolist()

    return clusters


# -----------------------------
# Export cluster excels + plots + metrics
# -----------------------------
def _export_cluster_excels(
    df_raw: pd.DataFrame,
    clusters: Dict[str, List[int]],
    clusters_dir: str,
    run_id: str
) -> Dict[str, str]:
    os.makedirs(clusters_dir, exist_ok=True)
    mapping: Dict[str, str] = {}

    for key, idx_list in clusters.items():
        cdf = df_raw.iloc[idx_list].copy()
        path = os.path.join(clusters_dir, f"cluster_{key}.xlsx")
        cdf.to_excel(path, index=False, engine="xlsxwriter")
        mapping[key] = _artifact_url(run_id, f"clusters/cluster_{key}.xlsx")

    return mapping


def _write_cluster_plots(
    X: np.ndarray,
    t: np.ndarray,
    clusters: Dict[str, List[int]],
    plots_dir: str,
    run_id: str,
) -> Dict[str, Dict[str, str]]:
    os.makedirs(plots_dir, exist_ok=True)
    out: Dict[str, Dict[str, str]] = {}

    for key, idx_list in clusters.items():
        idx = np.array(idx_list, dtype=int)
        if idx.size == 0:
            continue

        Xc = X[idx]
        if Xc.shape[0] == 0:
            continue

        all_path = os.path.join(plots_dir, f"all_traces_{key}.png")
        avg_path = os.path.join(plots_dir, f"avg_trace_{key}.png")

        plot_all_traces_png(Xc, t, all_path, title=f"All Traces - {key}")
        plot_avg_trace_png(Xc, t, avg_path, title=f"Average Trace - {key}")

        out[key] = {
            "all_traces": _artifact_url(run_id, f"plots/all_traces_{key}.png"),
            "avg_trace": _artifact_url(run_id, f"plots/avg_trace_{key}.png"),
        }

    return out


def _write_metrics_csv(
    metrics_df: pd.DataFrame,
    out_dir: str,
    run_id: str
) -> str:
    path = os.path.join(out_dir, "metrics.csv")
    metrics_df.to_csv(path, index=False)
    return _artifact_url(run_id, "metrics.csv")


# -----------------------------
# API entrypoints
# -----------------------------
def create_new_run(
    *,
    excel_path: str,
    out_dir: str,
    run_id: str,
    k: int = 3,

    # time slicing
    t_start: float = 0.0,
    t_end: float = -1.0,
    dt: float = 1.0,

    # activity detection config
    activity_method: str = "max_z",
    z_thresh: float = 2.5,
    min_above_sec: float = 10.0,
    auc_thresh: float = 0.0,
    mean_thresh: float = 0.0,
    prom_thresh: float = 0.0,
    baseline_frac: float = 0.1,
    min_peaks: int = 1,
) -> Dict[str, Any]:
    plots_dir = os.path.join(out_dir, "plots")
    clusters_dir = os.path.join(out_dir, "clusters")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(clusters_dir, exist_ok=True)

    df_input = read_excel_fast(excel_path)

    X_full, t_full, df_raw, import_info = extract_traces_from_excel(df_input, dt=dt)
    mu_global, sd_global = _compute_global_z_stats(X_full)

    Xw, tw, t_max_full, t_max_window = _apply_time_window(X_full, t_full, t_start, t_end)

    metrics = _compute_window_metrics(
        Xw, tw,
        mu_global=mu_global,
        sd_global=sd_global,
        baseline_frac=baseline_frac,
        min_peaks=min_peaks
    )

    active_mask, duration_like_sec = _active_mask_from_metrics(
        metrics=metrics,
        activity_method=activity_method,
        z_thresh=z_thresh,
        auc_thresh=auc_thresh,
        mean_thresh=mean_thresh,
        prom_thresh=prom_thresh,
        min_peaks=min_peaks,
        Xw=Xw,
        dt=dt,
        min_above_sec=min_above_sec,
        mu_global=mu_global,
        sd_global=sd_global,
    )

    active_idx = np.where(active_mask)[0]
    non_active_idx = np.where(~active_mask)[0]

    df_raw.iloc[active_idx].to_excel(os.path.join(clusters_dir, "active.xlsx"), index=False, engine="xlsxwriter")
    df_raw.iloc[non_active_idx].to_excel(os.path.join(clusters_dir, "non_active.xlsx"), index=False, engine="xlsxwriter")

    clusters = _cluster_root(X=Xw, active_idx=active_idx, k=k)

    cluster_excels = _export_cluster_excels(df_raw, clusters, clusters_dir, run_id) if clusters else {}
    cluster_plots = _write_cluster_plots(Xw, tw, clusters, plots_dir, run_id) if clusters else {}

    # Keep backward-compatible column name max_run_sec, but it now means TOTAL time above z for z_duration.
    metrics_df = pd.DataFrame({
        "row_index": np.arange(len(df_raw)),
        "active": active_mask.astype(int),
        "max_z": metrics["max_z"],
        "max_run_sec": duration_like_sec.astype(float),      # backward compatible
        "total_above_sec": duration_like_sec.astype(float),  # explicit (matches Excel)
        "auc": metrics["auc"],
        "mean_over_baseline": metrics["mean_over_baseline"],
        "prominence": metrics["prominence"],
        "n_peaks": metrics["n_peaks"],
    })
    metrics_csv = _write_metrics_csv(metrics_df, out_dir, run_id)

    _save_json(os.path.join(out_dir, "state.json"), {
        "k": int(k),
        "dt": float(dt),
        "t_start": float(t_start),
        "t_end": float(t_end),

        "t_max_full": float(t_max_full),
        "t_max_window": float(t_max_window),
        "T_full": int(X_full.shape[1]),
        "T_window": int(Xw.shape[1]),

        "activity_method": activity_method,
        "z_thresh": float(z_thresh),
        "min_above_sec": float(min_above_sec),
        "auc_thresh": float(auc_thresh),
        "mean_thresh": float(mean_thresh),
        "prom_thresh": float(prom_thresh),
        "baseline_frac": float(baseline_frac),
        "min_peaks": int(min_peaks),

        "z_score_reference": "global_whole_recording",
        "z_duration_definition": "total_time_above_threshold_sec",

        "import_info": import_info,

        "active_idx": active_idx.tolist(),
        "clusters": clusters,
    })

    clusters_list = [{"id": key, "size": len(idx)} for key, idx in sorted(clusters.items())]

    summary = {
        "run_id": run_id,
        "k": int(k),
        "dt": float(dt),
        "t_start": float(t_start),
        "t_end": float(t_end),

        "t_max_full": float(t_max_full),
        "t_max_window": float(t_max_window),
        "T_full": int(X_full.shape[1]),
        "T_window": int(Xw.shape[1]),

        "activity_method": activity_method,
        "thresholds": {
            "z_thresh": float(z_thresh),
            "min_above_sec": float(min_above_sec),
            "auc_thresh": float(auc_thresh),
            "mean_thresh": float(mean_thresh),
            "prom_thresh": float(prom_thresh),
            "baseline_frac": float(baseline_frac),
            "min_peaks": int(min_peaks),
        },

        "counts": {
            "total": int(len(df_raw)),
            "active": int(len(active_idx)),
            "non_active": int(len(non_active_idx)),
        },
        "clusters": clusters_list,
        "import_info": import_info,

        "artifacts": {
            "active_excel": _artifact_url(run_id, "clusters/active.xlsx"),
            "non_active_excel": _artifact_url(run_id, "clusters/non_active.xlsx"),
            "cluster_excels": cluster_excels,
            "cluster_plots": cluster_plots,
            "metrics_csv": metrics_csv,
        },
        "notes": [],
    }

    _save_json(os.path.join(out_dir, "summary.json"), summary)
    return summary


def subclassify_selected(
    *,
    out_dir: str,
    run_id: str,
    selected_clusters: List[str],
    k: int = 3,

    # time slicing
    t_start: float = 0.0,
    t_end: float = -1.0,
    dt: float = 1.0,

    # activity detection config
    activity_method: str = "max_z",
    z_thresh: float = 2.5,
    min_above_sec: float = 10.0,
    auc_thresh: float = 0.0,
    mean_thresh: float = 0.0,
    prom_thresh: float = 0.0,
    baseline_frac: float = 0.1,
    min_peaks: int = 1,
) -> Dict[str, Any]:
    state_path = os.path.join(out_dir, "state.json")
    state = _load_json(state_path, default=None)
    if not state:
        raise RuntimeError("Run state not found. Create a run first.")

    clusters: Dict[str, List[int]] = state.get("clusters", {})
    excel_path = os.path.join(out_dir, "input.xlsx")
    df_input = read_excel_fast(excel_path)

    X_full, t_full, df_raw, import_info = extract_traces_from_excel(df_input, dt=dt)
    mu_global, sd_global = _compute_global_z_stats(X_full)

    Xw, tw, t_max_full, t_max_window = _apply_time_window(X_full, t_full, t_start, t_end)

    metrics = _compute_window_metrics(
        Xw, tw,
        mu_global=mu_global,
        sd_global=sd_global,
        baseline_frac=baseline_frac,
        min_peaks=min_peaks
    )

    active_mask, duration_like_sec = _active_mask_from_metrics(
        metrics=metrics,
        activity_method=activity_method,
        z_thresh=z_thresh,
        auc_thresh=auc_thresh,
        mean_thresh=mean_thresh,
        prom_thresh=prom_thresh,
        min_peaks=min_peaks,
        Xw=Xw,
        dt=dt,
        min_above_sec=min_above_sec,
        mu_global=mu_global,
        sd_global=sd_global,
    )

    active_idx = np.where(active_mask)[0]

    clusters_dir = os.path.join(out_dir, "clusters")
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(clusters_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    df_raw.iloc[active_idx].to_excel(os.path.join(clusters_dir, "active.xlsx"), index=False, engine="xlsxwriter")
    df_raw.iloc[np.where(~active_mask)[0]].to_excel(os.path.join(clusters_dir, "non_active.xlsx"), index=False, engine="xlsxwriter")

    if not clusters:
        clusters = _cluster_root(X=Xw, active_idx=active_idx, k=k)

    for key in selected_clusters:
        clusters = _cluster_subdivide(X=Xw, clusters=clusters, key=key, k=k)

    cluster_excels = _export_cluster_excels(df_raw, clusters, clusters_dir, run_id) if clusters else {}
    cluster_plots = _write_cluster_plots(Xw, tw, clusters, plots_dir, run_id) if clusters else {}

    metrics_df = pd.DataFrame({
        "row_index": np.arange(len(df_raw)),
        "active": active_mask.astype(int),
        "max_z": metrics["max_z"],
        "max_run_sec": duration_like_sec.astype(float),      # backward compatible
        "total_above_sec": duration_like_sec.astype(float),  # explicit
        "auc": metrics["auc"],
        "mean_over_baseline": metrics["mean_over_baseline"],
        "prominence": metrics["prominence"],
        "n_peaks": metrics["n_peaks"],
    })
    metrics_csv = _write_metrics_csv(metrics_df, out_dir, run_id)

    _save_json(state_path, {
        "k": int(k),
        "dt": float(dt),
        "t_start": float(t_start),
        "t_end": float(t_end),

        "t_max_full": float(t_max_full),
        "t_max_window": float(t_max_window),
        "T_full": int(X_full.shape[1]),
        "T_window": int(Xw.shape[1]),

        "activity_method": activity_method,
        "z_thresh": float(z_thresh),
        "min_above_sec": float(min_above_sec),
        "auc_thresh": float(auc_thresh),
        "mean_thresh": float(mean_thresh),
        "prom_thresh": float(prom_thresh),
        "baseline_frac": float(baseline_frac),
        "min_peaks": int(min_peaks),

        "z_score_reference": "global_whole_recording",
        "z_duration_definition": "total_time_above_threshold_sec",

        "import_info": import_info,

        "active_idx": active_idx.tolist(),
        "clusters": clusters,
    })

    clusters_list = [{"id": key, "size": len(idx)} for key, idx in sorted(clusters.items())]

    summary = {
        "run_id": run_id,
        "k": int(k),
        "dt": float(dt),
        "t_start": float(t_start),
        "t_end": float(t_end),

        "t_max_full": float(t_max_full),
        "t_max_window": float(t_max_window),
        "T_full": int(X_full.shape[1]),
        "T_window": int(Xw.shape[1]),

        "activity_method": activity_method,
        "thresholds": {
            "z_thresh": float(z_thresh),
            "min_above_sec": float(min_above_sec),
            "auc_thresh": float(auc_thresh),
            "mean_thresh": float(mean_thresh),
            "prom_thresh": float(prom_thresh),
            "baseline_frac": float(baseline_frac),
            "min_peaks": int(min_peaks),
        },

        "counts": {
            "total": int(len(df_raw)),
            "active": int(len(active_idx)),
            "non_active": int(len(df_raw) - len(active_idx)),
        },
        "clusters": clusters_list,
        "import_info": import_info,

        "artifacts": {
            "active_excel": _artifact_url(run_id, "clusters/active.xlsx"),
            "non_active_excel": _artifact_url(run_id, "clusters/non_active.xlsx"),
            "cluster_excels": cluster_excels,
            "cluster_plots": cluster_plots,
            "metrics_csv": metrics_csv,
        },
    }

    _save_json(os.path.join(out_dir, "summary.json"), summary)
    return summary
