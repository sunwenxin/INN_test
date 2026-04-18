from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("OMP_NUM_THREADS", "1")

from OPS.INN_G import INN_G
from OPS.benchmark import BENCHMARK_NAMES, TWO_D_BENCHMARKS, make_outlier_benchmark

import argparse
import csv
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat


ALL_MODELS = ["revnet", "ac", "glow", "iaf", "nice", "realnvp", "iresnet"]


def parse_args():
    parser = argparse.ArgumentParser(description="Test outlier-benchmark models from saved checkpoints.")
    parser.add_argument("--models", nargs="+", default=["iresnet"], help="Model names or 'all'.")
    parser.add_argument("--datasets", nargs="+", default=BENCHMARK_NAMES, help="Benchmark names or 'all'.")
    parser.add_argument("--train-size", type=int, default=4000,
                        help="Only used to recreate benchmark packs / plotting ranges consistently.")
    parser.add_argument("--test-inlier-size", type=int, default=1000)
    parser.add_argument("--test-outlier-size", type=int, default=None,
                        help="If omitted, use test_inlier_size / 10.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold-percentile", type=float, default=None,
                        help="Override saved threshold percentile if needed.")
    parser.add_argument("--result-dir", type=str, default="result")
    parser.add_argument("--grid-size", type=int, default=300)
    parser.add_argument("--online-size", type=int, default=300)
    parser.add_argument("--fig-size", type=float, default=1.85)
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, or cpu")

    parser.add_argument("--outlier-outer-factor", type=float, default=2.5)
    parser.add_argument("--outlier-margin", type=float, default=0.0)
    return parser.parse_args()


def _resolve_names(values, candidates):
    values = [v.lower() for v in values]
    if len(values) == 1 and values[0] == "all":
        return list(candidates)
    bad = [v for v in values if v not in candidates]
    if bad:
        raise ValueError(f"Unknown names: {bad}. Available: {candidates}")
    return values


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass
    except Exception:
        pass


def stable_pair_seed(base_seed: int, dataset_name: str, model_name: str) -> int:
    return int(base_seed + sum(ord(c) for c in dataset_name) + 97 * sum(ord(c) for c in model_name))


def _summary_key(row: dict):
    return (str(row.get("model", "")), str(row.get("dataset", "")))


def _read_summary_rows(csv_path: Path):
    if not csv_path.exists():
        return [], []
    try:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fieldnames = list(reader.fieldnames or [])
        return rows, fieldnames
    except Exception:
        return [], []


def _atomic_write_summary_csv(csv_path: Path, rows, fieldnames):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    tmp_path.replace(csv_path)


def upsert_summary_row(csv_path: Path, row: dict):
    existing_rows, existing_fields = _read_summary_rows(csv_path)
    key = _summary_key(row)
    replaced = False
    for i, old_row in enumerate(existing_rows):
        if _summary_key(old_row) == key:
            merged = dict(old_row)
            merged.update(row)
            existing_rows[i] = merged
            replaced = True
            break
    if not replaced:
        existing_rows.append(dict(row))

    fieldnames = list(existing_fields)
    for candidate in existing_rows:
        for k in candidate.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    if not fieldnames:
        fieldnames = list(row.keys())
    _atomic_write_summary_csv(csv_path, existing_rows, fieldnames)


def _resolve_model_path(run_dir: Path) -> Path:
    candidates = [
        run_dir / "trained_model.pt",
        run_dir / "checkpoints" / "latest_valid.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    step_files = sorted((run_dir / "checkpoints").glob("checkpoint_step_*.pt"))
    if step_files:
        return step_files[-1]
    raise FileNotFoundError(f"Missing usable checkpoint under: {run_dir}")


def compute_error_rates(y_true: np.ndarray, y_pred: np.ndarray):
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)

    inlier_mask = (y_true == 0)
    outlier_mask = (y_true == 1)

    false_positive_rate = float(np.mean(y_pred[inlier_mask] == 1)) if np.any(inlier_mask) else float("nan")
    false_negative_rate = float(np.mean(y_pred[outlier_mask] == 0)) if np.any(outlier_mask) else float("nan")

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    return {
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def _safe_prob(model, x):
    return np.asarray(model.p(x), dtype=np.float64).reshape(-1)


def _sanitize_density_field(p2d: np.ndarray):
    p2d = np.asarray(p2d, dtype=np.float64)
    finite = np.isfinite(p2d)

    if not np.any(finite):
        p2d = np.zeros_like(p2d, dtype=np.float64)
        return p2d, 0.0, 1.0, False

    vmin = float(np.min(p2d[finite]))
    vmax = float(np.max(p2d[finite]))
    if not np.isfinite(vmin):
        vmin = 0.0
    if not np.isfinite(vmax):
        vmax = vmin + 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-12

    p2d = np.nan_to_num(p2d, nan=vmin, posinf=vmax, neginf=vmin)
    return p2d, vmin, vmax, True


def _create_square_frame(fig_size: float):
    fig = plt.figure(figsize=(fig_size, fig_size))
    ax = fig.add_axes([0.06, 0.06, 0.88, 0.88])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("")
    ax.set_box_aspect(1)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")
    return fig, ax


def build_density_grid(model, dataset_pack, grid_size: int):
    all_x = np.concatenate([dataset_pack["train"], dataset_pack["test_outlier"]], axis=0)
    pad = 0.15 * np.maximum(all_x.max(axis=0) - all_x.min(axis=0), 1e-3)
    lo = all_x.min(axis=0) - pad
    hi = all_x.max(axis=0) + pad

    xx, yy = np.meshgrid(
        np.linspace(lo[0], hi[0], grid_size, dtype=np.float32),
        np.linspace(lo[1], hi[1], grid_size, dtype=np.float32),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    p = _safe_prob(model, grid).reshape(xx.shape)
    return xx, yy, p, lo, hi


def save_density_plot(model, dataset_pack, out_path: Path, grid_size: int, fig_size: float):
    xx, yy, p, lo, hi = build_density_grid(model, dataset_pack, grid_size)
    p, vmin, vmax, _ = _sanitize_density_field(p)

    fig, ax = _create_square_frame(fig_size)
    levels = np.linspace(vmin, vmax, 10)
    if np.unique(levels).size < 2:
        levels = np.array([vmin, vmax + 1e-12], dtype=np.float64)

    ax.contourf(xx, yy, p, levels=levels, cmap="Blues", alpha=0.96)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    fig.savefig(out_path, dpi=240, pad_inches=0)
    plt.close(fig)


def save_detection_plot(model, dataset_pack, threshold, out_path: Path, grid_size: int, fig_size: float):
    xx, yy, p, lo, hi = build_density_grid(model, dataset_pack, grid_size)
    p, _, _, has_finite = _sanitize_density_field(p)

    inlier = dataset_pack["test_inlier"]
    outlier = dataset_pack["test_outlier"]

    if np.isfinite(threshold):
        normal_region = (p >= threshold).astype(np.float64)
    else:
        normal_region = np.zeros_like(p, dtype=np.float64)

    anomaly_region = 1.0 - normal_region

    fig, ax = _create_square_frame(fig_size)

    try:
        ax.contourf(xx, yy, normal_region, levels=[0.5, 1.5], colors=["#cfe3ff"], alpha=0.65)
    except Exception:
        pass

    try:
        ax.contourf(xx, yy, anomaly_region, levels=[0.5, 1.5], colors=["#f6c7c7"], alpha=0.45)
    except Exception:
        pass

    try:
        if np.isfinite(threshold) and has_finite:
            ax.contour(xx, yy, p, levels=[threshold], colors="k", linewidths=0.9)
    except Exception:
        pass

    if len(inlier):
        ax.scatter(inlier[:, 0], inlier[:, 1], s=1.8, c="#2563eb", alpha=0.78, edgecolors="none")
    if len(outlier):
        ax.scatter(outlier[:, 0], outlier[:, 1], s=2.2, c="#dc2626", alpha=0.88, edgecolors="none")

    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    fig.savefig(out_path, dpi=240, pad_inches=0)
    plt.close(fig)


def _extract_scalar(x, default=np.nan):
    try:
        arr = np.asarray(x).reshape(-1)
        if arr.size == 0:
            return default
        return float(arr[0])
    except Exception:
        return default


def _load_saved_threshold(run_dir: Path, args):
    info_path = run_dir / "train_info.mat"
    if not info_path.exists():
        return float("nan"), float("nan")
    data = loadmat(info_path)
    saved_percentile = _extract_scalar(data.get("threshold_percentile", np.array([[np.nan]])))
    saved_threshold = _extract_scalar(data.get("density_threshold", np.array([[np.nan]])))
    if args.threshold_percentile is not None:
        return float(args.threshold_percentile), float("nan")
    return saved_percentile, saved_threshold


def _save_result_mat(run_dir: Path, dataset_pack, model_name, pair_seed, threshold_percentile, result, test_prob, y_true, y_pred):
    savemat(run_dir / "result.mat", {
        "dataset": np.array([dataset_pack["name"]], dtype=object),
        "model": np.array([model_name], dtype=object),
        "dim": np.array([[dataset_pack["dim"]]], dtype=np.int32),
        "seed": np.array([[pair_seed]], dtype=np.int32),
        "threshold_percentile": np.array([[threshold_percentile]], dtype=np.float64),
        "density_threshold": np.array([[result["density_threshold"]]], dtype=np.float64),
        "test_time_sec": np.array([[result["test_time_sec"]]], dtype=np.float64),
        "online_total_time_sec": np.array([[result["online_total_time_sec"]]], dtype=np.float64),
        "online_time_per_sample_sec": np.array([[result["online_time_per_sample_sec"]]], dtype=np.float64),
        "false_positive_rate": np.array([[result["false_positive_rate"]]], dtype=np.float64),
        "false_negative_rate": np.array([[result["false_negative_rate"]]], dtype=np.float64),
        "tp": np.array([[result["tp"]]], dtype=np.int32),
        "tn": np.array([[result["tn"]]], dtype=np.int32),
        "fp": np.array([[result["fp"]]], dtype=np.int32),
        "fn": np.array([[result["fn"]]], dtype=np.int32),
        "score_inlier_mean": np.array([[result["score_inlier_mean"]]], dtype=np.float64),
        "score_outlier_mean": np.array([[result["score_outlier_mean"]]], dtype=np.float64),
        "status": np.array([result["status"]], dtype=object),
        "model_save_path": np.array([result["model_save_path"]], dtype=object),
        "test_prob": np.asarray(test_prob, dtype=np.float64).reshape(-1, 1),
        "y_true": np.asarray(y_true, dtype=np.int32).reshape(-1, 1),
        "y_pred": np.asarray(y_pred, dtype=np.int32).reshape(-1, 1),
    })


def test_one(model_name, dataset_name, args, run_dir: Path):
    pair_seed = stable_pair_seed(args.seed, dataset_name, model_name)
    set_all_seeds(pair_seed)

    model_path = _resolve_model_path(run_dir)

    if not hasattr(INN_G, "load_checkpoint"):
        raise RuntimeError("Current OPS.INN_G.INN_G has no load_checkpoint(). Please replace it with the load/save-enabled version.")
    model = INN_G.load_checkpoint(model_path, device=args.device)

    threshold_percentile, saved_threshold = _load_saved_threshold(run_dir, args)

    dataset_pack = make_outlier_benchmark(
        dataset_name,
        n_train=args.train_size,
        n_test_inlier=args.test_inlier_size,
        n_test_outlier=args.test_outlier_size,
        seed=args.seed,
        outlier_outer_factor=args.outlier_outer_factor,
        outlier_margin=args.outlier_margin,
    )

    x_test = dataset_pack["test_x"]
    y_true = dataset_pack["test_y"]

    t1 = time.perf_counter()
    test_prob = _safe_prob(model, x_test)
    test_time = time.perf_counter() - t1

    finite_test = np.isfinite(test_prob)
    y_pred = np.ones_like(y_true, dtype=np.int64)

    threshold = saved_threshold
    if not np.isfinite(threshold):
        train_prob = _safe_prob(model, dataset_pack["train"])
        finite_train = np.isfinite(train_prob)
        threshold = float(np.percentile(train_prob[finite_train], threshold_percentile)) if np.any(finite_train) else float("nan")

    status = "ok"
    if np.isfinite(threshold):
        y_pred[finite_test & (test_prob >= threshold)] = 0
        y_pred[finite_test & (test_prob < threshold)] = 1
    else:
        status = "nonfinite_threshold"

    online_n = min(args.online_size, x_test.shape[0])
    t2 = time.perf_counter()
    for i in range(online_n):
        _ = _safe_prob(model, x_test[i:i+1])
    online_time = time.perf_counter() - t2
    online_time_per_sample = online_time / max(online_n, 1)

    metrics = compute_error_rates(y_true, y_pred)
    result = {
        "dataset": dataset_name,
        "dim": int(dataset_pack["dim"]),
        "model": model_name,
        "seed": int(pair_seed),
        "threshold_percentile": float(threshold_percentile),
        "density_threshold": float(threshold),
        "test_time_sec": float(test_time),
        "online_total_time_sec": float(online_time),
        "online_time_per_sample_sec": float(online_time_per_sample),
        "score_inlier_mean": float(np.nanmean(test_prob[y_true == 0])) if np.any(y_true == 0) else float("nan"),
        "score_outlier_mean": float(np.nanmean(test_prob[y_true == 1])) if np.any(y_true == 1) else float("nan"),
        "status": status,
        "model_save_path": str(model_path),
        **metrics,
    }

    _save_result_mat(run_dir, dataset_pack, model_name, pair_seed, threshold_percentile, result, test_prob, y_true, y_pred)

    if dataset_name in TWO_D_BENCHMARKS:
        save_density_plot(model, dataset_pack, run_dir / "density_estimation.pdf", args.grid_size, args.fig_size)
        save_detection_plot(model, dataset_pack, threshold, run_dir / "outlier_detection.pdf", args.grid_size, args.fig_size)

    return result


def main():
    args = parse_args()
    models = _resolve_names(args.models, ALL_MODELS)
    datasets = _resolve_names(args.datasets, BENCHMARK_NAMES)

    if args.test_outlier_size is None:
        args.test_outlier_size = max(1, args.test_inlier_size // 10)

    result_root = Path(args.result_dir)
    result_root.mkdir(parents=True, exist_ok=True)
    csv_path = result_root / "summary_test.csv"

    for model_name in models:
        for dataset_name in datasets:
            run_dir = result_root / model_name / dataset_name
            run_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n===== TEST | Model: {model_name} | Dataset: {dataset_name} =====")
            try:
                row = test_one(model_name, dataset_name, args, run_dir)
            except Exception as e:
                row = {
                    "dataset": dataset_name,
                    "dim": -1,
                    "model": model_name,
                    "seed": int(stable_pair_seed(args.seed, dataset_name, model_name)),
                    "threshold_percentile": float(args.threshold_percentile) if args.threshold_percentile is not None else float("nan"),
                    "density_threshold": float("nan"),
                    "test_time_sec": float("nan"),
                    "online_total_time_sec": float("nan"),
                    "online_time_per_sample_sec": float("nan"),
                    "score_inlier_mean": float("nan"),
                    "score_outlier_mean": float("nan"),
                    "status": "exception",
                    "model_save_path": str(run_dir / "trained_model.pt"),
                    "false_positive_rate": float("nan"),
                    "false_negative_rate": float("nan"),
                    "tp": -1,
                    "tn": -1,
                    "fp": -1,
                    "fn": -1,
                    "exception_message": f"{type(e).__name__}: {e}",
                }
            upsert_summary_row(csv_path, row)
            print(row)
            print(f"[SUMMARY] Updated: {csv_path}")

    print(f"\nFinal test summary kept at: {csv_path}")


if __name__ == "__main__":
    main()
