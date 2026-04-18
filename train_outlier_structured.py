from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("OMP_NUM_THREADS", "1")

from OPS.INN_G import INN_G
from OPS.benchmark import BENCHMARK_NAMES, make_outlier_benchmark

import argparse
import csv
import random
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.io import savemat


ALL_MODELS = ["revnet", "ac", "glow", "iaf", "nice", "realnvp", "iresnet"]


def parse_args():
    parser = argparse.ArgumentParser(description="Train outlier-benchmark models only.")
    parser.add_argument("--models", nargs="+", default=["iresnet"], help="Model names or 'all'.")
    parser.add_argument("--datasets", nargs="+", default=BENCHMARK_NAMES, help="Benchmark names or 'all'.")
    parser.add_argument("--train-size", type=int, default=4000)
    parser.add_argument("--terms", type=int, default=300)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lam", type=float, default=1e-12)
    parser.add_argument("--threshold-percentile", type=float, default=0.5,
                        help="Saved for later test-time thresholding.")
    parser.add_argument("--checkpoint-interval", type=int, default=100,
                        help="Backup interval during training.")
    parser.add_argument("--result-dir", type=str, default="result")
    parser.add_argument("--verbose", action="store_true")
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
        # 如果旧 summary 已损坏，至少不让整个训练因为读 summary 崩掉
        broken_backup = csv_path.with_suffix(csv_path.suffix + ".broken")
        try:
            csv_path.replace(broken_backup)
            print(f"[WARN] Existing summary was unreadable. Moved to: {broken_backup}")
        except Exception:
            print(f"[WARN] Existing summary was unreadable and could not be moved: {csv_path}")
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


def _promote_latest_valid_checkpoint(run_dir: Path) -> str:
    """Best-effort mirror of the last valid checkpoint to trained_model.pt."""
    ckpt = run_dir / "checkpoints" / "latest_valid.pt"
    dst = run_dir / "trained_model.pt"
    if ckpt.exists():
        try:
            shutil.copy2(ckpt, dst)
            return str(dst)
        except Exception:
            return str(ckpt)
    return str(dst)


def _public_model_path(run_dir: Path) -> Path:
    return run_dir / "trained_model.pt"


def _safe_train_prob(model, x_train, run_dir: Path):
    try:
        train_prob = np.asarray(model.p(x_train), dtype=np.float64).reshape(-1)
        return train_prob, ""
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        try:
            (run_dir / "post_eval_exception.txt").write_text(msg, encoding="utf-8")
        except Exception:
            pass
        return np.full((len(x_train),), np.nan, dtype=np.float64), msg


def train_one(model_name, dataset_name, args, run_dir: Path):
    pair_seed = stable_pair_seed(args.seed, dataset_name, model_name)
    set_all_seeds(pair_seed)

    dataset_pack = make_outlier_benchmark(
        dataset_name,
        n_train=args.train_size,
        n_test_inlier=10,
        n_test_outlier=1,
        seed=args.seed,
        outlier_outer_factor=args.outlier_outer_factor,
        outlier_margin=args.outlier_margin,
    )
    x_train = dataset_pack["train"]

    model = INN_G(
        [args.hidden] * args.layers,
        ["ELU"],
        terms=args.terms,
        lr=args.lr,
        lam=args.lam,
        batch_size=args.batch_size,
        verbose=args.verbose,
        name=model_name,
        device=args.device,
    )

    ckpt_dir = run_dir / "checkpoints"

    t0 = time.perf_counter()
    model.train_likelihood(
        x_train,
        checkpoint_dir=ckpt_dir,
        checkpoint_interval=args.checkpoint_interval,
        stop_on_nan=True,
    )
    train_time = time.perf_counter() - t0

    loss_history = np.asarray(getattr(model, "loss_history", []), dtype=np.float64)

    model_path = _public_model_path(run_dir)
    if not hasattr(model, "save_checkpoint"):
        raise RuntimeError("Current OPS.INN_G.INN_G has no save_checkpoint(). Please replace it with the load/save-enabled version.")
    try:
        model.save_checkpoint(model_path)
    except Exception:
        promoted = _promote_latest_valid_checkpoint(run_dir)
        model_path = Path(promoted)

    train_prob, post_eval_error = _safe_train_prob(model, x_train, run_dir)
    finite_train = np.isfinite(train_prob)
    threshold = float(np.percentile(train_prob[finite_train], args.threshold_percentile)) if np.any(finite_train) else float("nan")

    savemat(run_dir / "loss_history.mat", {
        "loss_history": loss_history.reshape(-1, 1),
        "steps": np.arange(1, len(loss_history) + 1, dtype=np.int32).reshape(-1, 1),
    })

    savemat(run_dir / "train_info.mat", {
        "dataset": np.array([dataset_name], dtype=object),
        "model": np.array([model_name], dtype=object),
        "seed": np.array([[pair_seed]], dtype=np.int32),
        "dim": np.array([[dataset_pack["dim"]]], dtype=np.int32),
        "train_size": np.array([[x_train.shape[0]]], dtype=np.int32),
        "terms": np.array([[args.terms]], dtype=np.int32),
        "hidden": np.array([[args.hidden]], dtype=np.int32),
        "layers": np.array([[args.layers]], dtype=np.int32),
        "batch_size": np.array([[args.batch_size]], dtype=np.int32),
        "lr": np.array([[args.lr]], dtype=np.float64),
        "lam": np.array([[args.lam]], dtype=np.float64),
        "device": np.array([str(getattr(model, "device_str", args.device))], dtype=object),
        "threshold_percentile": np.array([[args.threshold_percentile]], dtype=np.float64),
        "density_threshold": np.array([[threshold]], dtype=np.float64),
        "train_time_sec": np.array([[train_time]], dtype=np.float64),
        "stop_step": np.array([[getattr(model, "stop_step", -1)]], dtype=np.int32),
        "stop_reason": np.array([getattr(model, "stop_reason", "unknown")], dtype=object),
        "checkpoint_interval": np.array([[args.checkpoint_interval]], dtype=np.int32),
        "latest_valid_checkpoint": np.array([str(getattr(model, "latest_valid_checkpoint", ""))], dtype=object),
        "loss_history": loss_history.reshape(-1, 1),
        "train_prob": train_prob.reshape(-1, 1),
        "model_path": np.array([str(model_path)], dtype=object),
    })

    return {
        "dataset": dataset_name,
        "dim": int(dataset_pack["dim"]),
        "model": model_name,
        "seed": int(pair_seed),
        "train_size": int(x_train.shape[0]),
        "terms": int(args.terms),
        "hidden": int(args.hidden),
        "layers": int(args.layers),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "lam": float(args.lam),
        "device": str(getattr(model, "device_str", args.device)),
        "threshold_percentile": float(args.threshold_percentile),
        "density_threshold": float(threshold),
        "train_time_sec": float(train_time),
        "final_loss": float(loss_history[-1]) if loss_history.size else float("nan"),
        "stop_step": int(getattr(model, "stop_step", -1)),
        "stop_reason": str(getattr(model, "stop_reason", "unknown")),
        "latest_valid_checkpoint": str(getattr(model, "latest_valid_checkpoint", "")),
        "trained_model_mirror_path": str(getattr(model, "trained_model_mirror_path", "")),
        "model_path": str(model_path),
        "status": "ok" if str(getattr(model, "stop_reason", "finished")) == "finished" else "stopped_early",
        "exception_type": "",
        "exception_message": " | ".join([m for m in [str(getattr(model, "last_exception", "")), post_eval_error] if m]),
    }


def main():
    args = parse_args()
    models = _resolve_names(args.models, ALL_MODELS)
    datasets = _resolve_names(args.datasets, BENCHMARK_NAMES)

    result_root = Path(args.result_dir)
    result_root.mkdir(parents=True, exist_ok=True)
    csv_path = result_root / "summary_train.csv"

    for model_name in models:
        model_dir = result_root / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        for dataset_name in datasets:
            run_dir = model_dir / dataset_name
            run_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n===== TRAIN | Model: {model_name} | Dataset: {dataset_name} =====")
            try:
                row = train_one(model_name, dataset_name, args, run_dir)
            except Exception as e:
                tb = traceback.format_exc()
                print(tb)

                pair_seed = stable_pair_seed(args.seed, dataset_name, model_name)
                crash_info_path = run_dir / "train_exception.txt"
                try:
                    crash_info_path.write_text(tb, encoding="utf-8")
                except Exception:
                    pass

                promoted_model_path = _promote_latest_valid_checkpoint(run_dir)
                row = {
                    "dataset": dataset_name,
                    "dim": -1,
                    "model": model_name,
                    "seed": int(pair_seed),
                    "train_size": int(args.train_size),
                    "terms": int(args.terms),
                    "hidden": int(args.hidden),
                    "layers": int(args.layers),
                    "batch_size": int(args.batch_size),
                    "lr": float(args.lr),
                    "lam": float(args.lam),
                    "device": str(args.device),
                    "threshold_percentile": float(args.threshold_percentile),
                    "density_threshold": float("nan"),
                    "train_time_sec": float("nan"),
                    "final_loss": float("nan"),
                    "stop_step": -1,
                    "stop_reason": "exception_in_train_one",
                    "latest_valid_checkpoint": str(run_dir / "checkpoints" / "latest_valid.pt"),
                    "trained_model_mirror_path": str(run_dir / "trained_model.pt"),
                    "model_path": str(promoted_model_path),
                    "status": "exception",
                    "exception_type": type(e).__name__,
                    "exception_message": str(e),
                }

            upsert_summary_row(csv_path, row)
            print(row)
            print(f"[SUMMARY] Updated: {csv_path}")

    print(f"\nFinal training summary kept at: {csv_path}")


if __name__ == "__main__":
    main()
