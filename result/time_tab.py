import argparse
from pathlib import Path
import numpy as np

# 优先用 scipy 读取普通 .mat；若失败则回退到 h5py（兼容 v7.3）
try:
    from scipy.io import loadmat
except ImportError:
    loadmat = None

try:
    import h5py
except ImportError:
    h5py = None


MODEL_ORDER = ["nice", "realnvp", "revnet", "ac", "glow", "iaf", "iresnet"]
MODEL_TITLES = {
    "nice": "NICE",
    "realnvp": "RealNVP",
    "revnet": "RevNet",
    "ac": "AC",
    "glow": "Glow",
    "iaf": "IAF",
    "iresnet": "i-ResNet",
}

DATASET_ORDER = [
    "moons_2d",
    "circles_2d",
    "8gaussians_2d",
    "gaussian_mixture_hd",
    "correlated_curve_hd",
    "nonlinear_manifold_hd",
]

DATASET_HEADERS = {
    "moons_2d": "Moons",
    "circles_2d": "Circles",
    "8gaussians_2d": "8G",
    "gaussian_mixture_hd": "GMix",
    "correlated_curve_hd": "CCurve",
    "nonlinear_manifold_hd": "NMani",
}


def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def _scalar_from_any(x):
    arr = _to_numpy(x).squeeze()
    if arr.size == 0:
        raise ValueError("Empty scalar field.")
    return float(arr.reshape(-1)[0])


def _length_of_loss_history(x):
    arr = _to_numpy(x).squeeze()
    if arr.size == 0:
        raise ValueError("loss_history is empty.")
    return int(arr.size)


def load_mat_field(mat_path: Path, field_name: str):
    """
    兼容 scipy.io.loadmat 与 h5py 两种方式读取字段。
    """
    # 先尝试 scipy
    if loadmat is not None:
        try:
            data = loadmat(str(mat_path))
            if field_name in data:
                return data[field_name]
        except Exception:
            pass

    # 再尝试 h5py（MAT v7.3）
    if h5py is not None:
        try:
            with h5py.File(mat_path, "r") as f:
                if field_name in f:
                    return np.array(f[field_name])
        except Exception:
            pass

    raise KeyError(f"Cannot read field '{field_name}' from {mat_path}")


def read_train_info(train_info_path: Path):
    loss_history = load_mat_field(train_info_path, "loss_history")
    train_time_sec = load_mat_field(train_info_path, "train_time_sec")

    n_iter = _length_of_loss_history(loss_history)
    total_train_time = _scalar_from_any(train_time_sec)

    if n_iter <= 0:
        raise ValueError(f"Invalid loss_history length in {train_info_path}")

    train_sec_per_iter = total_train_time / n_iter
    return train_sec_per_iter, n_iter, total_train_time


def read_result_info(result_path: Path):
    online_time_per_sample_sec = load_mat_field(result_path, "online_time_per_sample_sec")
    sec_per_sample = _scalar_from_any(online_time_per_sample_sec)
    ms_per_sample = sec_per_sample * 1000.0
    return sec_per_sample, ms_per_sample


def format_num(x, digits=4):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "--"
    return f"{x:.{digits}f}"


def bold_min_per_column(metric_dict):
    """
    metric_dict[model][dataset] = value
    返回一个集合 {(model, dataset), ...} 表示每列最小值位置
    """
    best = set()
    for dataset in DATASET_ORDER:
        vals = []
        for model in MODEL_ORDER:
            v = metric_dict.get(model, {}).get(dataset, None)
            if v is not None and np.isfinite(v):
                vals.append((model, v))
        if not vals:
            continue
        min_val = min(v for _, v in vals)
        for model, v in vals:
            if np.isclose(v, min_val, rtol=1e-12, atol=1e-15):
                best.add((model, dataset))
    return best


def latex_cell(value, is_best=False, digits=4):
    s = format_num(value, digits=digits)
    if s == "--":
        return s
    return rf"\textbf{{{s}}}" if is_best else s


def collect_results(root: Path):
    train_metric = {m: {} for m in MODEL_ORDER}      # s/iter
    infer_metric = {m: {} for m in MODEL_ORDER}      # ms/sample
    raw_info = []

    for model in MODEL_ORDER:
        for dataset in DATASET_ORDER:
            train_info_path = root / model / dataset / "train_info.mat"
            result_path = root / model / dataset / "result.mat"

            train_s_per_iter = None
            infer_ms_per_sample = None

            try:
                train_s_per_iter, n_iter, total_train_time = read_train_info(train_info_path)
            except Exception as e:
                n_iter, total_train_time = None, None
                print(f"[WARN] Failed to read {train_info_path}: {e}")

            try:
                sec_per_sample, infer_ms_per_sample = read_result_info(result_path)
            except Exception as e:
                sec_per_sample = None
                print(f"[WARN] Failed to read {result_path}: {e}")

            train_metric[model][dataset] = train_s_per_iter
            infer_metric[model][dataset] = infer_ms_per_sample

            raw_info.append({
                "model": model,
                "dataset": dataset,
                "train_s_per_iter": train_s_per_iter,
                "infer_ms_per_sample": infer_ms_per_sample,
                "n_iter": n_iter,
                "total_train_time_sec": total_train_time,
            })

    return train_metric, infer_metric, raw_info


def print_raw_summary(raw_info):
    print("\n" + "=" * 100)
    print("RAW SUMMARY")
    print("=" * 100)
    for item in raw_info:
        print(
            f"{item['model']:9s} | {item['dataset']:22s} | "
            f"train(s/iter) = {format_num(item['train_s_per_iter']) :>10s} | "
            f"infer(ms/sample) = {format_num(item['infer_ms_per_sample']) :>10s} | "
            f"iters = {str(item['n_iter']):>6s} | "
            f"total_train_time(s) = {format_num(item['total_train_time_sec'])}"
        )


def print_metric_matrix(metric_dict, title, digits=4):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)

    header = ["Model"] + [DATASET_HEADERS[d] for d in DATASET_ORDER]
    col_widths = [12] + [12] * len(DATASET_ORDER)

    line = " | ".join(f"{h:<{w}}" for h, w in zip(header, col_widths))
    print(line)
    print("-" * len(line))

    for model in MODEL_ORDER:
        row = [MODEL_TITLES[model]]
        for dataset in DATASET_ORDER:
            row.append(format_num(metric_dict[model][dataset], digits=digits))
        print(" | ".join(f"{x:<{w}}" for x, w in zip(row, col_widths)))


def generate_latex_table(train_metric, infer_metric, digits_train=4, digits_infer=4):
    best_train = bold_min_per_column(train_metric)
    best_infer = bold_min_per_column(infer_metric)

    lines = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(r"\scriptsize")
    lines.append(r"\caption{Training and inference time of different invertible models on benchmark datasets}")
    lines.append(r"\label{tab:time_consumption}")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.08}")
    lines.append(r"\resizebox{\columnwidth}{!}{%")
    lines.append(r"\begin{tabular}{c c|cccccc}")
    lines.append(r"\toprule")
    lines.append(r"\bfseries Type & \bfseries Model & \bfseries Moons & \bfseries Circles & \bfseries 8G & \bfseries GMix & \bfseries CCurve & \bfseries NMani \\")
    lines.append(r"\midrule")

    lines.append(r"\multirow{7}{*}{\shortstack{\bfseries Training\\\bfseries (s/iter)}}")
    for i, model in enumerate(MODEL_ORDER):
        cells = []
        for dataset in DATASET_ORDER:
            cells.append(
                latex_cell(
                    train_metric[model][dataset],
                    is_best=((model, dataset) in best_train),
                    digits=digits_train,
                )
            )
        prefix = "& " + MODEL_TITLES[model]
        row = prefix + " & " + " & ".join(cells) + r" \\"
        lines.append(row)

    lines.append(r"\midrule")
    lines.append(r"\multirow{7}{*}{\shortstack{\bfseries Inference\\\bfseries (ms/sample)}}")
    for i, model in enumerate(MODEL_ORDER):
        cells = []
        for dataset in DATASET_ORDER:
            cells.append(
                latex_cell(
                    infer_metric[model][dataset],
                    is_best=((model, dataset) in best_infer),
                    digits=digits_infer,
                )
            )
        prefix = "& " + MODEL_TITLES[model]
        row = prefix + " & " + " & ".join(cells) + r" \\"
        lines.append(row)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\vspace{2pt}")
    lines.append(r"\begin{minipage}{\columnwidth}")
    lines.append(r"\footnotesize")
    lines.append(
        r"Abbreviations: 8G = \texttt{8gaussians\_2d}, GMix = \texttt{gaussian\_mixture\_hd}, "
        r"CCurve = \texttt{correlated\_curve\_hd}, and NMani = \texttt{nonlinear\_manifold\_hd}. "
        r"Training time is reported in seconds per iteration, and inference time is reported in milliseconds per sample. "
        r"Bold values indicate the best result in each column within each time metric."
    )
    lines.append(r"\end{minipage}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".", help="根目录，下面应包含 ac/glow/iaf/iresnet/nice/realnvp/revnet")
    parser.add_argument("--digits-train", type=int, default=4, help="训练时间保留小数位数")
    parser.add_argument("--digits-infer", type=int, default=4, help="测试时间保留小数位数")
    args = parser.parse_args()

    root = Path(args.root).resolve()

    train_metric, infer_metric, raw_info = collect_results(root)

    print_raw_summary(raw_info)
    print_metric_matrix(train_metric, "TRAINING TIME (s/iter)", digits=args.digits_train)
    print_metric_matrix(infer_metric, "INFERENCE TIME (ms/sample)", digits=args.digits_infer)

    latex_table = generate_latex_table(
        train_metric,
        infer_metric,
        digits_train=args.digits_train,
        digits_infer=args.digits_infer,
    )

    print("\n" + "=" * 100)
    print("LATEX TABLE")
    print("=" * 100)
    print(latex_table)


if __name__ == "__main__":
    main()
