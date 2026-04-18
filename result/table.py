import pandas as pd
import numpy as np

# ========= 1. 读取 CSV =========
csv_path = "summary_test.csv"
df = pd.read_csv(csv_path)

# ========= 2. 名称映射 =========
dataset_order = [
    "moons_2d",
    "circles_2d",
    "8gaussians_2d",
    "gaussian_mixture_hd",
    "correlated_curve_hd",
    "nonlinear_manifold_hd",
]

dataset_display = {
    "moons_2d": "Moons",
    "circles_2d": "Circles",
    "8gaussians_2d": "8G",
    "gaussian_mixture_hd": "GMix",
    "correlated_curve_hd": "CCurve",
    "nonlinear_manifold_hd": "NMani",
}

model_order = [
    "nice",
    "realnvp",
    "revnet",
    "glow",
    "ac",
    "iaf",
    "iresnet",
]

model_display = {
    "nice": "NICE",
    "realnvp": "RealNVP",
    "revnet": "RevNet",
    "glow": "Glow",
    "ac": "AC",
    "iaf": "IAF",
    "iresnet": "i-ResNet",
}

# ========= 3. 计算 Accuracy =========
# 这里直接根据 tp/tn/fp/fn 算，更稳妥
df["accuracy"] = (df["tp"] + df["tn"]) / (df["tp"] + df["tn"] + df["fp"] + df["fn"]) * 100

# 也统一转成百分数
df["fpr_pct"] = df["false_positive_rate"] * 100
df["fnr_pct"] = df["false_negative_rate"] * 100

# ========= 4. 构造透视表 =========
fpr_table = df.pivot(index="model", columns="dataset", values="fpr_pct").reindex(index=model_order, columns=dataset_order)
fnr_table = df.pivot(index="model", columns="dataset", values="fnr_pct").reindex(index=model_order, columns=dataset_order)
acc_table = df.pivot(index="model", columns="dataset", values="accuracy").reindex(index=model_order, columns=dataset_order)

# ========= 5. 找每列最优 =========
# FPR / FNR 越小越好；Accuracy 越大越好
best_fpr = fpr_table.min(axis=0)
best_fnr = fnr_table.min(axis=0)
best_acc = acc_table.max(axis=0)

def fmt_value(x: float) -> str:
    return f"{x:.1f}"

def maybe_bold(x: float, best: float, larger_is_better: bool) -> str:
    if pd.isna(x):
        return "--"
    is_best = np.isclose(x, best, atol=1e-12)
    s = fmt_value(x)
    return rf"\textbf{{{s}}}" if is_best else s

# ========= 6. 生成每一行 =========
row_lines = []
for model in model_order:
    model_name = model_display[model]

    fpr_vals = [
        maybe_bold(fpr_table.loc[model, ds], best_fpr[ds], larger_is_better=False)
        for ds in dataset_order
    ]
    fnr_vals = [
        maybe_bold(fnr_table.loc[model, ds], best_fnr[ds], larger_is_better=False)
        for ds in dataset_order
    ]
    acc_vals = [
        maybe_bold(acc_table.loc[model, ds], best_acc[ds], larger_is_better=True)
        for ds in dataset_order
    ]

    row = (
        f"{model_name:<8} & "
        + " & ".join(fpr_vals)
        + " & "
        + " & ".join(fnr_vals)
        + " & "
        + " & ".join(acc_vals)
        + r" \\"
    )
    row_lines.append(row)

# ========= 7. 拼接 LaTeX 表格 =========
latex_table = rf"""
\begin{{table*}}[!t]
\centering
\scriptsize
\caption{{False positive rates, false negative rates, and accuracies of different invertible models on the six benchmark datasets}}
\label{{tab:fp_fn_outlier_benchmark}}
\setlength{{\tabcolsep}}{{2.4pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{c|cccccc||cccccc||cccccc}}
\toprule
\multirow{{2}}{{*}}{{\bfseries Models}} &
\multicolumn{{6}}{{c||}}{{\bfseries False positive rate (\%)}} &
\multicolumn{{6}}{{c||}}{{\bfseries False negative rate (\%)}} &
\multicolumn{{6}}{{c}}{{\bfseries Accuracy (\%)}} \\
\cmidrule(lr){{2-7}}\cmidrule(lr){{8-13}}\cmidrule(lr){{14-19}}
& Moons & Circles & 8G & GMix & CCurve & NMani
& Moons & Circles & 8G & GMix & CCurve & NMani
& Moons & Circles & 8G & GMix & CCurve & NMani \\
\midrule
{chr(10).join(row_lines)}
\bottomrule
\end{{tabular}}%
}}
\vspace{{2pt}}
\begin{{minipage}}{{\textwidth}}
\footnotesize
Abbreviations: 8G = \texttt{{8gaussians\_2d}}, GMix = \texttt{{gaussian\_mixture\_hd}}, CCurve = \texttt{{correlated\_curve\_hd}}, and NMani = \texttt{{nonlinear\_manifold\_hd}}. Accuracy is computed from the confusion matrix as $(TP+TN)/(TP+TN+FP+FN)$. Bold values indicate the best result in each column.
\end{{minipage}}
\end{{table*}}
"""

print(latex_table)
