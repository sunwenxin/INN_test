import argparse
import math
import numpy as np
from sklearn import datasets


TWO_D_BENCHMARKS = [
    "moons_2d",
    "circles_2d",
    "8gaussians_2d",
]

HIGH_D_BENCHMARKS = [
    "gaussian_mixture_hd",
    "correlated_curve_hd",
    "nonlinear_manifold_hd",
]

BENCHMARK_NAMES = TWO_D_BENCHMARKS + HIGH_D_BENCHMARKS

DEFAULT_DIMS = {
    "gaussian_mixture_hd": 16,
    "correlated_curve_hd": 20,
    "nonlinear_manifold_hd": 12,
}


# ---------------------------------------------------------------------
# clean data generators (no observation noise)
# ---------------------------------------------------------------------
def _clean_moons_2d(n_samples: int, seed: int) -> np.ndarray:
    x, _ = datasets.make_moons(n_samples=n_samples, noise=0.0, random_state=seed)
    x = x.astype(np.float32)
    x = x * 2.0 + np.array([-1.0, -0.2], dtype=np.float32)
    return x


def _clean_circles_2d(n_samples: int, seed: int) -> np.ndarray:
    x, _ = datasets.make_circles(n_samples=n_samples, factor=0.5, noise=0.0, random_state=seed)
    x = x.astype(np.float32)
    x = x * 3.0
    return x


def _clean_8gaussians_2d(n_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = 4.0
    centers = np.array([
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1 / math.sqrt(2), 1 / math.sqrt(2)),
        (1 / math.sqrt(2), -1 / math.sqrt(2)),
        (-1 / math.sqrt(2), 1 / math.sqrt(2)),
        (-1 / math.sqrt(2), -1 / math.sqrt(2)),
    ], dtype=np.float32) * scale
    idx = rng.integers(0, len(centers), size=n_samples)
    return (centers[idx] / 1.414).astype(np.float32)


def _clean_gaussian_mixture_hd(n_samples: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = np.zeros((4, dim), dtype=np.float32)
    amp = 2.8
    centers[0, :4] = [amp, amp, 0.0, 0.0]
    centers[1, :4] = [amp, -amp, 0.0, 0.0]
    centers[2, :4] = [-amp, amp, 0.0, 0.0]
    centers[3, :4] = [-amp, -amp, 0.0, 0.0]
    idx = rng.integers(0, 4, size=n_samples)
    x = centers[idx]
    mix = np.eye(dim, dtype=np.float32)
    for i in range(min(dim - 1, 5)):
        mix[i, i + 1] = 0.25
    return (x @ mix.T).astype(np.float32)


def _clean_correlated_curve_hd(n_samples: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = rng.uniform(-3.0, 3.0, size=n_samples).astype(np.float32)

    feats = [
        t,
        0.5 * t**2 - 1.0,
        np.sin(1.2 * t),
        np.cos(0.8 * t),
        t * np.sin(t),
        t * np.cos(t),
        np.sin(2.0 * t),
        np.cos(1.5 * t),
    ]
    x = np.stack(feats, axis=1)

    if dim > x.shape[1]:
        extra = []
        for k in range(dim - x.shape[1]):
            extra.append(np.sin((k + 2.5) * t) + 0.15 * (k + 1) * t)
        x = np.concatenate([x, np.stack(extra, axis=1)], axis=1)

    x = x[:, :dim]
    mix = np.eye(dim, dtype=np.float32)
    for i in range(min(dim - 2, 6)):
        mix[i, i + 1] = 0.35
        mix[i, i + 2] = -0.15
    return (x @ mix.T).astype(np.float32)


def _clean_nonlinear_manifold_hd(n_samples: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z1 = rng.uniform(-2.0, 2.0, size=n_samples).astype(np.float32)
    z2 = rng.uniform(-2.0, 2.0, size=n_samples).astype(np.float32)
    z3 = rng.uniform(-2.0, 2.0, size=n_samples).astype(np.float32)

    feats = np.stack([
        z1,
        z2,
        z3,
        np.sin(z1),
        np.cos(z2),
        z1 * z2,
        z2 * z3,
        z1 * z3,
        z1**2 - 1.0,
        z2**2 - 1.0,
        np.sin(z1 + z2),
        np.cos(z2 - z3),
        z1 + 0.5 * z3,
        z2 - 0.3 * z1,
        np.sin(z3),
        z3**2 - 1.0,
    ], axis=1)[:, :dim]

    proj = np.eye(dim, dtype=np.float32)
    for i in range(min(dim - 2, 6)):
        proj[i, i + 1] = 0.20
        proj[i, i + 2] = -0.10
    return (feats @ proj.T).astype(np.float32)


_DATASET_SPECS = {
    "moons_2d": {
        "kind": "2d",
        "default_dim": 2,
        "clean_fn": _clean_moons_2d,
        "noise_scale": 0.10,
    },
    "circles_2d": {
        "kind": "2d",
        "default_dim": 2,
        "clean_fn": _clean_circles_2d,
        "noise_scale": 0.12,
    },
    "8gaussians_2d": {
        "kind": "2d",
        "default_dim": 2,
        "clean_fn": _clean_8gaussians_2d,
        "noise_scale": 0.35,
    },
    "gaussian_mixture_hd": {
        "kind": "hd",
        "default_dim": DEFAULT_DIMS["gaussian_mixture_hd"],
        "clean_fn": _clean_gaussian_mixture_hd,
        "noise_scale": 0.30,
    },
    "correlated_curve_hd": {
        "kind": "hd",
        "default_dim": DEFAULT_DIMS["correlated_curve_hd"],
        "clean_fn": _clean_correlated_curve_hd,
        "noise_scale": 0.18,
    },
    "nonlinear_manifold_hd": {
        "kind": "hd",
        "default_dim": DEFAULT_DIMS["nonlinear_manifold_hd"],
        "clean_fn": _clean_nonlinear_manifold_hd,
        "noise_scale": 0.16,
    },
}


# ---------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------
def sample_clean_data(name: str, n_samples: int, seed: int = 0, dim: int | None = None) -> np.ndarray:
    key = name.lower()
    if key not in _DATASET_SPECS:
        raise ValueError(f"Unknown benchmark '{name}'. Available: {', '.join(BENCHMARK_NAMES)}")

    spec = _DATASET_SPECS[key]
    true_dim = dim or spec["default_dim"]
    clean_fn = spec["clean_fn"]

    if spec["kind"] == "2d":
        return clean_fn(n_samples, seed).astype(np.float32)
    return clean_fn(n_samples, true_dim, seed).astype(np.float32)


def sample_benchmark_data(name: str, n_samples: int, seed: int = 0, dim: int | None = None) -> np.ndarray:
    """Normal data = clean data + bounded uniform noise."""
    key = name.lower()
    if key not in _DATASET_SPECS:
        raise ValueError(f"Unknown benchmark '{name}'. Available: {', '.join(BENCHMARK_NAMES)}")

    spec = _DATASET_SPECS[key]
    rng = np.random.default_rng(seed + 123)
    clean = sample_clean_data(key, n_samples, seed=seed, dim=dim)
    a = float(spec["noise_scale"])
    noise = rng.uniform(low=-a, high=a, size=clean.shape).astype(np.float32)
    return (clean + noise).astype(np.float32)


def _min_linf_distance_to_reference(
    points: np.ndarray,
    reference: np.ndarray,
    point_chunk: int = 256,
    ref_chunk: int = 1024,
) -> np.ndarray:
    """Return min_j ||points_i - reference_j||_inf for each point_i."""
    points = np.asarray(points, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)

    out = np.full(points.shape[0], np.inf, dtype=np.float32)

    for i in range(0, points.shape[0], point_chunk):
        p = points[i:i + point_chunk]
        best = np.full(p.shape[0], np.inf, dtype=np.float32)

        for j in range(0, reference.shape[0], ref_chunk):
            r = reference[j:j + ref_chunk]
            dist = np.max(np.abs(p[:, None, :] - r[None, :, :]), axis=2)
            best = np.minimum(best, np.min(dist, axis=1))

        out[i:i + point_chunk] = best

    return out


def sample_uniform_outliers(
    name: str,
    n_samples: int,
    seed: int = 0,
    dim: int | None = None,
    outer_factor: float = 2.5,
    margin: float = 0.0,
    clean_ref_size: int = 6000,
    proposal_batch_size: int = 4096,
    max_rounds: int = 2000,
) -> np.ndarray:
    """Strict support-outside outliers by rejection sampling.

    Normal support:
        S = union_i {x : ||x - c_i||_inf <= a}
    where c_i are clean reference points and a is the uniform noise radius.

    Accepted outliers satisfy:
        min_i ||x - c_i||_inf > a + margin
    """
    key = name.lower()
    if key not in _DATASET_SPECS:
        raise ValueError(f"Unknown benchmark '{name}'. Available: {', '.join(BENCHMARK_NAMES)}")

    spec = _DATASET_SPECS[key]
    true_dim = dim or spec["default_dim"]
    a = float(spec["noise_scale"])

    if outer_factor <= 1.0:
        raise ValueError("outer_factor must be > 1.0")
    if clean_ref_size < 100:
        raise ValueError("clean_ref_size must be >= 100")

    rng = np.random.default_rng(seed + 999)

    # Dense clean reference set approximating the whole clean manifold.
    clean_ref = sample_clean_data(key, clean_ref_size, seed=seed + 2024, dim=true_dim)

    accepted = []
    total = 0
    rounds = 0

    while total < n_samples:
        rounds += 1
        if rounds > max_rounds:
            raise RuntimeError(
                "Failed to collect enough outliers. "
                "Increase outer_factor / clean_ref_size / max_rounds."
            )

        idx = rng.integers(0, clean_ref.shape[0], size=proposal_batch_size)
        base = clean_ref[idx]

        # Propose from a larger box around the same clean structure.
        noise = rng.uniform(
            low=-outer_factor * a,
            high=outer_factor * a,
            size=(proposal_batch_size, true_dim),
        ).astype(np.float32)
        cand = (base + noise).astype(np.float32)

        # Strict test against the WHOLE normal support, not just the chosen base point.
        min_d = _min_linf_distance_to_reference(cand, clean_ref)
        keep = cand[min_d > (a + margin)]

        if keep.shape[0] > 0:
            accepted.append(keep)
            total += keep.shape[0]

    return np.concatenate(accepted, axis=0)[:n_samples].astype(np.float32)


def make_outlier_benchmark(
    name: str,
    n_train: int = 4000,
    n_test_inlier: int = 2000,
    n_test_outlier: int = 2000,
    seed: int = 0,
    dim: int | None = None,
    outlier_outer_factor: float = 2.5,
    outlier_margin: float = 0.0,
):
    train = sample_benchmark_data(name, n_train, seed=seed, dim=dim)
    test_inlier = sample_benchmark_data(name, n_test_inlier, seed=seed + 1, dim=dim)
    test_outlier = sample_uniform_outliers(
        name,
        n_test_outlier,
        seed=seed + 2,
        dim=dim,
        outer_factor=outlier_outer_factor,
        margin=outlier_margin,
    )

    test_x = np.concatenate([test_inlier, test_outlier], axis=0).astype(np.float32)
    test_y = np.concatenate([
        np.zeros(n_test_inlier, dtype=np.int64),
        np.ones(n_test_outlier, dtype=np.int64),
    ])

    return {
        "name": name,
        "dim": int(train.shape[1]),
        "train": train,
        "test_inlier": test_inlier,
        "test_outlier": test_outlier,
        "test_x": test_x,
        "test_y": test_y,
    }


# ---------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------
def _demo_plot_2d(
    name: str,
    n_clean: int,
    n_normal: int,
    n_outliers: int,
    seed: int,
    outer_factor: float,
    margin: float,
):
    import matplotlib.pyplot as plt

    clean = sample_clean_data(name, n_clean, seed=seed)
    normal = sample_benchmark_data(name, n_normal, seed=seed + 1)
    outliers = sample_uniform_outliers(
        name,
        n_outliers,
        seed=seed + 2,
        outer_factor=outer_factor,
        margin=margin,
        clean_ref_size=max(6000, n_clean * 3),
    )

    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    ax.scatter(clean[:, 0], clean[:, 1], s=8, alpha=0.20, label="clean")
    ax.scatter(normal[:, 0], normal[:, 1], s=10, alpha=0.35, label="normal = clean + uniform noise")
    ax.scatter(outliers[:, 0], outliers[:, 1], s=18, marker="x", alpha=0.90, label="strict outliers")
    ax.set_title(name)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.show()


def _demo_plot_hd(
    name: str,
    dim: int,
    n_clean: int,
    n_normal: int,
    n_outliers: int,
    seed: int,
    outer_factor: float,
    margin: float,
):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    clean = sample_clean_data(name, n_clean, seed=seed, dim=dim)
    normal = sample_benchmark_data(name, n_normal, seed=seed + 1, dim=dim)
    outliers = sample_uniform_outliers(
        name,
        n_outliers,
        seed=seed + 2,
        dim=dim,
        outer_factor=outer_factor,
        margin=margin,
        clean_ref_size=max(6000, n_clean * 2),
    )

    all_x = np.concatenate([clean, normal, outliers], axis=0)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(all_x)

    a = len(clean)
    b = a + len(normal)

    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    ax.scatter(proj[:a, 0], proj[:a, 1], s=8, alpha=0.20, label="clean")
    ax.scatter(proj[a:b, 0], proj[a:b, 1], s=10, alpha=0.35, label="normal = clean + uniform noise")
    ax.scatter(proj[b:, 0], proj[b:, 1], s=18, marker="x", alpha=0.90, label="strict outliers")
    ax.set_title(f"{name} (PCA)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Strict outlier benchmark: clean + bounded uniform noise vs support-outside rejection-sampled outliers."
    )
    parser.add_argument("--name", type=str, default="all", choices=["all"] + BENCHMARK_NAMES)
    parser.add_argument("--n-clean", type=int, default=1200)
    parser.add_argument("--n-normal", type=int, default=1200)
    parser.add_argument("--n-outliers", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outer-factor", type=float, default=2.5)
    parser.add_argument("--margin", type=float, default=0.0)
    args = parser.parse_args()

    print("Construction rule:")
    print("normal  = clean data + bounded uniform noise")
    print("outlier = candidate points around clean data, kept only if they are")
    print("          strictly OUTSIDE the whole normal support under L_inf distance")
    print(f"outer_factor={args.outer_factor}, margin={args.margin}")

    names = BENCHMARK_NAMES if args.name == "all" else [args.name]
    for name in names:
        if name in TWO_D_BENCHMARKS:
            _demo_plot_2d(
                name=name,
                n_clean=args.n_clean,
                n_normal=args.n_normal,
                n_outliers=args.n_outliers,
                seed=args.seed,
                outer_factor=args.outer_factor,
                margin=args.margin,
            )
        else:
            _demo_plot_hd(
                name=name,
                dim=DEFAULT_DIMS[name],
                n_clean=args.n_clean,
                n_normal=args.n_normal,
                n_outliers=args.n_outliers,
                seed=args.seed,
                outer_factor=args.outer_factor,
                margin=args.margin,
            )
