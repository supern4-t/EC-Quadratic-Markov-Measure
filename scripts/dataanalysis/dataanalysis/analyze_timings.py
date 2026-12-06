import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

INPUT_CSV = os.path.join("images", ".ecqmmf_runs", "timings.csv")
OUT_DIR = os.path.join("scripts", "dataanalysis", "conclusions")
os.makedirs(OUT_DIR, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["ms_per_iter"] = df["elapsed_ms"] / df["iterations_run"]
    df["image_name"] = df["input_path"].apply(lambda p: os.path.basename(str(p)))
    return df


def summarize_design(df: pd.DataFrame) -> pd.DataFrame:
    """Explain why each optimizer has 30, 150, 240, or 300 runs."""
    design = (
        df.groupby("optimizer")
        .agg(
            total_runs=("experiment_id", "count"),
            unique_experiments=("experiment_id", "nunique"),
            images_per_experiment=("image_name", lambda s: s.nunique()),
            thread_counts=("threads", lambda s: sorted(s.unique().tolist())),
            block_configs=(
                "block_x",
                lambda s: sorted(
                    set(zip(df.loc[s.index, "block_x"], df.loc[s.index, "block_y"]))
                ),
            ),
        )
        .reset_index()
        .sort_values("total_runs", ascending=False)
    )
    design.to_csv(os.path.join(OUT_DIR, "experiment_design_breakdown.csv"), index=False)
    return design


def summarize_experiments(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "experiment_id",
        "optimizer",
        "threads",
        "block_x",
        "block_y",
        "lambda",
        "max_iter",
        "tol",
        "stop_when_converged",
    ]
    agg = (
        df.groupby(group_cols)
        .agg(
            n_images=("image_name", "count"),
            elapsed_mean=("elapsed_ms", "mean"),
            elapsed_std=("elapsed_ms", "std"),
            elapsed_median=("elapsed_ms", "median"),
            elapsed_min=("elapsed_ms", "min"),
            elapsed_max=("elapsed_ms", "max"),
            iters_mean=("iterations_run", "mean"),
            iters_std=("iterations_run", "std"),
            iters_min=("iterations_run", "min"),
            iters_max=("iterations_run", "max"),
            ms_per_iter_mean=("ms_per_iter", "mean"),
            final_mse_mean=("final_mse", "mean"),
            final_mse_median=("final_mse", "median"),
            final_mse_max=("final_mse", "max"),
        )
        .reset_index()
        .sort_values(["lambda", "max_iter", "stop_when_converged", "tol", "elapsed_mean"])
    )
    agg.to_csv(os.path.join(OUT_DIR, "summary_by_experiment.csv"), index=False)
    return agg


def analyze_openmp_scaling(summary: pd.DataFrame) -> pd.DataFrame:
    base = summary[
        (summary["lambda"] == 1.0)
        & (summary["max_iter"] == 40)
        & (summary["stop_when_converged"] == 0)
    ].copy()

    seq_times = {
        "gauss-seidel-omp": base.loc[
            base["optimizer"] == "gauss-seidel-seq", "elapsed_mean"
        ].values[0],
        "jacobi-omp": base.loc[
            base["optimizer"] == "jacobi-seq", "elapsed_mean"
        ].values[0],
    }

    omp = base[base["optimizer"].isin(["gauss-seidel-omp", "jacobi-omp"])].copy()
    omp["seq_baseline_ms"] = omp["optimizer"].map(seq_times)
    omp["speedup_vs_seq"] = omp["seq_baseline_ms"] / omp["elapsed_mean"]

    t1_times = omp[omp["threads"] == 1].set_index("optimizer")["elapsed_mean"].to_dict()
    omp["omp_t1_ms"] = omp["optimizer"].map(t1_times)
    omp["speedup_vs_t1"] = omp["omp_t1_ms"] / omp["elapsed_mean"]
    omp["efficiency_vs_seq_pct"] = (omp["speedup_vs_seq"] / omp["threads"]) * 100.0
    omp["efficiency_vs_t1_pct"] = (omp["speedup_vs_t1"] / omp["threads"]) * 100.0

    omp = omp.sort_values(["optimizer", "threads"]).reset_index(drop=True)
    # Marginal gain from doubling threads
    omp["prev_elapsed_ms"] = omp.groupby("optimizer")["elapsed_mean"].shift(1)
    omp["marginal_speedup_step"] = omp["prev_elapsed_ms"] / omp["elapsed_mean"]
    omp.to_csv(os.path.join(OUT_DIR, "openmp_scaling.csv"), index=False)
    return omp


def analyze_cuda(summary: pd.DataFrame) -> pd.DataFrame:
    base = summary[
        (summary["lambda"] == 1.0)
        & (summary["max_iter"] == 40)
        & (summary["stop_when_converged"] == 0)
    ].copy()

    gs_seq = base.loc[base["optimizer"] == "gauss-seidel-seq", "elapsed_mean"].values[0]
    jac_seq = base.loc[base["optimizer"] == "jacobi-seq", "elapsed_mean"].values[0]
    gs_omp_best = base.loc[base["optimizer"] == "gauss-seidel-omp", "elapsed_mean"].min()
    jac_omp_best = base.loc[base["optimizer"] == "jacobi-omp", "elapsed_mean"].min()

    cuda = base[base["optimizer"].isin(["gauss-seidel-rb-cuda", "jacobi-cuda"])].copy()
    cuda["block_cfg"] = cuda["block_x"].astype(str) + "x" + cuda["block_y"].astype(str)
    cuda["seq_baseline_ms"] = np.where(
        cuda["optimizer"] == "gauss-seidel-rb-cuda", gs_seq, jac_seq
    )
    cuda["omp_best_ms"] = np.where(
        cuda["optimizer"] == "gauss-seidel-rb-cuda", gs_omp_best, jac_omp_best
    )
    cuda["speedup_vs_seq"] = cuda["seq_baseline_ms"] / cuda["elapsed_mean"]
    cuda["speedup_vs_best_omp"] = cuda["omp_best_ms"] / cuda["elapsed_mean"]
    cuda = cuda.sort_values(["optimizer", "elapsed_mean"])
    cuda.to_csv(os.path.join(OUT_DIR, "cuda_comparison.csv"), index=False)
    return cuda


def analyze_convergence_tradeoffs(df: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    conv = summary[(summary["lambda"] == 1.0) & (summary["max_iter"] == 80)].copy()
    conv["mode"] = np.where(
        conv["stop_when_converged"] == 0,
        "Fixed (80 iters)",
        "Early-stop (tol=" + conv["tol"].astype(str) + ")",
    )
    conv = conv.sort_values(["optimizer", "stop_when_converged", "tol"])
    conv.to_csv(os.path.join(OUT_DIR, "convergence_tradeoffs.csv"), index=False)

    # Also save per-image early-convergence correlation between GS and Jacobi
    conv1 = df[
        (df["lambda"] == 1.0)
        & (df["max_iter"] == 80)
        & (df["stop_when_converged"] == 1)
    ].copy()
    piv_iters = conv1.pivot_table(
        index=["tol", "image_name"], columns="optimizer", values="iterations_run"
    ).reset_index()
    piv_iters["jacobi_vs_gs_rb_ratio"] = (
        piv_iters["jacobi-cuda"] / piv_iters["gauss-seidel-rb-cuda"]
    )
    piv_iters.to_csv(
        os.path.join(OUT_DIR, "per_image_convergence_iters.csv"), index=False
    )
    return conv


def analyze_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Check per-image result consistency across implementations of the same algorithm."""
    base = df[
        (df["lambda"] == 1.0)
        & (df["max_iter"] == 40)
        & (df["stop_when_converged"] == 0)
    ].copy()
    piv = base.pivot(index="image_name", columns="experiment_id", values="final_mse")

    rows = []
    # Jacobi family vs jacobi-seq
    jac_ref = "jacobi__cpu__l1__n40__e0p0001__conv0"
    for col in sorted(c for c in piv.columns if c.startswith("jacobi__")):
        diff = (piv[col] - piv[jac_ref]).abs()
        rel = diff / piv[jac_ref].replace(0, np.nan)
        rows.append(
            {
                "algorithm_family": "Jacobi (vs jacobi-seq)",
                "experiment_id": col,
                "max_abs_mse_diff": diff.max(),
                "mean_abs_mse_diff": diff.mean(),
                "max_rel_mse_diff": rel.max(),
            }
        )

    # Red-Black GS family vs red-black openmp-t1
    rb_ref = "red-black__openmp-t1__l1__n40__e0p0001__conv0"
    for col in sorted(c for c in piv.columns if c.startswith("red-black__")):
        diff = (piv[col] - piv[rb_ref]).abs()
        rows.append(
            {
                "algorithm_family": "Red-Black GS (vs openmp-t1)",
                "experiment_id": col,
                "max_abs_mse_diff": diff.max(),
                "mean_abs_mse_diff": diff.mean(),
                "max_rel_mse_diff": np.nan,  # near machine epsilon (~1e-15)
            }
        )

    # Lexicographical GS vs Red-Black GS
    gs_seq = "gauss-seidel__cpu__l1__n40__e0p0001__conv0"
    diff_gs = (piv[gs_seq] - piv[rb_ref]).abs()
    rows.append(
        {
            "algorithm_family": "Lexicographical GS vs Red-Black GS",
            "experiment_id": gs_seq,
            "max_abs_mse_diff": diff_gs.max(),
            "mean_abs_mse_diff": diff_gs.mean(),
            "max_rel_mse_diff": np.nan,
        }
    )

    cons_df = pd.DataFrame(rows)
    cons_df.to_csv(os.path.join(OUT_DIR, "implementation_consistency.csv"), index=False)
    return cons_df


def plot_backend_comparison(summary: pd.DataFrame):
    base = summary[
        (summary["lambda"] == 1.0)
        & (summary["max_iter"] == 40)
        & (summary["stop_when_converged"] == 0)
    ].copy()

    def label_row(r):
        if r["optimizer"] in ["gauss-seidel-seq", "jacobi-seq"]:
            return r["optimizer"]
        if "omp" in r["optimizer"]:
            return f"{r['optimizer']} (t={r['threads']})"
        return f"{r['optimizer']} ({r['block_x']}x{r['block_y']})"

    base["label"] = base.apply(label_row, axis=1)
    base = base.sort_values("elapsed_mean", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [
        "#2ca02c" if "cuda" in l else ("#1f77b4" if "omp" in l else "#d62728")
        for l in base["label"]
    ]
    bars = ax.barh(
        base["label"], base["elapsed_mean"], color=colors, edgecolor="black", alpha=0.88
    )
    ax.set_xscale("log")
    ax.set_xlabel("Mean Elapsed Time (ms, log scale)")
    ax.set_title("Backend & Configuration Comparison (lambda=1.0, max_iter=40, conv=0)")

    for bar, val in zip(bars, base["elapsed_mean"]):
        ax.text(
            val * 1.08,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f} ms",
            va="center",
            fontsize=8.5,
        )

    ax.set_xlim(right=base["elapsed_mean"].max() * 2.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_backend_comparison.png"))
    plt.close(fig)


def plot_openmp_scaling(omp: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for opt, grp in omp.groupby("optimizer"):
        axes[0].plot(
            grp["threads"], grp["speedup_vs_seq"], marker="o", linewidth=2, label=opt
        )
        axes[1].plot(
            grp["threads"],
            grp["efficiency_vs_seq_pct"],
            marker="s",
            linewidth=2,
            label=opt,
        )

    threads_vals = sorted(omp["threads"].unique())
    axes[0].plot(threads_vals, threads_vals, "--", color="gray", label="Ideal Linear")
    axes[0].axvline(8, linestyle=":", color="#ff7f0e", alpha=0.8, label="Sweetspot (8 threads)")
    axes[0].set_title("OpenMP Speedup vs. Sequential Baseline")
    axes[0].set_xlabel("Threads")
    axes[0].set_ylabel("Speedup (T_seq / T_omp)")
    axes[0].set_xticks(threads_vals)
    axes[0].legend()

    axes[1].axhline(100, linestyle="--", color="gray", label="Ideal (100%)")
    axes[1].axvline(8, linestyle=":", color="#ff7f0e", alpha=0.8, label="Sweetspot (8 threads)")
    axes[1].set_title("OpenMP Parallel Efficiency")
    axes[1].set_xlabel("Threads")
    axes[1].set_ylabel("Efficiency (%)")
    axes[1].set_xticks(threads_vals)
    axes[1].set_ylim(0, 115)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_openmp_scaling.png"))
    plt.close(fig)


def plot_cuda_blocks(cuda: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        data=cuda,
        x="block_cfg",
        y="elapsed_mean",
        hue="optimizer",
        order=["8x8", "16x16", "32x8"],
        ax=ax,
    )
    ax.set_title("CUDA Block Size Comparison (lambda=1.0, max_iter=40)")
    ax.set_xlabel("CUDA Block Dimensions (block_x x block_y)")
    ax.set_ylabel("Mean Elapsed Time (ms)")

    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(
                f"{h:.2f} ms",
                (p.get_x() + p.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=8.5,
                xytext=(0, 3),
                textcoords="offset points",
            )

    ax.set_ylim(0, cuda["elapsed_mean"].max() * 1.2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_cuda_block_sizes.png"))
    plt.close(fig)


def plot_convergence_tradeoffs(df: pd.DataFrame, conv: pd.DataFrame):
    order = [
        "Early-stop (tol=0.01)",
        "Early-stop (tol=0.001)",
        "Early-stop (tol=0.0001)",
        "Fixed (80 iters)",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    sns.barplot(
        data=conv, x="mode", y="elapsed_mean", hue="optimizer", order=order, ax=axes[0]
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Elapsed Time vs. Tolerance (max_iter=80)")
    axes[0].set_xlabel("Stopping Criterion")
    axes[0].set_ylabel("Mean Elapsed Time (ms, log scale)")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=conv, x="mode", y="iters_mean", hue="optimizer", order=order, ax=axes[1]
    )
    axes[1].set_title("Iterations Run vs. Tolerance (max_iter=80)")
    axes[1].set_xlabel("Stopping Criterion")
    axes[1].set_ylabel("Mean Iterations Run")
    axes[1].tick_params(axis="x", rotation=20)

    # Panel 3: Per-image iteration distribution for tol=0.0001
    conv_tight = df[
        (df["lambda"] == 1.0)
        & (df["max_iter"] == 80)
        & (df["stop_when_converged"] == 1)
        & (df["tol"] == 0.0001)
    ]
    sns.boxplot(
        data=conv_tight,
        x="optimizer",
        y="iterations_run",
        order=["gauss-seidel-rb-cuda", "gauss-seidel-seq", "jacobi-cuda"],
        ax=axes[2],
    )
    axes[2].set_title("Per-Image Iterations to Converge (tol=0.0001)")
    axes[2].set_xlabel("Optimizer")
    axes[2].set_ylabel("Iterations Run (30 images)")
    axes[2].tick_params(axis="x", rotation=12)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_convergence_tradeoffs.png"))
    plt.close(fig)


def plot_iter_and_lambda(summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    iter_df = summary[
        (summary["lambda"] == 1.0)
        & (summary["stop_when_converged"] == 0)
        & (
            summary["optimizer"].isin(
                ["gauss-seidel-seq", "gauss-seidel-rb-cuda", "jacobi-cuda"]
            )
        )
    ]
    iter_df = iter_df[
        ~((iter_df["optimizer"].str.contains("cuda")) & (iter_df["block_x"] != 8))
    ]

    for opt, grp in iter_df.groupby("optimizer"):
        grp = grp.sort_values("max_iter")
        axes[0].plot(
            grp["max_iter"], grp["elapsed_mean"], marker="o", linewidth=2, label=opt
        )
    axes[0].set_yscale("log")
    axes[0].set_title("Elapsed Time vs. Max Iterations (lambda=1.0, conv=0)")
    axes[0].set_xlabel("max_iter")
    axes[0].set_ylabel("Mean Elapsed Time (ms, log scale)")
    axes[0].set_xticks([20, 40, 80])
    axes[0].legend()

    lam_df = summary[
        (summary["max_iter"] == 40)
        & (summary["stop_when_converged"] == 0)
        & (
            summary["optimizer"].isin(
                ["gauss-seidel-seq", "gauss-seidel-rb-cuda", "jacobi-cuda"]
            )
        )
    ]
    lam_df = lam_df[
        ~((lam_df["optimizer"].str.contains("cuda")) & (lam_df["block_x"] != 8))
    ]

    for opt, grp in lam_df.groupby("optimizer"):
        grp = grp.sort_values("lambda")
        axes[1].plot(
            grp["lambda"], grp["final_mse_mean"], marker="s", linewidth=2, label=opt
        )
    axes[1].set_yscale("log")
    axes[1].set_title("Final MSE vs. Lambda (max_iter=40, conv=0)")
    axes[1].set_xlabel("lambda")
    axes[1].set_ylabel("Mean Final MSE (log scale)")
    axes[1].set_xticks([0.5, 1.0, 2.0])
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_iter_and_lambda_scaling.png"))
    plt.close(fig)


def plot_consistency(df: pd.DataFrame):
    """Visualize per-image final_mse consistency across implementations."""
    base = df[
        (df["lambda"] == 1.0)
        & (df["max_iter"] == 40)
        & (df["stop_when_converged"] == 0)
    ].copy()
    piv = base.pivot(index="image_name", columns="experiment_id", values="final_mse")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Jacobi implementations
    jac_seq = piv["jacobi__cpu__l1__n40__e0p0001__conv0"]
    jac_omp16 = piv["jacobi__openmp-t16__l1__n40__e0p0001__conv0"]
    jac_cuda = piv["jacobi__cuda-b8x8__l1__n40__e0p0001__conv0"]

    axes[0].scatter(jac_seq, jac_omp16, alpha=0.8, label="OpenMP t=16 vs Seq")
    axes[0].scatter(jac_seq, jac_cuda, marker="x", alpha=0.8, label="CUDA 8x8 vs Seq")
    lims = [jac_seq.min() * 0.8, jac_seq.max() * 1.2]
    axes[0].plot(lims, lims, "--", color="gray", label="Exact y=x")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Jacobi Consistency Across Backends (n=40)")
    axes[0].set_xlabel("jacobi-seq final_mse")
    axes[0].set_ylabel("Parallel backend final_mse")
    axes[0].legend()

    # Early-stop quality vs iterations (n=80, conv=1)
    conv1 = df[
        (df["lambda"] == 1.0)
        & (df["max_iter"] == 80)
        & (df["stop_when_converged"] == 1)
    ]
    for opt, grp in conv1.groupby("optimizer"):
        axes[1].scatter(
            grp["iterations_run"], grp["final_mse"], alpha=0.65, label=opt
        )
    axes[1].set_yscale("log")
    axes[1].set_title("Convergence Trajectory: Iterations vs. Final MSE")
    axes[1].set_xlabel("Iterations Run")
    axes[1].set_ylabel("final_mse (log scale)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "06_consistency_and_quality.png"))
    plt.close(fig)


def main():
    df = load_data(INPUT_CSV)
    design = summarize_design(df)
    summary = summarize_experiments(df)
    omp = analyze_openmp_scaling(summary)
    cuda = analyze_cuda(summary)
    conv = analyze_convergence_tradeoffs(df, summary)
    cons = analyze_consistency(df)

    plot_backend_comparison(summary)
    plot_openmp_scaling(omp)
    plot_cuda_blocks(cuda)
    plot_convergence_tradeoffs(df, conv)
    plot_iter_and_lambda(summary)
    plot_consistency(df)

    print("=== EXPERIMENT DESIGN ===")
    print(design.to_string(index=False))
    print("\n=== OPENMP SCALING ===")
    print(
        omp[
            [
                "optimizer",
                "threads",
                "elapsed_mean",
                "speedup_vs_seq",
                "efficiency_vs_seq_pct",
                "marginal_speedup_step",
            ]
        ].to_string(index=False)
    )
    print("\n=== IMPLEMENTATION CONSISTENCY ===")
    print(cons.to_string(index=False))


if __name__ == "__main__":
    main()
