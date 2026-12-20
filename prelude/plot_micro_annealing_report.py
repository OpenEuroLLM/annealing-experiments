#!/usr/bin/env python3
"""Generate the Prelude micro-annealing summary figure (micro_annealing.pdf).

Designed to live in ``OpenEuroLLM/annealing-experiments/prelude/`` and read
the evaluation CSVs directly from ``evals/dclm-core-22/``,
``evals/oellm-multilingual-eu/``, and ``groups1/``.

Methodology:
- English: unweighted average across the 16 DCLM-core tasks evaluated on all
  checkpoints (0-100 scale; 10-shot HellaSwag only).
- Multilingual: macro-average across 11 benchmark families (each first
  averaged over its languages/subtasks, 0-100 scale; 0-shot HellaSwag/XCSQA).
  Normalizes ``north macedonian`` -> ``north_macedonian`` and excludes
  incomplete intermediate (checkpoint, benchmark) evaluations from the
  centering reference means.
- Error bars: 95% nonparametric percentile bootstrap over benchmarks
  (10,000 resamples) applied to per-benchmark deviations from each benchmark's
  mean across all completely evaluated checkpoints (96-119 per benchmark),
  shifted back by the grand mean. The shared 0B baseline and ``no-change``
  CIs are computed once and reused identically across both rows.

Usage (from ``prelude/`` or anywhere):
    python3 plot_micro_annealing.py
    python3 plot_micro_annealing.py --output micro_annealing.pdf --print-300b-table
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EN_TASKS_16 = [
    "arc_challenge",
    "arc_easy",
    "bigbench_cs_algorithms_generate_until",
    "bigbench_operators_generate_until",
    "bigbench_qa_wikidata_generate_until",
    "bigbench_repeat_copy_logic_generate_until",
    "boolq",
    "commonsense_qa",
    "copa",
    "coqa",
    "hellaswag",
    "jeopardy",
    "lambada_openai",
    "openbookqa",
    "piqa",
    "winogrande",
]

ML_PREFIXES = [
    "arc_challenge_mt_",
    "belebele_",
    "global_mgsm_",
    "global_mmlu_full_",
    "global_piqa_completions_",
    "global_piqa_prompted_",
    "hellaswag_",
    "include_base_44_",
    "multiblimp_",
    "polymath_",
    "xcsqa_",
]

STEP_MAP = {0: 953312, 20: 955696, 50: 959272, 100: 965232, 300: 989075}
BASE_KEY = ("baby_9b_dense_before-annealing", STEP_MAP[0])

COLORS = {
    "no-change": "#666666",
    "v1": "#257de0",
    "v2": "#f47230",
    "v3": "#00b894",
}
MARKERS = {
    "no-change": "D",
    "v1": "o",
    "v2": "s",
    "v3": "^",
}


def _extract_run_and_step(df: pd.DataFrame) -> pd.DataFrame:
    model_names = df["model_name"].astype(str)
    df = df.copy()
    df["run"] = (
        model_names.str.extract(r"/(?:hf_models|models)/([^/]+)", expand=False)
        .str.replace(r"_iter_\d+$", "", regex=True)
    )
    df["step"] = model_names.str.extract(r"iter_(\d+)", expand=False).astype(int)
    return df


def _ml_family(task: str) -> str | None:
    for prefix in ML_PREFIXES:
        if task.startswith(prefix):
            return prefix.rstrip("_")
    return None


def load_scores(prelude_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (en_piv, ml_piv) checkpoint-by-benchmark score tables (0-100 scale)."""
    p_dclm = sorted((prelude_dir / "evals" / "dclm-core-22").rglob("*results.csv"))
    p_ml = sorted((prelude_dir / "evals" / "oellm-multilingual-eu").rglob("*results.csv"))
    p_g1 = sorted((prelude_dir / "groups1").rglob("*results.csv"))

    if not p_dclm or not p_ml or not p_g1:
        raise FileNotFoundError(
            f"Expected evaluation CSVs under {prelude_dir}/evals/ and {prelude_dir}/groups1/"
        )

    # English: 16 DCLM-core tasks (10-shot HellaSwag only)
    en_df = pd.concat((pd.read_csv(p) for p in p_dclm), ignore_index=True)
    en_df = _extract_run_and_step(en_df)
    en_df = en_df[
        en_df["task"].isin(EN_TASKS_16)
        & ~((en_df["task"] == "hellaswag") & (en_df["n_shot"] == 0))
    ]
    en_df = (
        en_df.drop_duplicates(["run", "step", "task", "performance"])
        .groupby(["run", "step", "task"], as_index=False)["performance"]
        .mean()
    )
    en_piv = en_df.pivot(index=["run", "step"], columns="task", values="performance") * 100.0

    # Multilingual: 11 benchmark families (0-shot HellaSwag and XCSQA only)
    ml_df = pd.concat((pd.read_csv(p) for p in p_dclm + p_ml + p_g1), ignore_index=True)
    ml_df["task"] = ml_df["task"].astype(str).str.replace(
        "north macedonian", "north_macedonian", regex=False
    )
    ml_df["fam"] = ml_df["task"].map(_ml_family)
    ml_df = ml_df[ml_df["fam"].notna()]
    ml_df = ml_df[~((ml_df["fam"].isin(["hellaswag", "xcsqa"])) & (ml_df["n_shot"] == 10))]
    ml_df = _extract_run_and_step(ml_df)
    ml_d = (
        ml_df.drop_duplicates(["run", "step", "task", "performance"])
        .groupby(["run", "step", "fam", "task"], as_index=False)["performance"]
        .mean()
    )

    # Keep only complete (checkpoint, family) evaluations in the centering pool
    task_counts = ml_d.groupby(["run", "step", "fam"])["task"].nunique()
    expected_counts = task_counts.groupby("fam").max()
    complete_idx = task_counts[
        task_counts == task_counts.index.get_level_values("fam").map(expected_counts)
    ].index
    ml_piv = (
        ml_d.groupby(["run", "step", "fam"])["performance"]
        .mean()
        .loc[complete_idx]
        .unstack("fam")
        * 100.0
    )

    return en_piv, ml_piv


def centered_bootstrap_ci(
    piv: pd.DataFrame,
    key: tuple[str, int],
    rng: np.random.Generator,
    n_boot: int = 10000,
) -> tuple[float, float, float]:
    """Mean score and 95% centered-deviation percentile bootstrap CI."""
    mu = piv.mean(axis=0)
    devs = (piv.loc[key] - mu).values
    if np.isnan(devs).any():
        raise ValueError(f"Missing benchmark scores for {key}")
    idx = rng.integers(0, len(devs), size=(n_boot, len(devs)))
    boot_means = devs[idx].mean(axis=1) + float(mu.mean())
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(piv.loc[key].mean()), float(lo), float(hi)


def plot_micro_annealing(
    en_piv: pd.DataFrame,
    ml_piv: pd.DataFrame,
    output_path: Path,
    n_boot: int = 10000,
    seed: int = 0,
    print_300b_table: bool = False,
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8.0,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "grid.color": "#e3e3e3",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
    })

    rng = np.random.default_rng(seed)

    # Compute 0B and every micro-annealing checkpoint once so 0B and no-change
    # match identically across both rows.
    base_stats = {}
    stats = {}
    for grp, piv in [("en", en_piv), ("ml", ml_piv)]:
        base_stats[grp] = centered_bootstrap_ci(piv, BASE_KEY, rng, n_boot=n_boot)
        for var in [
            "no-change",
            "multilingual1",
            "multilingual2",
            "multilingual3",
            "dominant1",
            "dominant2",
            "dominant3",
        ]:
            for tok in (20, 50, 100):
                key = (f"baby_9b_dense_anneal{tok}b_{var}", STEP_MAP[tok])
                stats[(grp, var, tok)] = centered_bootstrap_ci(piv, key, rng, n_boot=n_boot)

    if print_300b_table:
        en_min, en_max = int(en_piv.notna().sum().min()), int(en_piv.notna().sum().max())
        ml_min, ml_max = int(ml_piv.notna().sum().min()), int(ml_piv.notna().sum().max())
        print(
            f"Complete checkpoints per benchmark: "
            f"{min(en_min, ml_min)}-{max(en_max, ml_max)} "
            f"(EN: {en_min}-{en_max}, ML: {ml_min}-{ml_max})"
        )
        for label, suffix in [
            ("Stable-phase checkpoint (8T tokens)", None),
            ("no-change", "no-change"),
            ("multilingual1 + dominant1", "multilingual1_dominant1"),
            ("multilingual1 + dominant2", "multilingual1_dominant2"),
        ]:
            if suffix is None:
                em, elo, ehi = base_stats["en"]
                mm, mlo, mhi = base_stats["ml"]
            else:
                key = (f"baby_9b_dense_anneal300b_{suffix}", STEP_MAP[300])
                em, elo, ehi = centered_bootstrap_ci(en_piv, key, rng, n_boot=n_boot)
                mm, mlo, mhi = centered_bootstrap_ci(ml_piv, key, rng, n_boot=n_boot)
            print(
                f"  {label:36s} | EN: {em:5.1f} [{elo:5.1f}, {ehi:5.1f}] "
                f"| ML: {mm:5.1f} [{mlo:5.1f}, {mhi:5.1f}]"
            )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(6.7, 4.3),
        sharex=True,
        gridspec_kw={"wspace": 0.16, "hspace": 0.14},
    )

    row_specs = [
        (
            "Multilingual variants\naverage score",
            [
                ("no-change", "no-change (baseline)", "no-change"),
                ("multilingual1", "multilingual1", "v1"),
                ("multilingual2", "multilingual2", "v2"),
                ("multilingual3", "multilingual3", "v3"),
            ],
        ),
        (
            "Dominant variants\naverage score",
            [
                ("no-change", "no-change (baseline)", "no-change"),
                ("dominant1", "dominant1", "v1"),
                ("dominant2", "dominant2", "v2"),
                ("dominant3", "dominant3", "v3"),
            ],
        ),
    ]
    col_specs = [
        ("en", "English", (64.8, 75.3), [66, 68, 70, 72, 74]),
        ("ml", "Multilingual", (44.8, 57.5), [46, 48, 50, 52, 54, 56]),
    ]

    x_base = np.array([0.0, 1.0, 2.0, 3.0])
    offsets = [-0.15, -0.05, 0.05, 0.15]

    for row_i, (ylabel, series_list) in enumerate(row_specs):
        for col_i, (grp, col_title, ylim, yticks) in enumerate(col_specs):
            ax = axes[row_i, col_i]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(direction="out", length=3.5, width=0.8)
            ax.set_axisbelow(True)
            ax.grid(True, axis="both")

            b_m, b_lo, b_hi = base_stats[grp]

            legend_handles = []
            for s_i, (var, label, ckey) in enumerate(series_list):
                dx = offsets[s_i]
                xs = np.array([0.0, 1.0 + dx, 2.0 + dx, 3.0 + dx])
                ys = [b_m]
                yerr_lo = [b_m - b_lo]
                yerr_hi = [b_hi - b_m]
                for tok in (20, 50, 100):
                    m, lo, hi = stats[(grp, var, tok)]
                    ys.append(m)
                    yerr_lo.append(m - lo)
                    yerr_hi.append(hi - m)
                ys = np.array(ys)

                ls = "--" if var == "no-change" else "-"
                lw = 1.6 if var == "no-change" else 1.8
                z = 3 + s_i

                (line,) = ax.plot(
                    xs,
                    ys,
                    color=COLORS[ckey],
                    linestyle=ls,
                    linewidth=lw,
                    marker=MARKERS[ckey],
                    markersize=4.8,
                    markevery=[1, 2, 3],
                    zorder=z,
                    label=label,
                )
                legend_handles.append(line)

                ax.errorbar(
                    xs[1:],
                    ys[1:],
                    yerr=[yerr_lo[1:], yerr_hi[1:]],
                    fmt="none",
                    ecolor=COLORS[ckey],
                    elinewidth=0.95,
                    capsize=2.0,
                    capthick=0.95,
                    alpha=0.88,
                    zorder=z - 0.5,
                )

            # Shared 0B baseline error bar and neutral marker drawn once on top
            ax.errorbar(
                [0.0],
                [b_m],
                yerr=[[b_m - b_lo], [b_hi - b_m]],
                fmt="none",
                ecolor="#444444",
                elinewidth=0.95,
                capsize=2.2,
                capthick=0.95,
                zorder=9,
            )
            ax.plot(
                [0.0],
                [b_m],
                marker="o",
                markersize=5.0,
                color="#222222",
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=10,
            )

            if row_i == 0:
                ax.set_title(col_title, pad=6)
            if col_i == 0:
                ax.set_ylabel(ylabel, labelpad=6)
            if row_i == 1:
                ax.set_xlabel("Annealing tokens (B)", labelpad=5)

            ax.set_xticks(x_base)
            ax.set_xticklabels(["0", "20", "50", "100"])
            ax.set_xlim(-0.28, 3.36)
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)

            if col_i == 1:
                ax.legend(
                    handles=legend_handles,
                    frameon=False,
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1.02),
                    handlelength=2.0,
                    borderaxespad=0.0,
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    default_prelude = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot Prelude micro-annealing results.")
    parser.add_argument(
        "--prelude-dir",
        type=Path,
        default=default_prelude,
        help="Path to the prelude/ directory (default: directory containing this script).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("micro_annealing.pdf"),
        help="Output PDF path (default: micro_annealing.pdf).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=10000,
        help="Number of bootstrap resamples (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for bootstrap resampling (default: 0).",
    )
    parser.add_argument(
        "--print-300b-table",
        action="store_true",
        help="Also print the 300B summary table values using the same CIs.",
    )
    args = parser.parse_args()

    en_piv, ml_piv = load_scores(args.prelude_dir)
    plot_micro_annealing(
        en_piv,
        ml_piv,
        output_path=args.output,
        n_boot=args.n_boot,
        seed=args.seed,
        print_300b_table=args.print_300b_table,
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
