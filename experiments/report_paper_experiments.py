"""Server-side aggregation, scenario selection, and publication figures."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from paper_results_text import write_results_section


ICS = ["aIC", "dIC", "SIC"]
COLORS = {"aIC": "#0072B2", "dIC": "#D55E00", "SIC": "#009E73"}
CELL = ["suite", "dataset", "n", "schools", "vacancy_rate", "tie_probability", "popularity", "time_model"]
METHODS = ["ours", "baseline", "no_history", "partition_history", "closed_partition", "no_guard", "grid10"]


def read_complete(path):
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["status"] == "complete", (path, manifest["status"])
    raw = root / "raw.csv"
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == manifest["raw_sha256"]
    data = pd.read_csv(raw, dtype={"seed": "uint64", "task_id": "string"})
    assert len(data) == manifest["rows"] == manifest["tasks"] * 17
    assert data["task_id"].nunique() == manifest["tasks"]
    assert not data.duplicated(["task_id", "ic", "method"]).any()
    assert data.groupby("task_id").size().eq(17).all()
    assert np.isfinite(data[["weight", "ratio", "opt_ratio", "seconds"]]).all().all()
    assert data["opt_ratio"].ge(1 - 1e-12).all()
    assert data.groupby("task_id")["offline_ttc_weight"].nunique().eq(1).all()
    fixed_windows = data[(data.suite == "timing") & (data.method == "ours")].pivot(index="task_id", columns="ic", values="weight")
    if len(fixed_windows):
        assert fixed_windows.aIC.eq(fixed_windows.dIC).all(), "Equal-length windows must give identical arrival/departure ordering"
    expected = data["weight"] / data["offline_ttc_weight"]
    assert np.allclose(expected, data["ratio"], rtol=1e-12, atol=1e-12)
    primary = data[data.method == "ours"]
    assert np.allclose(primary.gain, (primary.baseline_weight - primary.weight) / primary.baseline_weight)
    return data, manifest


def estimate(values, alpha=.05):
    values = np.asarray(values, dtype=float)
    assert len(values), "An empty cell must not become a reported NaN estimate"
    assert np.isfinite(values).all()
    mean = float(values.mean())
    half = float(student_t.ppf(1 - alpha / 2, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.
    return mean, half


def summarize(data, dimensions):
    rows = []
    for key, group in data.groupby(dimensions, sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(dimensions, key))
        row["instances"] = len(group)
        for metric in ["ratio", "opt_ratio", "weight", "gain", "mean_rank", "top_choice", "strict_improvement", "changed_school", "participation", "mean_batch", "batches", "parked_fraction", "final_menu_fraction", "mean_menu", "seconds"]:
            values = group[metric].dropna()
            if len(values):
                row[metric + "_mean"], row[metric + "_ci95"] = estimate(values)
        row["below_one"] = int(group.ratio.lt(1 - 1e-12).sum())
        if group.ic.iloc[0] != "WIC":
            row["wins"] = int((group.weight < group.baseline_weight).sum())
            row["ties"] = int((group.weight == group.baseline_weight).sum())
            row["losses"] = int((group.weight > group.baseline_weight).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def select_scenarios(data, output):
    primary = data[(data.suite == "main") & (data.method == "ours") & data.vacancy_rate.gt(0) & data.tie_probability.gt(0) & data.tie_probability.lt(1)]
    dimensions = ["n", "schools", "vacancy_rate", "tie_probability", "popularity"]
    cells = primary.groupby(dimensions + ["ic"]).gain.mean().unstack("ic")
    choices = {}
    def native_cell(index):
        return {name: int(value) if name in ("n", "schools") else float(value)
                for name, value in zip(dimensions, index)}
    for ic in ICS:
        selected = cells[ic].idxmax()
        choices[ic] = native_cell(selected)
    selected = cells[ICS].min(axis=1).idxmax()
    choices["joint"] = native_cell(selected)
    unique = []
    for cell in choices.values():
        if cell not in unique:
            unique.append(cell)
    result = dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), choices=choices, cells=unique,
                  rule="Best exploratory main cell per IC and best minimum-three-IC cell; independent confirmation must follow. No mechanism or priority is selected using a current student's report.")
    destination = Path(output)
    assert not destination.exists(), "Do not replace a frozen scenario selection"
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def plot_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 11, "axes.labelsize": 11,
                         "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "grid.alpha": .2,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 220})


def save_figure(fig, directory, name):
    fig.savefig(directory / (name + ".svg"), bbox_inches="tight")
    fig.savefig(directory / (name + ".png"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def mean_line(ax, data, x, y, color, label, linestyle="-", marker="o"):
    xx, yy, hh = [], [], []
    for value, group in data.groupby(x):
        mean, half = estimate(group[y])
        xx.append(value); yy.append(mean); hh.append(half)
    ax.errorbar(xx, yy, yerr=hh, color=color, label=label, linestyle=linestyle,
                marker=marker, markersize=4, linewidth=1.6, capsize=2)


def figures(data, directory):
    plot_style()
    main = data[data.suite == "main"]
    # Show every p at one transparent resource/scale setting, not selected seeds.
    panel = main[(main.n == 1000) & (main.vacancy_rate == .3)]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2), sharex=True)
    for r, pop in enumerate([0., 2.]):
        for c, ic in enumerate(ICS):
            ax = axes[r, c]
            sub = panel[(panel.ic == ic) & (panel.popularity == pop)]
            mean_line(ax, sub[sub.method == "baseline"], "tie_probability", "ratio", "#777777", "Partition", "--", "s")
            mean_line(ax, sub[sub.method == "ours"], "tie_probability", "ratio", COLORS[ic], "Ours")
            ax.set_title(ic + (" / Uniform" if pop == 0 else " / Common popularity"))
            ax.axhline(1, color="#AAAAAA", linewidth=.7)
            ax.grid(axis="y")
            ax.set_xticks([0, .25, .5, .75, 1])
            if c == 0:
                ax.set_ylabel("Fixed-R offline TTC ratio")
            if r == 1:
                ax.set_xlabel("Adjacent-tie probability p")
            ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    save_figure(fig, directory, "indifference_comparison")

    panel = main[(main.n == 1000) & main.vacancy_rate.gt(0) & main.tie_probability.gt(0) & main.tie_probability.lt(1) & (main.method == "ours")]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), sharex=True)
    for ax, pop in zip(axes, [0., 2.]):
        for ic in ICS:
            linestyle, marker = {"aIC": ("-", "o"), "dIC": ("--", "s"), "SIC": ("-.", "^")}[ic]
            mean_line(ax, panel[(panel.ic == ic) & (panel.popularity == pop)], "vacancy_rate", "ratio", COLORS[ic], ic, linestyle, marker)
        ax.set_title("Uniform" if pop == 0 else "Common popularity")
        ax.set_xlabel("Initial vacant places / students")
        ax.set_ylabel("Fixed-R offline TTC ratio")
        ax.set_yscale("log")
        lower, upper = ax.get_ylim()
        ticks = [value for value in [1, 1.5, 2, 3, 4, 6, 10, 20, 40, 60] if lower <= value <= upper]
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([.1, .3, .5]); ax.grid(axis="y")
        ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, directory, "ic_comparison")

    panel = data[((data.suite == "capacity") | ((data.suite == "main") & (data.n == 1000))) &
                 data.tie_probability.isin([.5, .9]) & data.vacancy_rate.gt(0) & (data.method == "ours")]
    # Equalize main density=5 to sensitivity replication via first 20 trials.
    panel = panel[panel.trial < 20].copy()
    panel["percent_gain"] = 100 * panel.gain
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.7), sharex=True)
    for ax, ic in zip(axes, ICS):
        for pop, color, label, linestyle in [(0., COLORS[ic], "Uniform", "-"), (2., "#666666", "Common popularity", "--")]:
            mean_line(ax, panel[(panel.ic == ic) & (panel.popularity == pop)], "density", "percent_gain", color, label, linestyle)
        ax.set_title(ic); ax.axhline(0, color="#777777", linewidth=.8)
        ax.set_xlabel("Initial students per school")
        ax.set_ylabel("Paired improvement (%)")
        ax.set_xticks([2, 5, 10, 20]); ax.grid(axis="y"); ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, directory, "capacity_sensitivity")


def render_report(data, manifest, confirmation_data, output, audit):
    expected = {"main": 5760, "capacity": 720, "timing": 320, "scale": 64, "empirical": 3240}
    observed = data.drop_duplicates("task_id").suite.value_counts().to_dict()
    assert observed == expected, ("Publication reporting requires the complete frozen grid", observed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    figdir = out / "figures"
    figdir.mkdir()
    cells = summarize(data, CELL + ["ic", "method"])
    cells.to_csv(out / "all_cells.csv", index=False)
    primary = data[(data.suite == "main") & data.vacancy_rate.gt(0) & data.tie_probability.gt(0) & data.tie_probability.lt(1)]
    summary = summarize(primary, ["popularity", "ic", "method"])
    assert summary[summary.method.eq("ours")].instances.eq(1440).all()
    summary.to_csv(out / "overall.csv", index=False)
    for index, row in summary[summary.method == "ours"].iterrows():
        group = primary[(primary.method == "ours") & (primary.ic == row.ic) & (primary.popularity == row.popularity)]
        _, half = estimate(group.gain, alpha=.05 / 6)
        summary.loc[index, "gain_ci95_familywise"] = half
    summary.to_csv(out / "overall.csv", index=False)
    summarize(primary, ["n", "popularity", "ic", "method"]).to_csv(out / "by_size.csv", index=False)
    summarize(primary, ["vacancy_rate", "popularity", "ic", "method"]).to_csv(out / "by_vacancy.csv", index=False)
    controls = data[(data.suite == "main") & (data.vacancy_rate.eq(0) | data.tie_probability.isin([0., 1.]))]
    summarize(controls, ["vacancy_rate", "tie_probability", "popularity", "ic", "method"]).to_csv(out / "controls.csv", index=False)
    empirical = data[data.suite == "empirical"]
    # Retain p=0 separately; original weak-order Mariner is p=-1.
    empirical_primary = empirical[empirical.tie_probability.ne(0)]
    summarize(empirical_primary, ["dataset", "ic", "method"]).to_csv(out / "empirical.csv", index=False)
    summarize(empirical, ["dataset", "tie_probability", "ic", "method"]).to_csv(out / "empirical_by_tie.csv", index=False)
    timing = data[(data.suite == "timing") | ((data.suite == "main") & data.n.isin([300,1000]) & data.vacancy_rate.eq(.3) & data.tie_probability.isin([.5,.9]) & data.trial.lt(20))]
    summarize(timing, ["time_model", "popularity", "ic", "method"]).to_csv(out / "timing.csv", index=False)
    scale = data[data.suite.isin(["main", "scale"]) & data.vacancy_rate.eq(.3) & data.tie_probability.isin([.25, .75]) & data.trial.lt(8)]
    summarize(scale, ["n", "popularity", "ic", "method"]).to_csv(out / "scale.csv", index=False)
    # Paired mechanism-ablation improvements, not differences of unrelated means.
    ablations = []
    for (pop, ic), group in primary[primary.ic.isin(ICS)].groupby(["popularity", "ic"]):
        pivot = group.pivot(index="task_id", columns="method", values="weight")
        for comparator in ["no_history", "partition_history", "closed_partition"] + (["no_guard"] if ic == "SIC" else []):
            gains = (pivot[comparator] - pivot["ours"]) / pivot[comparator]
            mean, half = estimate(gains)
            ablations.append(dict(popularity=pop, ic=ic, comparator=comparator, instances=len(gains), gain_mean=mean, gain_ci95=half))
    pd.DataFrame(ablations).to_csv(out / "ablations.csv", index=False)
    # Direct IC comparisons use each identical task's outcomes.
    cross = []
    for (pop, vacancy), group in primary[primary.method == "ours"].groupby(["popularity", "vacancy_rate"]):
        pivot = group.pivot(index="task_id", columns="ic", values="weight")
        for first, second in [("SIC", "aIC"), ("SIC", "dIC"), ("aIC", "dIC")]:
            relative = pivot[first] / pivot[second] - 1
            mean, half = estimate(relative)
            cross.append(dict(popularity=pop, vacancy_rate=vacancy, first=first, second=second,
                              instances=len(relative), relative_cost_mean=mean, relative_cost_ci95=half))
    pd.DataFrame(cross).to_csv(out / "cross_ic.csv", index=False)
    if confirmation_data is not None:
        summarize(confirmation_data, CELL + ["ic", "method"]).to_csv(out / "confirmation.csv", index=False)
    export_latex_tables(data, primary, summary, empirical, confirmation_data, out)
    write_results_section(data, primary, summary, confirmation_data, out, estimate)
    figures(data, figdir)
    stats = dict(markets=int(data.task_id.nunique()), evaluations=len(data),
                 markets_by_suite=data.drop_duplicates("task_id").suite.value_counts().to_dict(),
                 raw_sha256=manifest["raw_sha256"], seconds=manifest["seconds"],
                 source_metadata=manifest["empirical_sources"],
                 below_one=int(data.ratio.lt(1 - 1e-12).sum()),
                 analysis_versions=dict(numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__),
                 confirmation_markets=0 if confirmation_data is None else int(confirmation_data.task_id.nunique()),
                 ic_audit=json.loads(Path(audit).read_text()) if audit else None,
                 report_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 narrative_code_sha256=hashlib.sha256(Path(__file__).with_name("paper_results_text.py").read_bytes()).hexdigest())
    (out / "statistics.json").write_text(json.dumps(stats, indent=2))
    headline = summary[(summary.method.isin(["ours", "baseline"])) & summary.ic.isin(ICS)]
    print(headline[["popularity", "ic", "method", "instances", "ratio_mean", "gain_mean", "gain_ci95"]].to_string(index=False), flush=True)
    print(json.dumps(stats, indent=2), flush=True)


def export_latex_tables(data, primary, summary, empirical, confirmation, out):
    """Data-derived LaTeX tables; surrounding scientific interpretation is edited separately."""
    def table(name, columns, headers, rows, caption, label):
        lines = [r"\begin{table}[ht!]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
                 r"\begin{tabular}{" + columns + "}", r"\hline", " & ".join(headers) + r" \\", r"\hline"]
        lines += [" & ".join(row) + r" \\" for row in rows]
        lines += [r"\hline", r"\end{tabular}", r"\caption{" + caption + "}", r"\label{" + label + "}", r"\end{table}"]
        (out / (name + ".tex")).write_text("\n".join(lines) + "\n")
    def ci(values, percent=False):
        mean, half = estimate(values)
        factor = 100 if percent else 1
        return f"${factor*mean:+.2f}\\pm{factor*half:.2f}$" if percent else f"${mean:.3f}\\pm{half:.3f}$"
    def mean_ratio(group, method):
        return f"{group[group.method == method].ratio.mean():.3f}"
    rows = []
    for pop in [0., 2.]:
        for ic in ICS:
            group = primary[(primary.popularity == pop) & (primary.ic == ic)]
            ours = group[group.method == "ours"]
            counts = "/".join(str(int(value)) for value in [(ours.weight < ours.baseline_weight).sum(),
                                                          (ours.weight == ours.baseline_weight).sum(),
                                                          (ours.weight > ours.baseline_weight).sum()])
            rows.append(["Uniform" if pop == 0 else "Common", ic, mean_ratio(group, "baseline"),
                         mean_ratio(group, "ours"), ci(ours.gain, True), counts])
    table("table_overall", "llrrrl", ["Preferences", "IC", "Baseline", "Ours", r"Improvement (\%)", "Win/tie/loss"], rows,
          r"Main random-market comparison, using all positive-vacancy cells with $0<p<1$. Each row contains 1,440 paired markets. Ratios use fixed-$R$ offline TTC; improvements are paired percentages with 95\% intervals. Lower ratios and positive improvements are better.", "tab:overall")
    rows = []
    for dataset, name in [("sushi", "SUSHI"), ("agh2003", "AGH 2003"), ("agh2004", "AGH 2004"), ("mariner", "Mariner")]:
        for ic in ICS:
            group = empirical[(empirical.dataset == dataset) & (empirical.ic == ic)]
            original = group[group.tie_probability == (-1. if dataset == "mariner" else 0.)]
            coarse = group[(group.tie_probability > 0) & (group.method == "ours")]
            ours = original[original.method == "ours"]
            rows.append([name, ic, mean_ratio(original, "baseline"), mean_ratio(original, "ours"),
                         ci(ours.gain, True), ci(coarse.gain, True) if len(coarse) else "--"])
    table("table_empirical", "llrrrr", ["Source", "IC", "Original B", "Original ours", r"$G_{\rm orig}$ (\%)", r"$G_{\rm merged}$ (\%)"], rows,
          r"Empirical-profile markets. Original ratios preserve the published preference orders, including Mariner's observed ties. Original-profile rows use 360 markets for SUSHI, 120 for each AGH year, and 240 for Mariner. The last column separately averages synthetic adjacent-merging settings $p=0.25,0.5,0.75,0.9$ (1,440 SUSHI and 480 markets per AGH year). Entries are paired mean improvements with 95\% intervals; Mariner is not coarsened.", "tab:empirical")
    rows = []
    for pop in [0., 2.]:
        for ic in ICS:
            group = primary[(primary.popularity == pop) & (primary.ic == ic)]
            rows.append(["Uniform" if pop == 0 else "Common", ic] + [mean_ratio(group, method) for method in ["baseline", "partition_history", "no_history", "ours"]])
    table("table_ablation", "llrrrr", ["Preferences", "IC", "Partition", "Partition + history", "Ours, no history", "Ours"], rows,
          r"Mean fixed-$R$ TTC ratios for the main nondegenerate cells. Changing the partition's tie-breaking history is separated from changing trading times and eligibility. The SIC no-history version retains last-place protection and uses the fixed school order to resolve its remaining ties.", "tab:ablation")
    rows = []
    runtime_data = data[data.suite.isin(["main", "scale"]) & data.vacancy_rate.eq(.3) & data.tie_probability.isin([.25,.75]) & data.trial.lt(8)]
    for n, group in runtime_data.groupby("n"):
        row = [str(n)]
        for method in ["baseline", "ours"]:
            for ic in ICS:
                row.append(f"{group[(group.method == method) & (group.ic == ic)].seconds.mean():.4f}")
        rows.append(row)
    table("table_runtime", "rrrrrrr", [r"$N$", "B: aIC", "B: dIC", "B: SIC", "Ours: aIC", "Ours: dIC", "Ours: SIC"], rows,
          r"Mean execution time in seconds at $v=0.3$, using 32 matched markets per size ($p=0.25,0.75$ and both popularity models). Timings include online scheduling and allocation, exclude market generation and common offline-reference computation, and are measured with concurrent workers on the same server.", "tab:runtime")
    if confirmation is not None:
        selection = json.loads(Path("favorable_scenarios.json").read_text())
        rows = []
        shared = all(selection["choices"][ic] == selection["choices"]["joint"] for ic in ICS)
        for choice in (["joint"] if shared else ["individual", "joint"]):
            for ic in ICS:
                cell = selection["choices"][ic if choice == "individual" else "joint"]
                group = confirmation[confirmation.ic == ic]
                for key, value in cell.items():
                    group = group[np.isclose(group[key], value)]
                assert len(group[group.method == "ours"]) == 200
                setting = f"$({cell['n']},{cell['vacancy_rate']:g},{cell['tie_probability']:g},{cell['popularity']:g})$"
                rows.append([ic + ("" if shared else " (best)" if choice == "individual" else " (joint)"), setting,
                             mean_ratio(group, "baseline"), mean_ratio(group, "ours"),
                             ci(group[group.method == "ours"].gain, True)])
        table("table_favorable", "llrrr", ["IC", r"Selected $(N,v,p,\lambda)$", "Baseline", "Ours", r"Improvement (\%)"], rows,
              (r"Independently confirmed favorable setting. The individually selected best cell for each IC coincides with the jointly selected cell, so all rows use the same 200 new paired markets. Selection uses the complete exploratory main grid; no confirmation seed was selected or dropped. Improvements have 95\% intervals. This is a favorable setting, not average performance over the grid." if shared else
               r"Selected favorable scenarios, independently confirmed on 200 new markets per distinct cell. Best rows maximize each IC's exploratory mean gain; joint rows share the cell maximizing the smallest of the three exploratory gains. Selection uses complete main-grid cell means; no confirmation seed was selected or dropped. These illustrate favorable settings, not average performance over the grid. Repeated cells use the same 200 paired markets."), "tab:favorable")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--select")
    parser.add_argument("--confirmation")
    parser.add_argument("--out")
    parser.add_argument("--audit")
    args = parser.parse_args()
    if os.name == "nt":
        raise SystemExit("Full-data aggregation and plotting run on the designated server")
    data, manifest = read_complete(args.input)
    if args.select:
        select_scenarios(data, args.select)
    if args.out:
        confirmed, confirmed_manifest = read_complete(args.confirmation) if args.confirmation else (None, None)
        if confirmed is not None:
            assert set(data.task_id).isdisjoint(set(confirmed.task_id))
            assert set(data.seed).isdisjoint(set(confirmed.seed))
        render_report(data, manifest, confirmed, args.out, args.audit)


if __name__ == "__main__":
    main()
