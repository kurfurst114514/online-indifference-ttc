"""Generate fact-linked experimental prose after the complete paired runs."""
import json
from pathlib import Path

import numpy as np


ICS = ["aIC", "dIC", "SIC"]
ROOT = "output/paper_experiments_20260907/report/"


def write_results_section(data, primary, summary, confirmation, out, estimate):
    assert confirmation is not None
    paragraphs = []
    facts = {}

    def para(title, text):
        paragraphs.extend([r"\paragraph{" + title + "}", text, ""])

    def include(name):
        paragraphs.extend([r"\input{" + ROOT + name + ".tex}", ""])

    def figure(name, caption, label, width=r"\textwidth"):
        paragraphs.extend([r"\begin{figure}[ht!]", r"\centering",
                           r"\includegraphics[width=" + width + "]{" + ROOT + "figures/" + name + ".png}",
                           r"\caption{" + caption + "}", r"\label{" + label + "}", r"\end{figure}", ""])

    def pct(value, signed=False):
        return (f"{100 * value:+.2f}" if signed else f"{100 * value:.2f}") + r"\%"

    def triple(values, signed=False):
        return ", ".join(pct(value, signed) for value in values[:2]) + ", and " + pct(values[2], signed)

    primary_ours = summary[summary.method.eq("ours") & summary.ic.isin(ICS)].set_index(["popularity", "ic"])
    uniform = [float(primary_ours.loc[(0., ic), "gain_mean"]) for ic in ICS]
    popular = [float(primary_ours.loc[(2., ic), "gain_mean"]) for ic in ICS]
    positive = int((primary_ours.gain_mean - primary_ours.gain_ci95_familywise > 0).sum())
    negative = int((primary_ours.gain_mean + primary_ours.gain_ci95_familywise < 0).sum())
    facts["overall"] = dict(uniform_gains=uniform, popular_gains=popular, familywise_positive=positive, familywise_negative=negative)
    para("Comparison with the partition baselines.",
         r"Table \ref{tab:overall} reports all 2,880 main markets with positive vacancies and nondegenerate indifference, with 1,440 markets under each popularity model. For a-IC, d-IC, and SIC, respectively, the paired mean improvements are " + triple(uniform, True) +
         " under uniform rankings, and " + triple(popular, True) +
         r" under common popularity. Positive values indicate lower rank cost than the matched partition baseline; negative values indicate a loss. Among these six aggregate comparisons, " + str(positive) + " have positive and " + str(negative) +
         r" have negative Bonferroni-adjusted 95\% intervals excluding zero. The win/tie/loss counts report the extent of instance-level variation. These results support improvements in the indicated settings, not pointwise dominance over the partition mechanisms.")
    include("table_overall")

    selection = json.loads(Path("favorable_scenarios.json").read_text())
    joint = confirmation[confirmation.method.eq("ours")]
    for key, value in selection["choices"]["joint"].items():
        joint = joint[np.isclose(joint[key], value)]
    assert all(len(joint[joint.ic.eq(ic)]) == 200 for ic in ICS)
    joint_gains = [float(joint[joint.ic.eq(ic)].gain.mean()) for ic in ICS]
    facts["joint_confirmation"] = dict(cell=selection["choices"]["joint"], gains=joint_gains)
    shared = all(selection["choices"][ic] == selection["choices"]["joint"] for ic in ICS)
    selection_description = (r"The best exploratory cell for each IC property coincides with the jointly selected cell, so the three rows use exactly the same 200 new markets. " if shared else
                             r"The first three rows use the cell selected separately for each IC property; the last three compare all three IC mechanisms on the same selected joint cell. ")
    para("Independently confirmed favorable settings.",
         r"Table \ref{tab:favorable} highlights the selected favorable scenarios. " + selection_description + r"On the joint cell's 200 new paired markets, the improvements for a-IC, d-IC, and SIC are " + triple(joint_gains, True) +
         r", respectively. These are confirmation results, not the exploratory maxima used to select the cells. Their interpretation is conditional on the displayed parameters; the full-grid comparison in Table \ref{tab:overall} remains the assessment of average performance.")
    include("table_favorable")

    para("Effect of indifference.",
         r"Figure \ref{fig:indifference-results} varies the adjacent-merging probability while keeping the market size and vacancy rate fixed. This comparison includes every tested value of $p$, rather than only the best indifference setting. At $p=1$, every student assigns rank one to every school, so all rank ratios equal one by construction. This boundary case is not evidence of an efficiency advantage. At $p=0$, removing historical tie-breaking leaves each proposed mechanism's rank cost unchanged. At intermediate values, indifferent choices can affect the capacity available to later students; the ablation comparison below separates this effect from changing the trading rule. Ratios at different $p$ also use different rank scales and offline outcomes, so their change should not be read as a change in a fixed cardinal utility.")
    figure("indifference_comparison",
           r"Fixed-$R$ offline TTC ratios versus adjacent-merging probability, with $N=1,000$ and $v=0.3$. Each point is the mean of 40 markets; bars show descriptive 95\% intervals. Columns use the corresponding a-IC, d-IC and SIC baselines; rows distinguish uniform rankings and common popularity. Lower is better.", "fig:indifference-results")

    cross = []
    for vacancy in [.1, .5]:
        group = primary[primary.method.eq("ours") & primary.popularity.eq(0.) & primary.vacancy_rate.eq(vacancy)]
        pivot = group.pivot(index="task_id", columns="ic", values="weight")
        cross.append([float((pivot.SIC / pivot[other] - 1).mean()) for other in ["aIC", "dIC"]])
    facts["uniform_sic_relative_cost"] = {"vacancy_0.1": cross[0], "vacancy_0.5": cross[1]}
    para("Comparing the three IC constraints.",
         r"Figure \ref{fig:ic-results} compares the proposed mechanisms on matched markets. To quantify the gap, averaging all main sizes and nondegenerate $p$ under uniform rankings, SIC's paired rank-cost difference relative to a-IC and d-IC is " + pct(cross[0][0], True) + " and " + pct(cross[0][1], True) +
         r" at $v=0.1$, compared with " + pct(cross[1][0], True) + " and " + pct(cross[1][1], True) +
         r" at $v=0.5$. Here a positive difference means that SIC has higher cost. The monotone-school restriction can permanently remove a useful school from later students' choices, whereas the a-IC and d-IC rules can reuse newly released capacity. This explains a possible cost of our particular SIC construction, not an unavoidable cost of SIC for every online mechanism. Likewise, a-IC and d-IC are incomparable requirements and have no universal efficiency ordering. Under our i.i.d., preference-independent time-window construction, each of their processing orders is a uniform random permutation, so these two proposed rules have the same outcome distribution. Their gains against their different partition baselines need not be equal. In the fixed-length-window experiments, their processing orders even coincide instance by instance; their rank costs are exactly equal on every one of the 320 tested markets.")
    figure("ic_comparison",
           r"Comparison of the three proposed IC mechanisms at $N=1,000$. Each point averages 160 matched markets over $p=0.25,0.5,0.75,0.9$; bars show descriptive 95\% intervals. The vertical axis is logarithmic. The two panels distinguish the popularity models. This compares specific mechanisms, not optimal efficiency under each IC condition.", "fig:ic-results")

    empirical = data[data.suite.eq("empirical")]
    empirical_sentences = []
    for dataset, name in [("sushi", "SUSHI"), ("agh2003", "AGH 2003"), ("agh2004", "AGH 2004"), ("mariner", "Mariner")]:
        original = empirical[empirical.dataset.eq(dataset) & empirical.method.eq("ours") & empirical.tie_probability.eq(-1. if dataset == "mariner" else 0.)]
        gains = [float(original[original.ic.eq(ic)].gain.mean()) for ic in ICS]
        facts[dataset + "_original_gains"] = gains
        empirical_sentences.append(name + " gives " + triple(gains, True))
    para("Empirical-profile markets.",
         r"Table \ref{tab:empirical} separates the original preference orders from the additional synthetic-merging treatments. For a-IC, d-IC, and SIC in that order, the original-profile improvements are as follows: " + "; ".join(empirical_sentences) +
         r". Negative entries are retained. The coarsened SUSHI and AGH column evaluates added indifference and is not an estimate of performance on their original strict orders. Mariner directly tests observed weak orders, but only through its ten empirical preference types. Since initial allocations, capacities and times are simulated, these findings describe the specified semi-synthetic markets; they do not establish an effect on an observed school-assignment system.")
    include("table_empirical")

    history_gains = []
    guard_gains = []
    for pop in [0., 2.]:
        gains = []
        for ic in ICS:
            group = primary[primary.popularity.eq(pop) & primary.ic.eq(ic)]
            pivot = group.pivot(index="task_id", columns="method", values="weight")
            gains.append(float(((pivot.no_history - pivot.ours) / pivot.no_history).mean()))
            if ic == "SIC":
                guard_gains.append(float(((pivot.no_guard - pivot.ours) / pivot.no_guard).mean()))
        history_gains.append(gains)
    facts["history_gains"] = dict(uniform=history_gains[0], common=history_gains[1], sic_guard=guard_gains)
    para("Where the improvement comes from.",
         r"Table \ref{tab:ablation} compares the original partitions, the same partitions with historical tie-breaking, and the proposed trading rules with and without history. Relative to the corresponding no-history proposed rules, history changes rank cost by paired improvements of " + triple(history_gains[0], True) +
         " under uniform rankings and " + triple(history_gains[1], True) +
         r" under common popularity, again in a-IC, d-IC, SIC order. The no-history SIC version still protects the last available place at a school. In a separate ablation that retains history and the monotone-school restriction but removes this last-place protection, restoring the protection gives improvements of " + pct(guard_gains[0], True) + " and " + pct(guard_gains[1], True) +
         r" under the two popularity models. Thus the history and protection components are evaluated separately from changing when and which students may trade; no one component is credited with the entire baseline-to-proposed difference.")
    include("table_ablation")
    include("section_robustness")

    capacity = data[((data.suite == "capacity") | ((data.suite == "main") & (data.n == 1000))) &
                    data.tie_probability.isin([.5, .9]) & data.vacancy_rate.gt(0) &
                    data.method.eq("ours") & data.trial.lt(20)]
    capacity_sic = capacity[capacity.ic.eq("SIC")].groupby(["density", "popularity"]).gain.mean()
    capacity_edges = {str(density): [float(capacity_sic.loc[(density, pop)]) for pop in [0., 2.]] for density in [2, 20]}
    facts["capacity_sic_gains"] = capacity_edges
    para("Capacity and timing sensitivity.",
         r"Figure \ref{fig:capacity-results} varies the number of initially assigned students per school, holding $N=1,000$ fixed and matching the vacancy and indifference settings. At density two, SIC's paired mean gains are " + pct(capacity_edges["2"][0], True) + " under uniform rankings and " + pct(capacity_edges["2"][1], True) +
         "; at density twenty, they are " + pct(capacity_edges["20"][0], True) + " and " + pct(capacity_edges["20"][1], True) +
         r", respectively. Thus the positive overall averages do not imply improvement at every school density. This construction also changes how broadly initial vacancies cover the schools: balanced vacancy allocation gives at least one initial vacant place at every school only when the total number of vacancies reaches the number of schools. A school that has no initially available place cannot later enter the public choice set under our SIC rule. The capacity experiment therefore tests an important source of heterogeneity, rather than assuming that a fixed vacancy-to-student ratio is equally favorable at every school density. The complete timing tables additionally retain both short and long fixed windows and the original uniform-endpoint construction; the fixed-window equality of the proposed a-IC and d-IC rules provides an exact ordering check.")
    figure("capacity_sensitivity",
           r"Capacity sensitivity at $N=1,000$. Each point averages 120 paired markets over $v=0.1,0.3,0.5$ and $p=0.5,0.9$, with 20 repetitions per cell. Density five uses the first 20 trials of the matching main-grid cells. Bars show descriptive 95\% intervals. Positive improvements favor the proposed rule; negative values favor its partition baseline.", "fig:capacity-results")

    zero = data[data.suite.eq("main") & data.vacancy_rate.eq(0) & data.tie_probability.gt(0) & data.tie_probability.lt(1)]
    own = zero[zero.method.eq("ours")]
    assert own.changed_school.eq(0).all()
    para("Boundary cases and the offline reference.",
         r"When $v=0$, the three proposed singleton mechanisms make no exchange, since each student's menu contains only her initial school. Partition baselines can still exploit cycles within an eligible multi-student group. We therefore retain the zero-vacancy results as a limitation and do not claim a general improvement in a fully endowed market without spare capacity. Complete-indifference and strict-order controls are also retained. Some fixed-$R$ TTC ratios can be below one because that reference is a particular offline TTC outcome, not a minimum-weight assignment; no such observation is clipped. The supplementary ratios to the exact minimum-IR-weight assignment are all at least one. For a fixed market, switching between these shared denominators does not change which online method has lower rank cost or the paired percentage improvement. The ten-time-point WIC-only grid and the closed-group baselines remain in the full tables, but are not substituted for the matched IC baselines in the headline comparison.")

    para("Running time and reproducibility.",
         r"Table \ref{tab:runtime} reports online execution times up to 3,000 students. The proposed singleton rules use school counts directly, while a partition invokes the multi-student offline subroutine; the table measures these implementations and does not establish a tight complexity comparison. Common offline-reference computation and instance generation are excluded, and all timings are measured under the recorded shared-server concurrency. The complete screening contains 10,104 markets and 171,768 mechanism evaluations, followed by " + str(confirmation.task_id.nunique()) +
         r" independent confirmation markets. The accompanying records retain every cell, control, ablation, random seed, dataset URL and hash, and source-code hash. Figure and table files are generated directly from complete, hash-verified paired records.")
    include("table_runtime")

    (out / "section_results.tex").write_text("\n".join(paragraphs), encoding="utf-8")
    (out / "narrative_facts.json").write_text(json.dumps(facts, indent=2))
