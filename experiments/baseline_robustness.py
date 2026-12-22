"""Report fixed, predeclared partition-parameter sensitivity on matched markets."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd

from paper_data import make_instance
from ICTimingTTC import partition_batches, participation
from VacancyTTC import run_online, weight


def evaluate(task, config, reference):
    sys.setrecursionlimit(20000)
    instance = make_instance(task, "data")
    rows = []
    for ic, parameters in [("aIC", config["scheduled_intervals"]), ("SIC", config["thresholds"])]:
        for parameter in parameters:
            start = time.perf_counter()
            commitments = partition_batches(instance, ic, intervals=int(parameter) if ic == "aIC" else 10,
                                             threshold=float(parameter) if ic == "SIC" else .5)
            outcome, _ = run_online(instance, commitments, "baseline")
            value = weight(instance, outcome)
            if parameter == (10 if ic == "aIC" else .5):
                assert value == reference[ic]["baseline"], (task["task_id"], ic, value, reference)
            rows.append(dict(task, ic=ic, parameter=parameter, weight=value,
                             ratio=value/reference[ic]["offline"], ours_weight=reference[ic]["ours"],
                             ours_ratio=reference[ic]["ours"]/reference[ic]["offline"],
                             gain=(value-reference[ic]["ours"])/value,
                             seconds=time.perf_counter()-start,
                             participation=participation(commitments, instance.n)["participation"]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="robustness")
    parser.add_argument("--report", default="report")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    assert platform.node().lower() == "aa" and os.name != "nt"
    assert os.environ.get("PAPER_COMPRESSED_TTC") != "1"
    os.environ["VACANCY_FAST_TTC"] = "1"
    config_path = Path(args.config)
    config = json.loads(config_path.read_text())
    source = json.loads(Path("screening/manifest.json").read_text())
    assert source["status"] == "complete" and not source["errors"]
    assert hashlib.sha256(Path("screening/raw.csv").read_bytes()).hexdigest() == source["raw_sha256"]
    for name, digest in source["sources"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    tasks = [t for t in json.loads(Path("screening/tasks.json").read_text())
             if t["suite"] == "main" and t["n"] == config["n"]
             and t["vacancy_rate"] in config["vacancy_rates"]
             and t["tie_probability"] in config["tie_probabilities"]
             and t["popularity"] in config["popularities"] and t["trial"] < config["first_trials"]]
    assert len(tasks) == 120
    raw = pd.read_csv("screening/raw.csv", dtype={"seed":"uint64","task_id":"string"})
    raw = raw[raw.task_id.isin([t["task_id"] for t in tasks])]
    references = {}
    for task in tasks:
        group = raw[raw.task_id.eq(task["task_id"])]
        references[task["task_id"]] = {ic: dict(
            baseline=int(group[group.ic.eq(ic)&group.method.eq("baseline")].weight.iloc[0]),
            ours=int(group[group.ic.eq(ic)&group.method.eq("ours")].weight.iloc[0]),
            offline=int(group.offline_ttc_weight.iloc[0])) for ic in ["aIC","SIC"]}
    out = Path(args.out)
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    manifest = dict(status="running", config=config, markets=len(tasks), workers=args.workers,
                    primary_raw_sha256=source["raw_sha256"], source_hashes=source["sources"],
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                    note="Reuses 120 primary markets; adds evaluations, not additional independent markets")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    (out/"tasks.json").write_text(json.dumps(tasks,indent=2))
    results=[]
    with (out/"raw.csv").open("w",newline="") as stream:
        writer=None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(evaluate,task,config,references[task["task_id"]]) for task in tasks]
            for done,future in enumerate(as_completed(futures),1):
                batch=future.result()
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=list(batch[0]))
                    writer.writeheader()
                writer.writerows(batch)
                stream.flush()
                results.extend(batch)
                if done%10==0:
                    print(json.dumps(dict(done=done,total=len(tasks),rows=len(results))),flush=True)
    data=pd.DataFrame(results)
    assert len(data)==960 and not data.duplicated(["task_id","ic","parameter"]).any()
    assert np.isfinite(data[["weight","ratio","ours_ratio","gain","seconds"]]).all().all()
    summary=data.groupby(["popularity","ic","parameter"]).agg(instances=("task_id","size"),
                  ratio=("ratio","mean"),ours_ratio=("ours_ratio","mean"),gain=("gain","mean"),participation=("participation","mean")).reset_index()
    assert summary.instances.eq(60).all()
    report=Path(args.report)
    summary.to_csv(report/"baseline_parameters.csv",index=False)
    lines=[r"\begin{table}[ht!]",r"\centering",r"\small",r"\setlength{\tabcolsep}{5pt}",r"\begin{tabular}{lrrrrrr}",r"\hline",
           r"Preferences & $K=5$ & $K=10$ & $K=20$ & $K=50$ & $K=100$ & Ours \\",r"\hline"]
    for pop in [0.,2.]:
        group=summary[summary.popularity.eq(pop)&summary.ic.eq("aIC")].set_index("parameter")
        lines.append(" & ".join(["Uniform" if pop==0 else "Common"]+[f"{group.loc[k,'ratio']:.3f}" for k in config["scheduled_intervals"]]+[f"{group.ours_ratio.iloc[0]:.3f}"])+r" \\")
    lines += [r"\hline",r"\end{tabular}",r"\caption{a-IC baseline sensitivity to schedule granularity. Each entry is a mean fixed-$R$ TTC ratio over the same 60 markets per popularity model, with $N=1,000$, $v=0.1,0.3,0.5$, $p=0.5,0.9$, and ten trials per cell. The proposed a-IC rule has no schedule-granularity parameter. All tested $K$ values are shown; lower is better.}",r"\label{tab:baseline-parameters}",r"\end{table}"]
    (report/"table_baseline_parameters.tex").write_text("\n".join(lines)+"\n")
    statements=[]
    for pop in [0.,2.]:
        group=summary[summary.popularity.eq(pop)].set_index(["ic","parameter"])
        gains=[float(group.loc[("aIC",k),"gain"]) for k in [10,100]]
        values=[float(group.loc[("SIC",t),"ratio"]) for t in config["thresholds"]]
        statements.append(("Under uniform rankings" if pop==0 else "Under common popularity")+
                          f", the a-IC paired gain changes from ${100*gains[0]:+.2f}\\%$ at $K=10$ to ${100*gains[1]:+.2f}\\%$ at $K=100$; the SIC baseline ratios at thresholds $0.25,0.5,0.75$ are "+
                          f"{values[0]:.3f}, {values[1]:.3f}, and {values[2]:.3f}, respectively.")
    text=(r"\paragraph{Sensitivity to the baseline's timing parameters.}"+"\n"+
          r"To test whether the comparison depends on the baseline's prescribed time parameters, we reuse all 120 main-grid markets with $N=1,000$, $v\in\{0.1,0.3,0.5\}$, $p\in\{0.5,0.9\}$, both popularity models, and trial indices zero through nine. We evaluate the predeclared interval counts $K\in\{5,10,20,50,100\}$ and SIC thresholds $0.25,0.5,0.75$, adding 960 baseline evaluations. The $K=10$ and threshold-$0.5$ controls reproduce their original weights exactly. Table \ref{tab:baseline-parameters} reports every a-IC schedule setting. "+
          " ".join(statements)+
          r" These checks concern fixed, report-independent parameter choices; none replaces the headline baseline after observing a test student's report. In particular, gains relative to the original $K=10$ baseline are not claims against the best possible schedule or all partition mechanisms. The d-IC departing-agent-excluded baseline has neither of these time parameters."+"\n\n"+
          r"\input{output/paper_experiments_20260907/report/table_baseline_parameters.tex}"+"\n")
    (report/"section_robustness.tex").write_text(text)
    manifest.update(status="complete",rows=len(data),seconds=time.perf_counter()-started,
                    raw_sha256=hashlib.sha256((out/"raw.csv").read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
