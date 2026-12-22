"""Server-only paired evaluation; every output directory must be new."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

from VacancyTTC import offline_benchmark, minimum_ir_weight, weight
from paper_data import make_instance, load_profile
from paper_mechanisms import ICS, singleton_counts, baseline, wic_grid, allocation_metrics


def task_seed(base, identity):
    return int.from_bytes(hashlib.sha256(json.dumps([base, identity], sort_keys=True).encode()).digest()[:8], "little")


def tasks_for(config, stage, data_directory, confirmation=None):
    tasks = []
    stages = ["main", "capacity", "timing", "scale", "empirical"] if stage == "all" else [stage]
    def add(suite, dataset, n, m, vacancy, tie, popularity, time_model, trial, base=None):
        row = dict(suite=suite, dataset=dataset, n=n, schools=m, vacancy_rate=vacancy,
                   tie_probability=tie, popularity=popularity, time_model=time_model, trial=trial)
        row["seed"] = task_seed(config["seed"] if base is None else base, row)
        row["task_id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:20]
        tasks.append(row)
    for suite in stages:
        setting = config[suite]
        if suite == "confirmation":
            for cell in confirmation["cells"]:
                for trial in range(setting["trials"]):
                    add(suite, "random", cell["n"], cell["schools"], cell["vacancy_rate"],
                        cell["tie_probability"], cell["popularity"], "uniform", trial, setting["seed"])
        elif suite == "empirical":
            for dataset in setting["datasets"]:
                profiles, m = load_profile(dataset, str(data_directory))
                sizes = setting["sushi_sizes"] if dataset == "sushi" else setting["mariner_sizes"] if dataset == "mariner" else [len(profiles)]
                ties = [-1.0] if dataset == "mariner" else setting["tie_probabilities"]
                for n, v, p, trial in itertools.product(sizes, setting["vacancy_rates"], ties, range(setting["trials"])):
                    add(suite, dataset, n, m, v, p, -1.0, "uniform", trial)
        else:
            densities = setting.get("densities", [setting.get("density", 5)])
            time_models = ["fixed_" + str(w) for w in setting["widths"]] if suite == "timing" else ["uniform"]
            for n, v, p, pop, density, tm, trial in itertools.product(
                    setting["sizes"], setting["vacancy_rates"], setting["tie_probabilities"],
                    setting["popularities"], densities, time_models, range(setting["trials"])):
                add(suite, "random", n, max(4, n // density), v, p, pop, tm, trial)
    assert len({r["task_id"] for r in tasks}) == len(tasks)
    np.random.default_rng(config["seed"]).shuffle(tasks)
    return tasks


def evaluate(task, data_directory):
    sys.setrecursionlimit(20000)
    start = time.perf_counter()
    instance = make_instance(task, data_directory)
    started = time.perf_counter()
    offline_weight = weight(instance, offline_benchmark(instance))
    offline_seconds = time.perf_counter() - started
    started = time.perf_counter()
    optimum = minimum_ir_weight(instance)
    optimum_seconds = time.perf_counter() - started
    mean_classes = float(np.mean([len(p) for p in instance.preferences]))
    tied_pairs = sum(sum(len(t) * (len(t) - 1) // 2 for t in p) for p in instance.preferences)
    observed_tie_fraction = tied_pairs / (instance.n * instance.m * (instance.m - 1) / 2)
    common = dict(task, density=instance.n / instance.m, initial_vacancies=len(instance.vacancies),
                  mean_classes=mean_classes, observed_tie_fraction=observed_tie_fraction,
                  offline_ttc_weight=offline_weight, minimum_ir_weight=optimum,
                  offline_seconds=offline_seconds, optimum_seconds=optimum_seconds)
    rows = []
    methods = []
    for ic in ICS:
        methods.extend([(ic, "baseline"), (ic, "ours"), (ic, "no_history"),
                        (ic, "partition_history"), (ic, "closed_partition")])
    methods.extend([("SIC", "no_guard"), ("WIC", "grid10")])
    # Randomized evaluation order mitigates systematic warm-cache timing effects.
    np.random.default_rng(task["seed"] ^ 0x101023).shuffle(methods)
    for ic, method in methods:
        started = time.perf_counter()
        if method in ("ours", "no_history", "no_guard"):
            allocation, metadata = singleton_counts(instance, ic, history=method != "no_history", guard=method != "no_guard")
        elif method == "grid10":
            allocation, metadata = wic_grid(instance)
        else:
            allocation, metadata = baseline(instance, ic, history=method == "partition_history", closed=method == "closed_partition")
        seconds = time.perf_counter() - started
        metadata.pop("trace", None)
        metrics = allocation_metrics(instance, allocation)
        assert optimum <= metrics["weight"] and optimum <= offline_weight
        rows.append(dict(common, ic=ic, method=method, **metrics, ratio=metrics["weight"] / offline_weight,
                         opt_ratio=metrics["weight"] / optimum, seconds=seconds, **metadata))
    for ic in ICS:
        reference = next(r for r in rows if r["ic"] == ic and r["method"] == "baseline")
        ours = next(r for r in rows if r["ic"] == ic and r["method"] == "ours")
        plain = next(r for r in rows if r["ic"] == ic and r["method"] == "no_history")
        if task["tie_probability"] in (0.0, 1.0) or not instance.vacancies:
            assert ours["weight"] == plain["weight"], (ic, task, "strict/degenerate ablation")
        for row in rows:
            if row["ic"] == ic:
                row["baseline_weight"] = reference["weight"]
                row["gain"] = (reference["weight"] - row["weight"]) / reference["weight"]
    for row in rows:
        if row["ic"] == "WIC":
            row.update(baseline_weight=float("nan"), gain=float("nan"))
    if task["tie_probability"] == 1.0:
        assert all(r["weight"] == instance.n for r in rows) and offline_weight == instance.n
    return rows, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="paper_experiment_config.json")
    parser.add_argument("--stage", choices=["all", "main", "capacity", "timing", "scale", "empirical", "confirmation"], default="all")
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--confirmation")
    args = parser.parse_args()
    if os.name == "nt":
        raise SystemExit("Large experiments must run on the designated server; use verify_paper_mechanisms.py locally.")
    if platform.node().lower() != "aa":
        raise SystemExit("Unexpected host: " + platform.node())
    os.environ["VACANCY_FAST_TTC"] = "1"
    config = json.loads(Path(args.config).read_text())
    confirmation = json.loads(Path(args.confirmation).read_text()) if args.confirmation else None
    tasks = tasks_for(config, args.stage, args.data, confirmation)
    if args.limit:
        tasks = tasks[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="running", host=platform.node(), python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    workers=args.workers, stage=args.stage, config=config, tasks=len(tasks),
                    started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                    sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('.').glob('*.py')},
                    empirical_sources=json.loads((Path(args.data) / "sources.json").read_text()),
                    confirmation_selection=confirmation,
                    priority="R=0,...,n-1; fixed O=0,...,m-1; no priority optimization",
                    comparison="actual three manuscript singleton mechanisms, not the previous selected portfolio")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "tasks.json").write_text(json.dumps(tasks, indent=2))
    started = time.perf_counter()
    errors, row_count, done = [], 0, 0
    with (out / "raw.csv").open("w", newline="", encoding="utf-8") as stream, (out / "errors.jsonl").open("w") as err:
        writer = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(evaluate, task, args.data): task for task in tasks}
            for future in as_completed(futures):
                done += 1
                try:
                    batch, elapsed = future.result()
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(batch[0]))
                        writer.writeheader()
                    writer.writerows(batch)
                    row_count += len(batch)
                    stream.flush()
                except Exception as error:
                    record = dict(task=futures[future], error=repr(error))
                    errors.append(record)
                    err.write(json.dumps(record) + "\n")
                    err.flush()
                if done % max(1, len(tasks) // 100) == 0 or done == len(tasks):
                    progress = dict(done=done, total=len(tasks), rows=row_count, errors=len(errors), seconds=round(time.perf_counter() - started, 2))
                    (out / "progress.json").write_text(json.dumps(progress))
                    print(json.dumps(progress), flush=True)
    manifest.update(status="complete" if not errors else "completed_with_errors", errors=errors, rows=row_count,
                    seconds=time.perf_counter() - started, finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    raw_sha256=hashlib.sha256((out / "raw.csv").read_bytes()).hexdigest())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if errors:
        raise SystemExit("Experiment failures: " + str(len(errors)))


if __name__ == "__main__":
    main()
