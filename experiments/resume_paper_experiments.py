"""Resume the exact frozen tasks with more workers, retaining completed records."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time

from run_paper_experiments import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    assert platform.node().lower() == "aa" and os.name != "nt"
    assert os.environ.get("PAPER_COMPRESSED_TTC") != "1", "Keep the original engine"
    os.environ["VACANCY_FAST_TTC"] = "1"
    source, out = Path(args.source), Path(args.out)
    old = json.loads((source / "manifest.json").read_text())
    assert old["status"] in ("paused_for_worker_expansion", "complete")
    assert not old.get("compressed_ttc", False)
    assert not (source / "errors.jsonl").read_text().strip()
    for name, digest in old["sources"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    assert hashlib.sha256(Path("paper_experiment_config.json").read_bytes()).hexdigest() == old["config_sha256"]
    tasks = json.loads((source / "tasks.json").read_text())
    identities = {row["task_id"]: row for row in tasks}
    assert len(identities) == len(tasks) == old["tasks"]
    with (source / "raw.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        by_task = {}
        for row in reader:
            assert row["task_id"] in identities
            assert str(identities[row["task_id"]]["seed"]) == row["seed"]
            by_task.setdefault(row["task_id"], []).append(row)
    complete = {key: rows for key, rows in by_task.items() if len(rows) == 17}
    partial = {key: len(rows) for key, rows in by_task.items() if len(rows) != 17}
    assert len(partial) <= 1 and all(0 < count < 17 for count in partial.values())
    for rows in complete.values():
        assert len({(row["ic"], row["method"]) for row in rows}) == 17
    pending = [row for row in tasks if row["task_id"] not in complete]
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(old)
    manifest.update(status="running", workers=args.workers, sources=dict(old["sources"],
                    **{Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}),
                    resumed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    resumption=dict(source=str(source.resolve()), source_raw_sha256=hashlib.sha256((source / "raw.csv").read_bytes()).hexdigest(),
                                    retained_markets=len(complete), repeated_partial_tasks=partial,
                                    previous_workers=old["workers"], workers=args.workers,
                                    reason="Use idle CPU capacity; same mechanism code, configuration, tasks and seeds"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "tasks.json").write_text(json.dumps(tasks, indent=2))
    started = time.perf_counter()
    old_seconds = old.get("seconds", json.loads((source / "progress.json").read_text())["seconds"])
    errors, done = [], len(complete)
    row_count = done * 17
    with (out / "raw.csv").open("w", newline="") as stream, (out / "errors.jsonl").open("w") as err:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for rows in complete.values():
            writer.writerows(rows)
        stream.flush()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(evaluate, task, args.data): task for task in pending}
            for future in as_completed(futures):
                done += 1
                try:
                    rows, elapsed = future.result()
                    writer.writerows(rows)
                    row_count += len(rows)
                    stream.flush()
                except Exception as error:
                    record = dict(task=futures[future], error=repr(error))
                    errors.append(record)
                    err.write(json.dumps(record) + "\n")
                    err.flush()
                if done % max(1, len(tasks) // 100) == 0 or done == len(tasks):
                    progress = dict(done=done, total=len(tasks), rows=row_count, errors=len(errors),
                                    seconds=round(old_seconds + time.perf_counter() - started, 2),
                                    resumed_seconds=round(time.perf_counter() - started, 2))
                    (out / "progress.json").write_text(json.dumps(progress))
                    print(json.dumps(progress), flush=True)
    manifest.update(status="complete" if not errors else "completed_with_errors", rows=row_count,
                    errors=errors, seconds=old_seconds + time.perf_counter() - started,
                    resumed_seconds=time.perf_counter() - started,
                    finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    raw_sha256=hashlib.sha256((out / "raw.csv").read_bytes()).hexdigest())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    assert not errors, errors


if __name__ == "__main__":
    main()
