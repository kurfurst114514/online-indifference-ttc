"""Combined preference/time manipulation checks for the actual paper methods."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace, asdict
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np

from VacancyTTC import generate_instance
from audit_ic_server import weak_orders
from paper_mechanisms import ICS, canonical_units, singleton_counts, baseline, wic_grid


def run(instance, ic, method):
    if method == "ours":
        return singleton_counts(instance, ic)[0]
    if method == "baseline":
        return baseline(instance, ic)[0]
    return wic_grid(instance)[0]


def one_case(index):
    instance = canonical_units(generate_instance(4, 3, [0., .25, .5][index % 3],
                                                  [0., .25, .5, .75, 1.][index % 5],
                                                  2. if index % 2 else 0., 619071000 + index))
    profiles = list(weak_orders(3))
    counts = {}
    witnesses = []
    for ic, method in [(ic, method) for ic in ICS for method in ("ours", "baseline")] + [("WIC", "grid10")]:
        key = ic + ":" + method
        counts[key] = 0
        truthful = run(instance, ic, method)
        for i in range(instance.n):
            a, d = instance.arrivals[i], instance.departures[i]
            points = [a + (d - a) * f for f in (.2, .5, .8)]
            critical = sorted(set(t for t in instance.arrivals + instance.departures + [.1, .2, .3, .4, .5, .6, .7, .8, .9] if a < t < d))
            if critical:
                t = critical[len(critical) // 2]
                points.extend([float(np.nextafter(t, a)), t, float(np.nextafter(t, d))])
            arrivals = [a] + points if ic in ("aIC", "SIC") else [a]
            departures = [d] + points if ic in ("dIC", "SIC") else [d]
            for reported_a, reported_d in itertools.product(arrivals, departures):
                if not a <= reported_a < reported_d <= d:
                    continue
                aa, dd = list(instance.arrivals), list(instance.departures)
                aa[i], dd[i] = reported_a, reported_d
                for preference in profiles:
                    pp = list(instance.preferences)
                    pp[i] = preference
                    deviating = replace(instance, arrivals=aa, departures=dd, preferences=pp)
                    allocation = run(deviating, ic, method)
                    counts[key] += 1
                    if instance.ranks[i, allocation[i]] < instance.ranks[i, truthful[i]]:
                        witnesses.append(dict(case=index, ic=ic, method=method, student=i,
                                              instance=asdict(instance), preference=preference,
                                              arrival=reported_a, departure=reported_d,
                                              truthful_school=int(truthful[i]), deviating_school=int(allocation[i])))
                        return dict(counts=counts, witnesses=witnesses)
    return dict(counts=counts, witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if os.name == "nt":
        raise SystemExit("Counterexample searches run only on the server")
    if Path(args.out).exists():
        raise SystemExit("Refusing to overwrite an existing audit")
    started = time.perf_counter()
    counts, witnesses = {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, future in enumerate(as_completed([pool.submit(one_case, i) for i in range(args.instances)]), 1):
            result = future.result()
            for key, value in result["counts"].items():
                counts[key] = counts.get(key, 0) + value
            witnesses.extend(result["witnesses"])
            print(json.dumps(dict(done=done, deviations=sum(counts.values()), witnesses=len(witnesses))), flush=True)
    Path(args.out).write_text(json.dumps(dict(instances=args.instances, counts=counts, deviations=sum(counts.values()),
                                           witnesses=witnesses, seconds=time.perf_counter() - started,
                                           note="All 13 weak orders on three schools; sampled admissible joint timing reports, including event ties. Finite search is not a proof."), indent=2))
    if witnesses:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
