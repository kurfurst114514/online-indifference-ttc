"""School-count implementations of the three singleton mechanisms.

The reported results used the experiment code at Git revision f2d6536.
Subsequent S1/S3 changes affect the offline benchmark and batch trades.
Capacity-unit IDs are internal and never additional preference types.
"""
from dataclasses import replace

import numpy as np

from ICTimingTTC import partition_batches, closed_partition, participation
from VacancyTTC import batches, run_online, weight


ICS = ("aIC", "dIC", "SIC")


def canonical_units(instance):
    """A report-independent representation with fixed school order 0,...,m-1."""
    ordered = sorted(range(len(instance.seat_schools)),
                     key=lambda h: (instance.seat_schools[h], h))
    inverse = {old: new for new, old in enumerate(ordered)}
    return replace(instance, seat_schools=[instance.seat_schools[h] for h in ordered],
                   endowments=[inverse[h] for h in instance.endowments],
                   vacancies=sorted(inverse[h] for h in instance.vacancies))


def singleton_counts(instance, ic, history=True, guard=True, audit=False):
    """Return school assignments, implementing the paper literally by counts."""
    assert ic in ICS
    n, m = instance.n, instance.m
    own = np.asarray([instance.seat_schools[h] for h in instance.endowments])
    b = np.bincount([instance.seat_schools[h] for h in instance.vacancies], minlength=m)
    initial_b = b.copy()
    z = np.zeros(m, dtype=int)
    demand = np.zeros(m, dtype=float)
    allocation = np.full(n, -1, dtype=int)
    times = instance.departures if ic == "aIC" else instance.arrivals
    position = {i: k for k, i in enumerate(instance.priority)}
    order = sorted(range(n), key=lambda i: (times[i], position[i]))
    menu_sizes, trace = [], []
    for step, i in enumerate(order):
        before = b > 0
        menu_sizes.append(int(before.sum()))
        available = before.copy()
        available[own[i]] = True
        best_rank = int(instance.ranks[i, available].min())
        best = np.flatnonzero(available & (instance.ranks[i] == best_rank))
        if own[i] in best:
            chosen = int(own[i])
        else:
            scores = demand / max(1, step) / (1 + b) if history else np.zeros(m)
            chosen = min(best.tolist(), key=lambda h: (
                int(b[h] == 1) if ic == "SIC" and guard else 0, scores[h], h))
        b[own[i]] += 1
        b[chosen] -= 1
        if ic == "SIC":
            z[~before] += b[~before]
            b[~before] = 0
            assert np.all(~(b > 0) | before), "A closed school reopened"
        allocation[i] = chosen
        demand += 1.0 / instance.ranks[i]
        assert np.all(b >= 0) and np.all(z >= 0)
        assert int(b.sum() + z.sum()) == len(instance.vacancies)
        if audit:
            trace.append(dict(student=int(i), time=float(times[i]),
                              menu_before=np.flatnonzero(before).tolist(),
                              menu_after=np.flatnonzero(b > 0).tolist(), school=chosen))
    capacities = np.bincount(instance.seat_schools, minlength=m)
    assert np.array_equal(np.bincount(allocation, minlength=m) + b + z, capacities)
    assert np.all(instance.ranks[np.arange(n), allocation] <= instance.ranks[np.arange(n), own])
    return allocation, dict(participation=1.0, mean_batch=1.0, batches=n,
                            parked_fraction=float(z.sum() / max(1, len(instance.vacancies))),
                            final_menu_fraction=float((b > 0).sum() / max(1, (initial_b > 0).sum())),
                            mean_menu=float(np.mean(menu_sizes)), trace=trace)


def school_outcome(instance, matching):
    return np.asarray([instance.seat_schools[matching[i]] for i in range(instance.n)])


def allocation_metrics(instance, schools):
    indices = np.arange(instance.n)
    ranks = instance.ranks[indices, schools]
    own = np.asarray([instance.seat_schools[h] for h in instance.endowments])
    own_ranks = instance.ranks[indices, own]
    assert np.all(ranks <= own_ranks)
    assert np.all(np.bincount(schools, minlength=instance.m) <=
                  np.bincount(instance.seat_schools, minlength=instance.m))
    return dict(weight=int(ranks.sum()), mean_rank=float(ranks.mean()),
                top_choice=float(np.mean(ranks == 1)),
                strict_improvement=float(np.mean(ranks < own_ranks)),
                changed_school=float(np.mean(schools != own)))


def baseline(instance, ic, history=False, closed=False):
    commitments = partition_batches(instance, ic, intervals=10, threshold=0.5)
    if closed:
        matching = closed_partition(instance, commitments)
    else:
        matching, _ = run_online(instance, commitments, "history" if history else "baseline")
    stats = participation(commitments, instance.n)
    metadata = dict(participation=stats["participation"],
                    mean_batch=stats["mean_trading_batch"], batches=stats["trading_batches"],
                    parked_fraction=0.0, final_menu_fraction=float("nan"), mean_menu=float("nan"))
    return school_outcome(instance, matching), metadata


def wic_grid(instance):
    commitments = batches(instance, "grid", intervals=10)
    matching, _ = run_online(instance, commitments, "history")
    stats = participation(commitments, instance.n)
    return school_outcome(instance, matching), dict(
        participation=stats["participation"], mean_batch=stats["mean_trading_batch"],
        batches=stats["trading_batches"], parked_fraction=0.0,
        final_menu_fraction=float("nan"), mean_menu=float("nan"))
