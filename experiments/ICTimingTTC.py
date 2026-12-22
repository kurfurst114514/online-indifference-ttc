"""IC-preserving commitment schedules for the public-vacancy TTC adapter.

All unprocessed students are dormant: their seats and reports are unavailable
until commitment. Excluded students keep their endowments, WITHOUT vacancy TTC.
"""
import numpy as np

from VacancyTTC import trade


PARTITIONS = {"aIC": "scheduled", "dIC": "departing_excluded", "SIC": "threshold"}
VARIANTS = {"aIC_last": "aIC", "dIC_first": "dIC", "SIC_fixed10": "SIC", "SIC_fixed1": "SIC"}


def validate_commitments(instance, result):
    assert sorted(i for _, group, _ in result for i in group) == list(range(instance.n))
    assert all(instance.arrivals[i] <= t <= instance.departures[i]
               for t, group, _ in result for i in group)
    assert all(result[k][0] <= result[k+1][0] for k in range(len(result)-1))
    return result


def appointment_batches(instance, variant, intervals=10):
    grid = np.linspace(0, 1, intervals+1)[1:].tolist()
    position = {i:k for k,i in enumerate(instance.priority)}
    batches = {}
    fallbacks = []
    for i, (a,d) in enumerate(zip(instance.arrivals, instance.departures)):
        if variant == "dIC_first":
            candidates = [t for t in grid if t >= a]
            t = min(candidates) if candidates else None
        elif variant == "aIC_last":
            candidates = [t for t in grid if t <= d]
            t = max(candidates) if candidates else None
        elif variant == "SIC_fixed10":
            t = grid[position[i] % intervals]
        elif variant == "SIC_fixed1":
            t = .5
        else:
            raise ValueError(variant)
        if t is not None and a <= t <= d:
            batches.setdefault(t, []).append(i)
        else:
            fallbacks.append((d, [i], False))
    # At coincident events all scheduled trades precede no-trade departures.
    result = [(t,g,True) for t,g in batches.items()] + fallbacks
    result.sort(key=lambda x: (x[0], not x[2], x[1]))
    return validate_commitments(instance, result)


def partition_batches(instance, ic, intervals=10, threshold=.5):
    """Same real coalitions as Lesca 7/8/9, with safe vacancy participation.

    For 7 and 9, execute eligible coalitions immediately when formed, not at a
    later member departure: delaying execution can change vacancy-pool access.
    Singletons caused by exclusion/late arrival NEVER consume public seats.
    A legitimately eligible singleton coalition may use the vacancy pool.
    """
    a,d = instance.arrivals, instance.departures
    assigned = set()
    result = []
    considered = set()
    passed = False
    def add(t, group, execute):
        if group:
            group = sorted(group)
            result.append((t, group, execute))
            assigned.update(group)
    def bucket(i):
        return min(intervals-1, int(d[i]*intervals))
    for i in sorted(range(instance.n), key=lambda j:(d[j],j)):
        if i in assigned:
            continue
        t = d[i]
        if ic == "dIC":
            group = {j for j in range(instance.n) if a[j] < t and j not in assigned and j != i}
            add(t, [i], False)
            add(t, group, True)
        elif ic == "aIC":
            b = bucket(i)
            if b not in considered:
                group = {j for j in range(instance.n) if a[j] < t and bucket(j) == b and j not in assigned}
                considered.add(b)
                add(t, group, True)
            else:
                add(t, [i], False)
        elif ic == "SIC":
            if not passed and t >= threshold:
                passed = True
                group = {j for j in range(instance.n) if a[j] < t and j not in assigned and j != i}
                add(t, [i], False)
                add(t, group, True)
            else:
                add(t, [i], False)
        else:
            raise ValueError(ic)
    return validate_commitments(instance, result)


def closed_partition(instance, commitments):
    """Literal original partition TTC: unused public vacancies are not traded."""
    matching = {}
    for _,group,execute in commitments:
        if execute:
            partial,_ = trade(instance, group, set(), [])
        else:
            partial = {i:instance.endowments[i] for i in group}
        matching.update(partial)
    assert len(matching) == instance.n and len(set(matching.values())) == instance.n
    return matching


def participation(commitments, n):
    groups = [g for _,g,execute in commitments if execute]
    students = sum(map(len, groups))
    return {"participation":students/n, "trading_batches":len(groups),
            "mean_trading_batch":students/len(groups) if groups else 0.}
