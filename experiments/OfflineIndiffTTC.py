"""Standalone implementation of Algorithm S1: Offline Indifference TTC."""

from __future__ import annotations

from collections import Counter
from numbers import Integral
from typing import Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union, overload


StudentId = int
SchoolId = int
Preference = Sequence[Sequence[SchoolId]]
Trace = List[dict]


def minimum_weight_ir_matching(
    preferences: Sequence[Preference],
    initial_matching: Optional[
        Union[Sequence[SchoolId], Mapping[StudentId, SchoolId]]
    ] = None,
) -> Dict[StudentId, SchoolId]:
    """Return a minimum-weight individually-rational perfect matching.

    The weight is the sum of indifference-class ranks.  Only schools weakly
    preferred to each student's endowment are admissible, matching TTC's IR
    domain.  A small dynamic-programming assignment solver is used so the
    baseline does not depend on optional third-party packages.
    """
    n = len(preferences)
    endowments, _, _, _ = _market_inputs(n, initial_matching, None, None, None)
    prefs = _validate_preferences(preferences, n)
    ranks: List[Dict[SchoolId, int]] = []
    for preference in prefs:
        rank_map: Dict[SchoolId, int] = {}
        for r, tier in enumerate(preference, start=1):
            for school in tier:
                rank_map[school] = r
        ranks.append(rank_map)

    costs: List[List[Optional[int]]] = []
    for student in range(n):
        endowment_rank = ranks[student][endowments[student]]
        costs.append([
            ranks[student][school] if ranks[student][school] <= endowment_rank else None
            for school in range(n)
        ])

    inf = 10**9
    dp: Dict[int, Tuple[int, Dict[StudentId, SchoolId]]] = {0: (0, {})}
    for student in range(n):
        next_dp: Dict[int, Tuple[int, Dict[StudentId, SchoolId]]] = {}
        for mask, (value, assignment) in dp.items():
            for school, cost in enumerate(costs[student]):
                if mask & (1 << school) or cost is None:
                    continue
                new_mask = mask | (1 << school)
                new_value = value + cost
                previous = next_dp.get(new_mask)
                if previous is None or new_value < previous[0]:
                    chosen = dict(assignment)
                    chosen[student] = school
                    next_dp[new_mask] = (new_value, chosen)
        dp = next_dp

    full = (1 << n) - 1
    if full not in dp or dp[full][0] >= inf:
        raise ValueError("No individually-rational perfect matching exists")
    return dp[full][1]


@overload
def offline_indifference_ttc(
    preferences: Sequence[Preference],
    initial_matching: Optional[
        Union[Sequence[SchoolId], Mapping[StudentId, SchoolId]]
    ] = None,
    priority: Optional[Sequence[StudentId]] = None,
    return_trace: Literal[False] = False,
    *, capacities: Optional[Sequence[int]] = None,
    school_order: Optional[Sequence[SchoolId]] = None,
) -> Dict[StudentId, SchoolId]: ...


@overload
def offline_indifference_ttc(
    preferences: Sequence[Preference],
    initial_matching: Optional[
        Union[Sequence[SchoolId], Mapping[StudentId, SchoolId]]
    ],
    priority: Optional[Sequence[StudentId]],
    return_trace: Literal[True],
    *, capacities: Optional[Sequence[int]] = None,
    school_order: Optional[Sequence[SchoolId]] = None,
) -> Tuple[Dict[StudentId, SchoolId], Trace]: ...


def offline_indifference_ttc(
    preferences: Sequence[Preference],
    initial_matching: Optional[
        Union[Sequence[SchoolId], Mapping[StudentId, SchoolId]]
    ] = None,
    priority: Optional[Sequence[StudentId]] = None,
    return_trace: bool = False,
    *,
    capacities: Optional[Sequence[int]] = None,
    school_order: Optional[Sequence[SchoolId]] = None,
) -> Union[Dict[StudentId, SchoolId], Tuple[Dict[StudentId, SchoolId], Trace]]:
    """Algorithm S1 on schools, with separate student and school orders.

    School IDs index capacities. Preferences list every school once in
    descending tiers, including any schools with zero capacity. Omitting
    capacities gives the original one-school-per-student interface.
    """
    n = len(preferences)
    mu, students, remaining, schools = _market_inputs(
        n, initial_matching, priority, capacities, school_order
    )
    prefs = _validate_preferences(preferences, len(remaining))
    trace: Trace = []
    while students:
        schools = [h for h in schools if remaining[h]]
        holders = {h: set() for h in schools}
        for i in students:
            holders[mu[i]].add(i)

        # Student nodes are i, school nodes are n + h. An undersubscribed
        # school can give a place to any active student without a release.
        active = set(students)
        graph = {n + h: active if len(owners) < remaining[h] else owners
                 for h, owners in holders.items()}
        unsatisfied = set()
        for i in students:
            for tier in prefs[i]:
                best = {n + h for h in tier if remaining[h]}
                if best:
                    break
            graph[i] = best
            if n + mu[i] not in best:
                unsatisfied.add(i)

        sinks = [
            component & active
            for component in _strongly_connected_components(graph)
            if component.isdisjoint(unsatisfied)
            and all(graph[v] <= component for v in component)
        ]
        if sinks:
            finalized = set().union(*sinks)
            for i in finalized:
                remaining[mu[i]] -= 1
            students = [i for i in students if i not in finalized]
            if return_trace:
                trace.append({"action": "finalize_terminal_sinks",
                              "terminal_sinks": [sorted(sink) for sink in sinks],
                              "matching": dict(enumerate(mu))})
            continue

        students, schools = _extend_orders(students, schools, unsatisfied, graph, n)
        school_rank = {n + h: k for k, h in enumerate(schools)}
        student_rank = {i: k for k, i in enumerate(students)}
        target = {i: min(graph[i], key=school_rank.__getitem__) for i in students}
        successor = {i: min(graph[target[i]], key=student_rank.__getitem__)
                     for i in students}
        cycles = _functional_cycles(successor)
        for cycle in cycles:
            for i in cycle:
                # For a school with spare capacity its successor need not
                # own a place there. Assign the school on the outgoing edge.
                mu[i] = target[i] - n
        students = _move_cycles_last(students, cycles)
        if return_trace:
            trace.append({"action": "trade_cycles",
                          "cycles": [_ordered_cycle(c, successor) for c in cycles],
                          "matching": dict(enumerate(mu)),
                          "priority": students.copy(), "school_order": schools.copy()})

    result = dict(enumerate(mu))
    return (result, trace) if return_trace else result


def _market_inputs(n, initial_matching, priority, capacities, school_order):
    """Copy invocation-local S1 state. Neither priority persists across calls."""
    if not n:
        raise ValueError("at least one student is required")
    students = list(range(n))
    if initial_matching is None:
        mu = students.copy()
    elif isinstance(initial_matching, Mapping):
        if set(initial_matching) != set(students):
            raise ValueError("initial_matching must cover every student")
        mu = [initial_matching[i] for i in students]
    else:
        mu = list(initial_matching)
    remaining = [1] * n if capacities is None else list(capacities)
    if any(not isinstance(c, Integral) or c < 0 for c in remaining):
        raise ValueError("capacities must be nonnegative integers")
    if len(mu) != n or any(not isinstance(h, Integral) or not 0 <= h < len(remaining)
                           for h in mu):
        raise ValueError("initial_matching must give every student a valid school")
    if any(count > remaining[h] for h, count in Counter(mu).items()):
        raise ValueError("initial_matching exceeds school capacity")
    schools = list(range(len(remaining)))
    r = students if priority is None else list(priority)
    o = schools if school_order is None else list(school_order)
    if sorted(r) != students or sorted(o) != schools:
        raise ValueError("R and O must permute the students and schools respectively")
    return mu, r, remaining, o


def _validate_preferences(preferences, m):
    prefs = []
    expected = list(range(m))
    for student, preference in enumerate(preferences):
        tiers = [list(tier) for tier in preference]
        if not tiers or any(not tier for tier in tiers):
            raise ValueError(f"student {student} has an empty indifference class")
        if sorted(h for tier in tiers for h in tier) != expected:
            raise ValueError(f"student {student}'s preference must contain every school once")
        prefs.append(tiers)
    return prefs


def _extend_orders(students, schools, unsatisfied, graph, n):
    """Append alternating layers, respecting the previous R and O within each."""
    r = [i for i in students if i in unsatisfied]
    o = []
    ordered = set(r)
    while len(ordered) < len(graph):
        before = len(ordered)
        layer = [h for h in schools if n + h not in ordered
                 and not graph[n + h].isdisjoint(ordered)]
        o.extend(layer)
        ordered.update(n + h for h in layer)
        layer = [i for i in students if i not in ordered
                 and not graph[i].isdisjoint(ordered)]
        r.extend(layer)
        ordered.update(layer)
        if len(ordered) == before:
            raise RuntimeError("S1 could not extend both priority orders")
    return r, o


def _move_cycles_last(students, cycles):
    """Move each cycle to the end of R, preserving R within each cycle."""
    if not cycles:
        raise RuntimeError("the reduced graph contains no cycle")
    position = {i: k for k, cycle in enumerate(cycles, 1) for i in cycle}
    return sorted(students, key=lambda i: position.get(i, 0))


def _functional_cycles(
    successor: Mapping[StudentId, StudentId],
) -> List[Set[StudentId]]:
    cycles: List[Set[StudentId]] = []
    globally_seen: Set[StudentId] = set()
    for start in successor:
        if start in globally_seen:
            continue
        path: List[StudentId] = []
        position: Dict[StudentId, int] = {}
        node = start
        while node not in globally_seen and node not in position:
            position[node] = len(path)
            path.append(node)
            node = successor[node]
        if node in position:
            cycles.append(set(path[position[node] :]))
        globally_seen.update(path)
    return cycles


def _ordered_cycle(
    cycle: Set[StudentId], successor: Mapping[StudentId, StudentId]
) -> List[StudentId]:
    start = min(cycle)
    ordered = [start]
    node = successor[start]
    while node != start:
        ordered.append(node)
        node = successor[node]
    return ordered


def _strongly_connected_components(
    graph: Mapping[int, Set[int]],
) -> List[Set[int]]:
    """Iterative Tarjan traversal for paths through both sides of the graph."""
    index = 0
    indices: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    stack: List[int] = []
    on_stack: Set[int] = set()
    components: List[Set[int]] = []

    def enter(node):
        nonlocal index
        indices[node] = lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        return node, iter(graph[node])

    for root in graph:
        if root in indices:
            continue
        frames = [enter(root)]
        while frames:
            node, edges = frames[-1]
            neighbor = next(edges, None)
            if neighbor is not None:
                if neighbor not in indices:
                    frames.append(enter(neighbor))
                elif neighbor in on_stack:
                    lowlink[node] = min(lowlink[node], indices[neighbor])
                continue
            frames.pop()
            if frames:
                parent = frames[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == indices[node]:
                component = set()
                while True:
                    member = stack.pop()
                    on_stack.remove(member)
                    component.add(member)
                    if member == node:
                        break
                components.append(component)
    return components
