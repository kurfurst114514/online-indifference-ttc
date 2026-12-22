"""Standalone implementation of Algorithm 1: Offline Indifference TTC."""

from __future__ import annotations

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
    prefs, endowments, _ = _validate_inputs(preferences, initial_matching, None)
    n = len(prefs)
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
) -> Dict[StudentId, SchoolId]: ...


@overload
def offline_indifference_ttc(
    preferences: Sequence[Preference],
    initial_matching: Optional[
        Union[Sequence[SchoolId], Mapping[StudentId, SchoolId]]
    ],
    priority: Optional[Sequence[StudentId]],
    return_trace: Literal[True],
) -> Tuple[Dict[StudentId, SchoolId], Trace]: ...


def offline_indifference_ttc(
    preferences: Sequence[Preference],
    initial_matching: Optional[
        Union[Sequence[SchoolId], Mapping[StudentId, SchoolId]]
    ] = None,
    priority: Optional[Sequence[StudentId]] = None,
    return_trace: bool = False,
) -> Union[Dict[StudentId, SchoolId], Tuple[Dict[StudentId, SchoolId], Trace]]:
    """Run the Offline Indifference TTC algorithm from the supplied PDF.

    Args:
        preferences: Ordered indifference classes for every student.  For
            example ``[[1, 2], [0]]`` represents ``1 ~ 2 > 0``.
        initial_matching: Initial matching mu_0.  A sequence maps its index to
            its value; a mapping can be passed directly.  The default is the
            identity matching.
        priority: Student priority order R, highest priority first.  The
            default is ``[0, 1, ..., n-1]``.
        return_trace: If true, return ``(pi, trace)`` instead of only ``pi``.

    Returns:
        The final matching pi, optionally accompanied by the round trace.

    The function implements Algorithm 1 directly: construct the multi-edge
    graph G, finalize satisfied terminal sinks, or extend R and trade every
    cycle in the reduced graph G'.
    """

    prefs, mu, order = _validate_inputs(preferences, initial_matching, priority)
    students = set(range(len(prefs)))
    pi: Dict[StudentId, SchoolId] = {}
    unassigned = set(students)
    trace: Trace = []

    while unassigned:
        graph, satisfied = _build_graph(prefs, unassigned, mu)
        terminal_sinks = _terminal_sinks(graph, satisfied)

        if terminal_sinks:
            finalized = set().union(*terminal_sinks)
            for student in finalized:
                pi[student] = mu[student]
            unassigned.difference_update(finalized)
            trace.append(
                {
                    "action": "finalize_terminal_sinks",
                    "terminal_sinks": [sorted(component) for component in terminal_sinks],
                    "matching": dict(mu),
                }
            )
            continue

        unsatisfied = unassigned - satisfied
        order = _extend_priority(order, unsatisfied, graph, unassigned)
        rank = {student: index for index, student in enumerate(order)}
        reduced_graph = {
            student: min(graph[student], key=rank.__getitem__)
            for student in unassigned
        }
        cycles = _functional_cycles(reduced_graph)
        if not cycles:
            raise RuntimeError("the reduced graph G' contains no cycle")

        old_mu = dict(mu)
        cycle_students = set().union(*cycles)
        for cycle in cycles:
            for student in cycle:
                mu[student] = old_mu[reduced_graph[student]]

        order = [s for s in order if s not in cycle_students] + [
            s for s in order if s in cycle_students
        ]
        trace.append(
            {
                "action": "trade_cycles",
                "cycles": [_ordered_cycle(cycle, reduced_graph) for cycle in cycles],
                "matching": dict(mu),
                "priority": list(order),
            }
        )

    result = dict(pi)
    return (result, trace) if return_trace else result


def _validate_inputs(
    preferences: Sequence[Preference],
    initial_matching: Optional[
        Union[Sequence[SchoolId], Mapping[StudentId, SchoolId]]
    ],
    priority: Optional[Sequence[StudentId]],
) -> Tuple[List[List[List[SchoolId]]], Dict[StudentId, SchoolId], List[StudentId]]:
    n = len(preferences)
    if n == 0:
        raise ValueError("preferences must contain at least one student")
    expected = list(range(n))

    prefs: List[List[List[SchoolId]]] = []
    for student, preference in enumerate(preferences):
        tiers = [list(tier) for tier in preference]
        flattened = [school for tier in tiers for school in tier]
        if not tiers or any(not tier for tier in tiers):
            raise ValueError(f"student {student} has an empty indifference class")
        if sorted(flattened) != expected:
            raise ValueError(
                f"student {student}'s preference must contain every school once"
            )
        prefs.append(tiers)

    if initial_matching is None:
        mu = dict(enumerate(expected))
    elif isinstance(initial_matching, Mapping):
        mu = dict(initial_matching)
    else:
        mu = dict(enumerate(initial_matching))
    if set(mu) != set(expected) or sorted(mu.values()) != expected:
        raise ValueError("initial_matching must be a student-school bijection")

    order = expected if priority is None else list(priority)
    if sorted(order) != expected:
        raise ValueError("priority must be a permutation of all students")
    return prefs, mu, order


def _build_graph(
    preferences: Sequence[Preference],
    unassigned: Set[StudentId],
    matching: Mapping[StudentId, SchoolId],
) -> Tuple[Dict[StudentId, Set[StudentId]], Set[StudentId]]:
    owner = {matching[student]: student for student in unassigned}
    available_schools = set(owner)
    graph: Dict[StudentId, Set[StudentId]] = {}
    satisfied: Set[StudentId] = set()

    for student in unassigned:
        favorite_schools: Set[SchoolId] = set()
        for indifference_class in preferences[student]:
            favorite_schools = set(indifference_class) & available_schools
            if favorite_schools:
                break
        if not favorite_schools:
            raise RuntimeError(f"student {student} has no available school")
        graph[student] = {owner[school] for school in favorite_schools}
        if matching[student] in favorite_schools:
            satisfied.add(student)
    return graph, satisfied


def _terminal_sinks(
    graph: Mapping[StudentId, Set[StudentId]], satisfied: Set[StudentId]
) -> List[Set[StudentId]]:
    sinks: List[Set[StudentId]] = []
    for component in _strongly_connected_components(graph):
        if component.issubset(satisfied) and all(
            graph[student].issubset(component) for student in component
        ):
            sinks.append(component)
    return sinks


def _extend_priority(
    priority: Sequence[StudentId],
    unsatisfied: Set[StudentId],
    graph: Mapping[StudentId, Set[StudentId]],
    unassigned: Set[StudentId],
) -> List[StudentId]:
    extended = [student for student in priority if student in unsatisfied]
    ordered = set(extended)
    while ordered != unassigned:
        new_layer = {
            student
            for student in unassigned - ordered
            if not graph[student].isdisjoint(ordered)
        }
        if not new_layer:
            raise RuntimeError("priority extension stalled before ordering all students")
        extended.extend(student for student in priority if student in new_layer)
        ordered.update(new_layer)
    return extended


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
    graph: Mapping[StudentId, Set[StudentId]],
) -> List[Set[StudentId]]:
    index = 0
    indices: Dict[StudentId, int] = {}
    lowlink: Dict[StudentId, int] = {}
    stack: List[StudentId] = []
    on_stack: Set[StudentId] = set()
    components: List[Set[StudentId]] = []

    def visit(node: StudentId) -> None:
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in graph[node]:
            if neighbor not in indices:
                visit(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])

        if lowlink[node] == indices[node]:
            component: Set[StudentId] = set()
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.add(member)
                if member == node:
                    break
            components.append(component)

    for node in graph:
        if node not in indices:
            visit(node)
    return components
