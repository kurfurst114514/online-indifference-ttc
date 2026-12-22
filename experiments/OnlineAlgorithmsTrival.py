"""Algorithms 6-9 from Chapter 7 of ``Online Housing Market``.

Algorithm 6 is adapted as requested: every call to the paper's strict TTC
(Algorithm 5) is replaced by ``offline_indifference_ttc``, which supports weak
preferences.  Algorithms are registered by integer call ID so additional
comparison mechanisms can be added without changing the configuration format.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from OfflineIndiffTTC import offline_indifference_ttc


StudentId = int
SchoolId = int
Preference = Sequence[Sequence[SchoolId]]
Partition = List[Set[StudentId]]
PartitionAlgorithm = Callable[..., Partition]
OfflineAlgorithm = Callable[
    ..., Tuple[Dict[StudentId, SchoolId], List[dict]]
]
OnlineAlgorithm = Callable[..., Tuple[Dict[StudentId, SchoolId], List[dict]]]


@dataclass(frozen=True)
class OnlineAlgorithmResult:
    """Result and audit information for a configured online algorithm call."""

    matching: Dict[StudentId, SchoolId]
    partition: Tuple[Tuple[StudentId, ...], ...]
    trace: Tuple[dict, ...]
    call_sequence: Tuple[int, ...]


# ID 1 is this project's Offline Indifference TTC.  IDs 2, 3, ... are left
# available for future comparison algorithms with the same callable interface.
OFFLINE_ALGORITHM_REGISTRY: Dict[int, OfflineAlgorithm] = {
    1: offline_indifference_ttc,
}

ALGORITHM_CATALOG = {
    2: "Online Indifference TTC for d-IC (main.tex Algorithm 2)",
    3: "Online Indifference TTC for a-IC (main.tex Algorithm 3)",
    4: "Departure-Triggered Online Indifference TTC for a-IC",
    5: "Online Indifference TTC for SIC (main.tex Algorithm 5)",
    1: "Offline Indifference TTC",
    6: "Static Online TTC with configurable offline solver",
    7: "Departing-Agent-Excluded Partition",
    8: "Scheduled-Departure Partition",
    9: "Threshold-Triggered Partition",
}


def algorithm_5_sic(
    preferences: Sequence[Preference],
    initial_matching: Mapping[StudentId, SchoolId],
    arrival_times: Sequence[float],
    departure_times: Sequence[float],
    partition: Optional[Sequence[Set[StudentId]]] = None,
    priority: Optional[Sequence[StudentId]] = None,
    offline_algorithm_id: int = 1,
) -> Tuple[Dict[StudentId, SchoolId], List[dict]]:
    """Implement the SIC pseudocode: commit, then trade at departures."""
    students = _validate_market(preferences, initial_matching, arrival_times, departure_times)
    global_priority = list(range(len(students))) if priority is None else list(priority)
    if sorted(global_priority) != sorted(students):
        raise ValueError("priority must contain every student exactly once")
    try:
        offline_algorithm = OFFLINE_ALGORITHM_REGISTRY[offline_algorithm_id]
    except KeyError as exc:
        raise ValueError(f"unknown offline_algorithm_id: {offline_algorithm_id}") from exc

    current = dict(initial_matching)
    arrived: Set[StudentId] = set()
    finalized: Set[StudentId] = set()
    result: Dict[StudentId, SchoolId] = {}
    trace: List[dict] = []
    events = sorted(
        [(arrival_times[s], "arrival", s) for s in students]
        + [(departure_times[s], "departure", s) for s in students]
    )
    for time, event_type, student in events:
        if event_type == "arrival":
            arrived.add(student)
            trace.append({
                "trigger_student": student,
                "trigger_time": time,
                "event_type": event_type,
                "market": sorted(arrived - finalized),
                "active_students": [],
                "allocation": current.get(student),
                "partial_matching": {},
                "offline_trace": [],
            })
            continue

        # Commit the departing student before allowing the remaining market
        # to trade, as specified by the SIC pseudocode.
        result[student] = current[student]
        finalized.add(student)
        active = arrived - finalized
        partial: Dict[StudentId, SchoolId] = {}
        local_trace: List[dict] = []
        if active:
            partial, local_trace = _run_offline_on_coalition(
                coalition=active,
                preferences=preferences,
                initial_matching=current,
                priority=global_priority,
                offline_algorithm=offline_algorithm,
            )
            current.update(partial)
        trace.append({
            "trigger_student": student,
            "trigger_time": time,
            "event_type": event_type,
            "market": sorted(arrived - finalized),
            "active_students": sorted(active),
            "allocation": result[student],
            "partial_matching": partial,
            "offline_trace": local_trace,
        })

    return result, trace


def algorithm_4_departure_update_a_ic(
    preferences: Sequence[Preference],
    initial_matching: Mapping[StudentId, SchoolId],
    arrival_times: Sequence[float],
    departure_times: Sequence[float],
    partition: Optional[Sequence[Set[StudentId]]] = None,
    priority: Optional[Sequence[StudentId]] = None,
    offline_algorithm_id: int = 1,
) -> Tuple[Dict[StudentId, SchoolId], List[dict]]:
    """Implement the departure-triggered a-IC pseudocode variant."""
    students = _validate_market(preferences, initial_matching, arrival_times, departure_times)
    global_priority = list(range(len(students))) if priority is None else list(priority)
    if sorted(global_priority) != sorted(students):
        raise ValueError("priority must contain every student exactly once")
    try:
        offline_algorithm = OFFLINE_ALGORITHM_REGISTRY[offline_algorithm_id]
    except KeyError as exc:
        raise ValueError(f"unknown offline_algorithm_id: {offline_algorithm_id}") from exc

    current = dict(initial_matching)
    arrived: Set[StudentId] = set()
    finalized: Set[StudentId] = set()
    result: Dict[StudentId, SchoolId] = {}
    trace: List[dict] = []
    events = sorted(
        [(arrival_times[s], "arrival", s) for s in students]
        + [(departure_times[s], "departure", s) for s in students]
    )
    for time, event_type, student in events:
        if event_type == "arrival":
            arrived.add(student)
            trace.append({
                "trigger_student": student,
                "trigger_time": time,
                "event_type": event_type,
                "market": sorted(arrived - finalized),
                "active_students": [],
                "allocation": current.get(student),
                "partial_matching": {},
                "offline_trace": [],
            })
            continue

        active = arrived - finalized
        partial: Dict[StudentId, SchoolId] = {}
        local_trace: List[dict] = []
        if active:
            partial, local_trace = _run_offline_on_coalition(
                coalition=active,
                preferences=preferences,
                initial_matching=current,
                priority=global_priority,
                offline_algorithm=offline_algorithm,
            )
            current.update(partial)
        result[student] = current[student]
        finalized.add(student)
        trace.append({
            "trigger_student": student,
            "trigger_time": time,
            "event_type": event_type,
            "market": sorted(arrived - finalized),
            "active_students": sorted(active),
            "allocation": current[student],
            "partial_matching": partial,
            "offline_trace": local_trace,
        })

    return result, trace


def algorithm_3_a_ic(
    preferences: Sequence[Preference],
    initial_matching: Mapping[StudentId, SchoolId],
    arrival_times: Sequence[float],
    departure_times: Sequence[float],
    partition: Optional[Sequence[Set[StudentId]]] = None,
    priority: Optional[Sequence[StudentId]] = None,
    offline_algorithm_id: int = 1,
) -> Tuple[Dict[StudentId, SchoolId], List[dict]]:
    """Implement the a-IC mechanism in ``main.tex``.

    At an arrival, run Offline TTC on the market *before* adding the new
    student.  At a departure, finalize the student's current allocation.
    """
    students = _validate_market(preferences, initial_matching, arrival_times, departure_times)
    global_priority = list(range(len(students))) if priority is None else list(priority)
    if sorted(global_priority) != sorted(students):
        raise ValueError("priority must contain every student exactly once")
    try:
        offline_algorithm = OFFLINE_ALGORITHM_REGISTRY[offline_algorithm_id]
    except KeyError as exc:
        raise ValueError(f"unknown offline_algorithm_id: {offline_algorithm_id}") from exc

    current = dict(initial_matching)
    market: Set[StudentId] = set()
    finalized: Set[StudentId] = set()
    result: Dict[StudentId, SchoolId] = {}
    trace: List[dict] = []
    events = sorted(
        [(arrival_times[s], "arrival", s) for s in students]
        + [(departure_times[s], "departure", s) for s in students]
    )
    for time, event_type, student in events:
        if event_type == "departure":
            result[student] = current[student]
            finalized.add(student)
            market.discard(student)
            active: Set[StudentId] = set()
            partial: Dict[StudentId, SchoolId] = {}
            local_trace: List[dict] = []
        else:
            # Run TTC before adding the arriving student, exactly as in the
            # a-IC pseudocode.
            active = market - finalized
            partial = {}
            local_trace = []
            if active:
                partial, local_trace = _run_offline_on_coalition(
                    coalition=active,
                    preferences=preferences,
                    initial_matching=current,
                    priority=global_priority,
                    offline_algorithm=offline_algorithm,
                )
                current.update(partial)
            market.add(student)
        trace.append({
            "trigger_student": student,
            "trigger_time": time,
            "event_type": event_type,
            "market": sorted(market),
            "active_students": sorted(active),
            "allocation": current.get(student),
            "partial_matching": partial,
            "offline_trace": local_trace,
        })

    return result, trace


def algorithm_2_d_ic(
    preferences: Sequence[Preference],
    initial_matching: Mapping[StudentId, SchoolId],
    arrival_times: Sequence[float],
    departure_times: Sequence[float],
    partition: Optional[Sequence[Set[StudentId]]] = None,
    priority: Optional[Sequence[StudentId]] = None,
    offline_algorithm_id: int = 1,
) -> Tuple[Dict[StudentId, SchoolId], List[dict]]:
    """Implement the d-IC mechanism described as Algorithm 2 in ``main.tex``.

    At each departure, finalize the student's current allocation.  At each
    arrival, run Offline Indifference TTC on all arrived, not-yet-finalized
    students and carry the updated temporary allocation forward.
    """
    students = _validate_market(preferences, initial_matching, arrival_times, departure_times)
    global_priority = list(range(len(students))) if priority is None else list(priority)
    if sorted(global_priority) != sorted(students):
        raise ValueError("priority must contain every student exactly once")
    try:
        offline_algorithm = OFFLINE_ALGORITHM_REGISTRY[offline_algorithm_id]
    except KeyError as exc:
        raise ValueError(f"unknown offline_algorithm_id: {offline_algorithm_id}") from exc

    current = dict(initial_matching)
    finalized: Set[StudentId] = set()
    result: Dict[StudentId, SchoolId] = {}
    trace: List[dict] = []
    events = sorted(
        [(arrival_times[s], "arrival", s) for s in students]
        + [(departure_times[s], "departure", s) for s in students]
    )
    for time, event_type, student in events:
        if event_type == "departure":
            # A departure only commits the current temporary allocation.
            result[student] = current[student]
            finalized.add(student)
            active: Set[StudentId] = set()
        else:
            # An arrival triggers a fresh offline TTC among all students who
            # have arrived and have not yet been finalized.
            active = {
                s for s in students
                if s not in finalized and arrival_times[s] <= time
            }
        partial: Dict[StudentId, SchoolId] = {}
        local_trace: List[dict] = []
        if active:
            partial, local_trace = _run_offline_on_coalition(
                coalition=active,
                preferences=preferences,
                initial_matching=current,
                priority=global_priority,
                offline_algorithm=offline_algorithm,
            )
            current.update(partial)
        trace.append({
            "trigger_student": student,
            "trigger_time": time,
            "event_type": event_type,
            "active_students": sorted(active),
            "allocation": current.get(student),
            "partial_matching": partial,
            "offline_trace": local_trace,
        })

    return result, trace


def algorithm_7_departing_agent_excluded_partition(
    arrival_times: Sequence[float], departure_times: Sequence[float]
) -> Partition:
    """Algorithm 7: construct the departing-agent-excluded partition gamma."""

    students = _validate_times(arrival_times, departure_times)
    departure_order = sorted(students, key=lambda s: departure_times[s])
    assigned: Set[StudentId] = set()
    partition: Partition = []

    for departing in departure_order:
        if departing in assigned:
            continue
        arrived = {s for s in students if arrival_times[s] < departure_times[departing]}
        _append_nonempty(partition, {departing})
        _append_nonempty(partition, arrived - assigned - {departing})
        assigned = arrived

    return _validate_partition(partition, students)


def algorithm_8_scheduled_departure_partition(
    arrival_times: Sequence[float],
    departure_times: Sequence[float],
    schedule_intervals: Sequence[Sequence[float]],
    timeline: Sequence[float],
) -> Partition:
    """Algorithm 8: construct the scheduled-departure partition theta.

    ``schedule_intervals`` contains xi_1, ..., xi_k.  The complement within the
    timeline is xi_0, whose agents remain singletons.  Intervals use ``[start,
    end)``; an interval ending at ``t_plus`` also contains ``t_plus``.
    """

    students = _validate_times(arrival_times, departure_times)
    intervals = _validate_schedule(schedule_intervals, timeline)
    departure_interval = {
        s: _schedule_index(departure_times[s], intervals, timeline)
        for s in students
    }
    departure_order = sorted(students, key=lambda s: departure_times[s])
    considered_intervals = {0}
    assigned: Set[StudentId] = set()
    partition: Partition = []

    for departing in departure_order:
        interval_id = departure_interval[departing]
        if interval_id not in considered_intervals:
            coalition = {
                s
                for s in students
                if arrival_times[s] < departure_times[departing]
                and departure_interval[s] == interval_id
            }
            _append_nonempty(partition, coalition)
            considered_intervals.add(interval_id)
            assigned.update(coalition)
        elif departing not in assigned:
            _append_nonempty(partition, {departing})
            assigned.add(departing)

    return _validate_partition(partition, students)


def algorithm_9_threshold_triggered_partition(
    arrival_times: Sequence[float],
    departure_times: Sequence[float],
    threshold: float,
) -> Partition:
    """Algorithm 9: construct the threshold-triggered partition zeta.

    The paper's pseudocode uses theta on lines 7 and 10 although the surrounding
    definition names this partition zeta.  This implementation consistently
    returns zeta.  Agents already placed in its one possible non-singleton
    coalition are skipped later, as required by Example 8 and by the definition
    of a partition.
    """

    students = _validate_times(arrival_times, departure_times)
    departure_order = sorted(students, key=lambda s: departure_times[s])
    threshold_passed = False
    assigned: Set[StudentId] = set()
    partition: Partition = []

    for departing in departure_order:
        if departing in assigned:
            continue
        departure = departure_times[departing]
        if not threshold_passed and departure >= threshold:
            threshold_passed = True
            arrived = {s for s in students if arrival_times[s] < departure}
            _append_nonempty(partition, {departing})
            _append_nonempty(partition, arrived - assigned - {departing})
            assigned = arrived
        else:
            _append_nonempty(partition, {departing})
            assigned.add(departing)

    return _validate_partition(partition, students)


def algorithm_6_static_online_ttc(
    preferences: Sequence[Preference],
    initial_matching: Mapping[StudentId, SchoolId],
    arrival_times: Sequence[float],
    departure_times: Sequence[float],
    partition: Sequence[Set[StudentId]],
    offline_algorithm_id: int = 1,
    priority: Optional[Sequence[StudentId]] = None,
) -> Tuple[Dict[StudentId, SchoolId], List[dict]]:
    """Algorithm 6 using Offline Indifference TTC for every selected subset."""

    students = _validate_market(preferences, initial_matching, arrival_times, departure_times)
    coalitions = _validate_partition([set(group) for group in partition], students)
    coalition_of = {student: group for group in coalitions for student in group}
    departure_order = sorted(students, key=lambda s: departure_times[s])
    global_priority = list(range(len(students))) if priority is None else list(priority)
    if sorted(global_priority) != sorted(students):
        raise ValueError("priority must contain every student exactly once")

    try:
        offline_algorithm = OFFLINE_ALGORITHM_REGISTRY[offline_algorithm_id]
    except KeyError as exc:
        raise ValueError(f"unknown offline_algorithm_id: {offline_algorithm_id}") from exc

    matched: Set[StudentId] = set()
    result: Dict[StudentId, SchoolId] = {}
    trace: List[dict] = []
    for departing in departure_order:
        if departing in matched:
            continue
        coalition = coalition_of[departing]
        trigger_time = departure_times[departing]
        not_yet_arrived = {s for s in coalition if arrival_times[s] >= trigger_time}
        if not_yet_arrived:
            raise ValueError(
                "partition is not progress-preserving at departure of "
                f"student {departing}; unavailable students: {sorted(not_yet_arrived)}"
            )

        partial_matching, local_trace = _run_offline_on_coalition(
            coalition=coalition,
            preferences=preferences,
            initial_matching=initial_matching,
            priority=global_priority,
            offline_algorithm=offline_algorithm,
        )
        result.update(partial_matching)
        matched.update(coalition)
        trace.append(
            {
                "trigger_student": departing,
                "trigger_time": trigger_time,
                "coalition": sorted(coalition),
                "offline_algorithm_id": offline_algorithm_id,
                "partial_matching": partial_matching,
                "offline_trace": local_trace,
            }
        )

    if set(result) != students:
        raise RuntimeError("Algorithm 6 did not match every student")
    return result, trace


ONLINE_ALGORITHM_REGISTRY: Dict[int, OnlineAlgorithm] = {
    2: algorithm_2_d_ic,
    3: algorithm_3_a_ic,
    4: algorithm_4_departure_update_a_ic,
    5: algorithm_5_sic,
    6: algorithm_6_static_online_ttc,
}

PARTITION_ALGORITHM_REGISTRY: Dict[int, PartitionAlgorithm] = {
    7: algorithm_7_departing_agent_excluded_partition,
    8: algorithm_8_scheduled_departure_partition,
    9: algorithm_9_threshold_triggered_partition,
}


def run_online_algorithm(
    preferences: Sequence[Preference],
    initial_matching: Mapping[StudentId, SchoolId],
    arrival_times: Sequence[float],
    departure_times: Sequence[float],
    timeline: Sequence[float],
    online_algorithm_id: int = 6,
    partition_algorithm_id: int = 7,
    offline_algorithm_id: int = 1,
    priority: Optional[Sequence[StudentId]] = None,
    schedule_intervals: Optional[Sequence[Sequence[float]]] = None,
    threshold: Optional[float] = None,
) -> OnlineAlgorithmResult:
    """Dispatch algorithms by their stable numeric IDs from ``parameters.json``."""

    try:
        online_algorithm = ONLINE_ALGORITHM_REGISTRY[online_algorithm_id]
    except KeyError as exc:
        raise ValueError(f"unknown online_algorithm_id: {online_algorithm_id}") from exc

    if partition_algorithm_id == 7:
        partition = PARTITION_ALGORITHM_REGISTRY[7](
            arrival_times, departure_times
        )
    elif partition_algorithm_id == 8:
        partition = PARTITION_ALGORITHM_REGISTRY[8](
            arrival_times,
            departure_times,
            schedule_intervals or [],
            timeline,
        )
    elif partition_algorithm_id == 9:
        if threshold is None:
            raise ValueError("threshold is required for partition Algorithm 9")
        partition = PARTITION_ALGORITHM_REGISTRY[9](
            arrival_times, departure_times, threshold
        )
    else:
        try:
            partition_algorithm = PARTITION_ALGORITHM_REGISTRY[partition_algorithm_id]
        except KeyError as exc:
            raise ValueError(
                f"unknown partition_algorithm_id: {partition_algorithm_id}"
            ) from exc
        partition = partition_algorithm(
            arrival_times=arrival_times,
            departure_times=departure_times,
            schedule_intervals=schedule_intervals,
            timeline=timeline,
            threshold=threshold,
        )

    matching, trace = online_algorithm(
        preferences=preferences,
        initial_matching=initial_matching,
        arrival_times=arrival_times,
        departure_times=departure_times,
        partition=partition,
        offline_algorithm_id=offline_algorithm_id,
        priority=priority,
    )
    return OnlineAlgorithmResult(
        matching=matching,
        partition=tuple(tuple(sorted(group)) for group in partition),
        trace=tuple(trace),
        call_sequence=(partition_algorithm_id, online_algorithm_id, offline_algorithm_id),
    )


def register_offline_algorithm(
    call_id: int, algorithm: OfflineAlgorithm, name: str = "Custom Offline Algorithm"
) -> None:
    """Register a future offline comparison algorithm under a new call ID."""

    if call_id <= 0 or call_id in ALGORITHM_CATALOG:
        raise ValueError(f"algorithm ID {call_id} is invalid or already registered")
    OFFLINE_ALGORITHM_REGISTRY[call_id] = algorithm
    ALGORITHM_CATALOG[call_id] = name


def register_online_algorithm(call_id: int, algorithm: OnlineAlgorithm, name: str) -> None:
    """Register a future online comparison algorithm under a new call ID."""

    if call_id <= 0 or call_id in ALGORITHM_CATALOG:
        raise ValueError(f"algorithm ID {call_id} is invalid or already registered")
    ONLINE_ALGORITHM_REGISTRY[call_id] = algorithm
    ALGORITHM_CATALOG[call_id] = name


def register_partition_algorithm(
    call_id: int, algorithm: PartitionAlgorithm, name: str
) -> None:
    """Register a future partition algorithm under a new call ID."""

    if call_id <= 0 or call_id in ALGORITHM_CATALOG:
        raise ValueError(f"algorithm ID {call_id} is invalid or already registered")
    PARTITION_ALGORITHM_REGISTRY[call_id] = algorithm
    ALGORITHM_CATALOG[call_id] = name


def _run_offline_on_coalition(
    coalition: Set[StudentId],
    preferences: Sequence[Preference],
    initial_matching: Mapping[StudentId, SchoolId],
    priority: Sequence[StudentId],
    offline_algorithm: OfflineAlgorithm,
) -> Tuple[Dict[StudentId, SchoolId], List[dict]]:
    agents = sorted(coalition)
    agent_to_local = {agent: index for index, agent in enumerate(agents)}
    houses = sorted(initial_matching[agent] for agent in agents)
    school_to_local = {school: index for index, school in enumerate(houses)}

    local_preferences: List[List[List[SchoolId]]] = []
    for agent in agents:
        restricted: List[List[SchoolId]] = []
        for tier in preferences[agent]:
            local_tier = [school_to_local[h] for h in tier if h in school_to_local]
            if local_tier:
                restricted.append(local_tier)
        local_preferences.append(restricted)

    local_endowments = [
        school_to_local[initial_matching[agent]] for agent in agents
    ]
    local_priority = [agent_to_local[agent] for agent in priority if agent in coalition]
    local_result, local_trace = offline_algorithm(
        preferences=local_preferences,
        initial_matching=local_endowments,
        priority=local_priority,
        return_trace=True,
    )
    global_result = {
        agents[local_agent]: houses[local_school]
        for local_agent, local_school in local_result.items()
    }
    return global_result, local_trace


def _validate_market(
    preferences: Sequence[Preference],
    initial_matching: Mapping[StudentId, SchoolId],
    arrival_times: Sequence[float],
    departure_times: Sequence[float],
) -> Set[StudentId]:
    students = _validate_times(arrival_times, departure_times)
    expected = set(range(len(students)))
    if len(preferences) != len(students):
        raise ValueError("one preference is required for every student")
    if set(initial_matching) != expected or len(set(initial_matching.values())) != len(students):
        raise ValueError("initial_matching must be a student-school bijection")
    houses = set(initial_matching.values())
    for student, preference in enumerate(preferences):
        flattened = [school for tier in preference for school in tier]
        if len(flattened) != len(houses) or set(flattened) != houses:
            raise ValueError(
                f"student {student}'s preference must contain every endowed school once"
            )
    return students


def _validate_times(
    arrival_times: Sequence[float], departure_times: Sequence[float]
) -> Set[StudentId]:
    if not arrival_times or len(arrival_times) != len(departure_times):
        raise ValueError("arrival_times and departure_times must have equal nonzero length")
    if any(a >= d for a, d in zip(arrival_times, departure_times)):
        raise ValueError("each student must satisfy arrival_time < departure_time")
    event_times = list(arrival_times) + list(departure_times)
    if len(set(event_times)) != len(event_times):
        raise ValueError(
            "all arrival and departure times must be globally distinct"
        )
    return set(range(len(arrival_times)))


def _validate_partition(partition: Partition, students: Set[StudentId]) -> Partition:
    seen: Set[StudentId] = set()
    result: Partition = []
    for coalition in partition:
        group = set(coalition)
        if not group:
            continue
        if not group.issubset(students):
            raise ValueError(f"partition contains unknown students: {sorted(group - students)}")
        overlap = seen & group
        if overlap:
            raise ValueError(f"partition repeats students: {sorted(overlap)}")
        result.append(group)
        seen.update(group)
    if seen != students:
        raise ValueError(f"partition omits students: {sorted(students - seen)}")
    return result


def _append_nonempty(partition: Partition, coalition: Set[StudentId]) -> None:
    if coalition:
        partition.append(coalition)


def _validate_schedule(
    schedule_intervals: Sequence[Sequence[float]], timeline: Sequence[float]
) -> List[Tuple[float, float]]:
    if len(timeline) != 2 or timeline[0] >= timeline[1]:
        raise ValueError("timeline must be [t_minus, t_plus] with t_minus < t_plus")
    t_minus, t_plus = timeline
    intervals: List[Tuple[float, float]] = []
    for interval in schedule_intervals:
        if len(interval) != 2:
            raise ValueError("each schedule interval must contain [start, end]")
        start, end = interval
        if not (t_minus <= start < end <= t_plus):
            raise ValueError("schedule intervals must lie within the timeline")
        intervals.append((start, end))
    intervals.sort()
    if any(intervals[i][1] > intervals[i + 1][0] for i in range(len(intervals) - 1)):
        raise ValueError("schedule intervals must not overlap")
    return intervals


def _schedule_index(
    time: float,
    intervals: Sequence[Tuple[float, float]],
    timeline: Sequence[float],
) -> int:
    t_plus = timeline[1]
    for index, (start, end) in enumerate(intervals, start=1):
        if start <= time < end or (time == t_plus and end == t_plus):
            return index
    return 0
