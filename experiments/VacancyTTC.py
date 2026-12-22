"""Capacitated housing markets and history-guided public-vacancy TTC.

Real endowments and the priority of all real and dummy students are fixed.
Only the bijection from currently PUBLIC seats to indifferent dummy owners is
changed by the history policy.  Uncommitted reports never enter its scores.
"""
from dataclasses import dataclass
from collections import Counter
from typing import List
import os

import numpy as np

from OfflineIndiffTTC import offline_indifference_ttc
from OnlineAlgorithmsTrival import (
    algorithm_7_departing_agent_excluded_partition,
    algorithm_8_scheduled_departure_partition,
    algorithm_9_threshold_triggered_partition,
)


@dataclass
class VacancyInstance:
    preferences: List[List[List[int]]]
    seat_schools: List[int]
    endowments: List[int]
    vacancies: List[int]
    arrivals: List[float]
    departures: List[float]
    priority: List[int]

    def __post_init__(self):
        self.n = len(self.preferences)
        self.m = max(self.seat_schools) + 1
        assert sorted(self.priority) == list(range(self.n))
        assert sorted(self.endowments + self.vacancies) == list(range(len(self.seat_schools)))
        self.ranks = np.empty((self.n, self.m), dtype=np.int32)
        for i, preference in enumerate(self.preferences):
            assert sorted(h for tier in preference for h in tier) == list(range(self.m))
            for rank, tier in enumerate(preference, 1):
                self.ranks[i, tier] = rank
        assert all(a < d for a, d in zip(self.arrivals, self.departures))


def generate_instance(n, schools, vacancy_rate, tie_probability, popularity, seed):
    """School IDs, seat IDs, endowments, times, and priorities have no heat ordering.

    popularity=0 gives independent uniform strict permutations. popularity=2
    is a Plackett-Luce model with shared N(0,1) log-qualities times two.
    Adjacent schools are subsequently merged with tie_probability.
    vacancy_rate means initial vacant seats / students, not / all seats.
    """
    rng = np.random.default_rng(seed)
    vacancies = round(n * vacancy_rate)
    own_types = np.arange(n) % schools
    rng.shuffle(own_types)
    vacant_types = np.tile(rng.permutation(schools), (vacancies + schools - 1) // schools)[:vacancies]
    rng.shuffle(vacant_types)
    seat_ids = rng.permutation(n + vacancies)
    seat_schools = np.empty(n + vacancies, dtype=int)
    seat_schools[seat_ids] = np.concatenate([own_types, vacant_types])
    qualities = rng.normal(size=schools)
    preferences = []
    for _ in range(n):
        order = np.argsort(-(popularity * qualities + rng.gumbel(size=schools)))
        tiers = [[int(order[0])]]
        for h in order[1:]:
            if rng.random() < tie_probability:
                tiers[-1].append(int(h))
            else:
                tiers.append([int(h)])
        preferences.append(tiers)
    endpoints = rng.random((n, 2))
    arrivals, departures = endpoints.min(axis=1), endpoints.max(axis=1)
    return VacancyInstance(preferences, seat_schools.tolist(), seat_ids[:n].tolist(),
                           seat_ids[n:].tolist(), arrivals.tolist(), departures.tolist(), list(range(n)))


def batches(instance, partition, intervals=10):
    """Return report-independent (time, real students, execute TTC) commitments."""
    a, d = instance.arrivals, instance.departures
    if partition == "departing_excluded":
        groups = algorithm_7_departing_agent_excluded_partition(a, d)
    elif partition == "scheduled":
        schedule = [[k / intervals, (k + 1) / intervals] for k in range(intervals)]
        groups = algorithm_8_scheduled_departure_partition(a, d, schedule, [0, 1])
    elif partition == "threshold":
        groups = algorithm_9_threshold_triggered_partition(a, d, .5)
    elif partition == "grid":
        uncommitted = set(range(instance.n))
        result = []
        events = [(float(t), 0, -1) for t in np.linspace(0, 1, intervals + 1)[1:]]
        events += [(d[i], 1, i) for i in range(instance.n)]
        for time, kind, i in sorted(events):
            if kind == 0:
                group = [j for j in sorted(uncommitted) if a[j] <= time <= d[j]]
                if group:
                    result.append((time, group, True))
                    uncommitted.difference_update(group)
            elif i in uncommitted:
                result.append((time, [i], False))
                uncommitted.remove(i)
        assert not uncommitted
        return result
    else:
        raise ValueError(partition)
    result = sorted((min(d[i] for i in group), sorted(group), True) for group in groups)
    assert sorted(i for _, g, _ in result for i in g) == list(range(instance.n))
    assert all(a[i] < t <= d[i] for t, g, _ in result for i in g)
    return result


def trade(instance, group, public_seats, dummy_seats, reference_singletons=False):
    """Exact adapter to Algorithm 1. Singleton shortcut is proved by its graph.

    If the real student owns a top available seat, all vertices are satisfied
    and she keeps it. Otherwise every indifferent dummy points to the sole
    unsatisfied real student, who takes the earliest-dummy-owned top seat.
    """
    if len(group) == 1 and not reference_singletons:
        i = group[0]
        own = instance.endowments[i]
        candidates = [own] + list(dummy_seats)
        best_rank = min(instance.ranks[i, instance.seat_schools[h]] for h in candidates)
        chosen = next(h for h in candidates if instance.ranks[i, instance.seat_schools[h]] == best_rank)
        new_public = set(public_seats)
        if chosen != own:
            new_public.remove(chosen)
            new_public.add(own)
        return {i: chosen}, new_public
    group_set = set(group)
    real_order = [i for i in instance.priority if i in group_set]
    available = sorted([instance.endowments[i] for i in real_order] + list(public_seats))
    local = {h: k for k, h in enumerate(available)}
    endowments = [local[instance.endowments[i]] for i in real_order] + [local[h] for h in dummy_seats]
    if os.environ.get("VACANCY_FAST_TTC") == "1":
        from FastOfflineIndiffTTC import offline_ttc_ranks
        ranks = np.ones((len(available),len(available)),dtype=np.int32)
        ranks[:len(real_order)] = instance.ranks[np.ix_(real_order,[instance.seat_schools[h] for h in available])]
        result = offline_ttc_ranks(ranks,endowments,list(range(len(available))))
        matching = {i:available[result[k]] for k,i in enumerate(real_order)}
        return matching,{available[result[k]] for k in range(len(real_order),len(available))}
    by_school = {}
    for h in available:
        by_school.setdefault(instance.seat_schools[h], []).append(local[h])
    profiles = []
    for i in real_order:
        tiers = [[k for h in tier for k in by_school.get(h, [])] for tier in instance.preferences[i]]
        profiles.append([tier for tier in tiers if tier])
    profiles += [[list(range(len(available)))]] * len(public_seats)
    result = offline_indifference_ttc(profiles, endowments, list(range(len(available))))
    matching = {i: available[result[k]] for k, i in enumerate(real_order)}
    return matching, {available[result[k]] for k in range(len(real_order), len(available))}


def run_online(instance, commitments, policy, audit=False, reference_singletons=False):
    public = set(instance.vacancies)
    final = {}
    history_sum = np.zeros(instance.m, dtype=float)
    history_count = 0
    trace = []
    for time, group, do_trade in commitments:
        if not do_trade:
            partial = {i: instance.endowments[i] for i in group}
            dummy_seats = sorted(public)
        else:
            counts = Counter(instance.seat_schools[h] for h in public)
            if policy == "history":
                demand = history_sum / max(1, history_count)
                dummy_seats = sorted(public, key=lambda h: (demand[instance.seat_schools[h]] /
                                     (1 + counts[instance.seat_schools[h]]), h))
            elif policy == "baseline":
                dummy_seats = sorted(public)
            else:
                raise ValueError(policy)
            partial, public = trade(instance, group, public, dummy_seats, reference_singletons)
        assert not set(final).intersection(partial)
        if audit:
            trace.append({"time": time, "group": group, "ttc": do_trade,
                          "history_count_before": history_count, "dummy_endowments": dummy_seats,
                          "assigned": partial, "public_after": sorted(public)})
        final.update(partial)
        # Only NOW are this batch's reports allowed to affect later policies.
        history_sum += (1.0 / instance.ranks[group]).sum(axis=0)
        history_count += len(group)
    assert len(final) == instance.n and len(set(final.values())) == instance.n
    assert set(final.values()).isdisjoint(public)
    assert len(public) == len(instance.vacancies)
    assert all(instance.ranks[i, instance.seat_schools[h]] <=
               instance.ranks[i, instance.seat_schools[instance.endowments[i]]] for i, h in final.items())
    return final, trace


def weight(instance, matching):
    return sum(int(instance.ranks[i, instance.seat_schools[h]]) for i, h in matching.items())


def offline_benchmark(instance):
    matching, _ = trade(instance, list(range(instance.n)), set(instance.vacancies), sorted(instance.vacancies))
    return matching


def minimum_ir_weight(instance):
    """Supplementary lower bound, clearly distinct from fixed-R offline TTC."""
    from scipy.optimize import linear_sum_assignment
    costs = instance.ranks[:, instance.seat_schools].copy()
    own = instance.ranks[np.arange(instance.n), [instance.seat_schools[h] for h in instance.endowments]]
    costs[costs > own[:, None]] = 10**8
    rows, cols = linear_sum_assignment(costs)
    assert np.all(costs[rows, cols] < 10**8)
    return int(costs[rows, cols].sum())
