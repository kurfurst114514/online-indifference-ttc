"""Small deterministic regression cases for Algorithms S1 and S3."""
import os
import unittest
from unittest.mock import patch

from FastOfflineIndiffTTC import offline_ttc_ranks
from OfflineIndiffTTC import offline_indifference_ttc
from VacancyTTC import VacancyInstance, offline_benchmark, run_online, trade


def market(preferences, owned, vacancies=(), priority=None):
    n = len(owned)
    return VacancyInstance(preferences, owned + list(vacancies), list(range(n)),
                           list(range(n, n + len(vacancies))), [0.] * n, [1.] * n,
                           list(range(n)) if priority is None else priority)


def schools(instance, matching):
    return [instance.seat_schools[matching[i]] for i in range(instance.n)]


class SchoolTTCTest(unittest.TestCase):
    def test_school_priority_can_differ_from_holder_priority(self):
        prefs = [[[0, 1], [2], [3]], [[2], [1], [0], [3]],
                 [[2], [3], [0], [1]], [[3], [0], [1], [2]]]
        instance = market(prefs, [2, 1, 0, 3])
        for fast in ("0", "1"):
            with patch.dict(os.environ, VACANCY_FAST_TTC=fast):
                outcome = offline_benchmark(instance)
                self.assertEqual(schools(instance, outcome), [0, 1, 2, 3])

    def test_disjoint_cycles_trade_in_the_same_round(self):
        prefs = [[[1], [0, 2, 3]], [[0], [1, 2, 3]],
                 [[3], [0, 1, 2]], [[2], [0, 1, 3]]]
        instance = market(prefs, [0, 1, 2, 3], priority=[3, 1, 2, 0])
        result, trace = offline_indifference_ttc(prefs, priority=instance.priority,
                                                 return_trace=True)
        self.assertEqual(trace[0]["cycles"], [[2, 3], [0, 1]])
        self.assertEqual(trace[0]["priority"], [3, 2, 1, 0])
        self.assertEqual(result, {0: 1, 1: 0, 2: 3, 3: 2})
        self.assertEqual(offline_ttc_ranks(instance.ranks, instance.endowments,
                                           instance.priority), result)

    def test_school_order_survives_changes_of_holders(self):
        # Two places per school. Owners of A and B alternate in R.
        prefs = [[[0, 1], [2]]] * 2 + [[[2], [0], [1]], [[2], [1], [0]]] * 2
        own = [2, 2, 0, 1, 0, 1]
        instance = market(prefs, own)
        for order, expected in [([0, 1, 2], [0, 0, 2, 1, 2, 1]),
                                ([1, 0, 2], [1, 1, 0, 2, 0, 2])]:
            args = dict(capacities=[2, 2, 2], school_order=order)
            reference = offline_indifference_ttc(prefs, own, instance.priority, **args)
            fast = offline_ttc_ranks(instance.ranks, own, instance.priority, **args)
            self.assertEqual(reference, dict(enumerate(expected)))
            self.assertEqual(fast, reference)
        for fast in ("0", "1"):
            with patch.dict(os.environ, VACANCY_FAST_TTC=fast):
                self.assertEqual(schools(instance, offline_benchmark(instance)),
                                 [0, 0, 2, 1, 2, 1])

    def test_history_orders_even_fully_endowed_schools(self):
        # Only the excluded first student's report is in history.
        prefs = [[[0], [2], [1]], [[0, 1], [2]], [[2], [0], [1]], [[2], [1], [0]]]
        instance = market(prefs, [0, 2, 0, 1])
        batches = [(.1, [0], False), (.2, [3, 2, 1], True)]
        for fast in ("0", "1"):
            with patch.dict(os.environ, VACANCY_FAST_TTC=fast):
                plain, _ = run_online(instance, batches, "baseline")
                guided, trace = run_online(instance, batches, "history", audit=True)
                self.assertEqual(trace[1]["school_order"], [1, 2, 0])
                self.assertEqual(schools(instance, plain), [0, 0, 2, 1])
                self.assertEqual(schools(instance, guided), [0, 1, 0, 2])

    def test_vacancy_uses_student_priority_and_releases_old_place(self):
        # Both students want the one free place at 2. Student 1 wins
        # under R and the next batch can use her released place at 1.
        prefs = [[[2], [0], [1], [3]], [[2], [1], [0], [3]], [[1], [3], [2], [0]]]
        instance = market(prefs, [0, 1, 3], [2], priority=[1, 0, 2])
        batches = [(.2, [0, 1], True), (.3, [2], True)]
        for fast in ("0", "1"):
            with patch.dict(os.environ, VACANCY_FAST_TTC=fast):
                for reference in (False, True):
                    result, trace = run_online(instance, batches, "baseline", audit=True,
                                               reference_singletons=reference)
                    self.assertEqual(schools(instance, result), [0, 2, 1])
                    self.assertEqual([t["public_after"] for t in trace], [[1], [2]])

    def test_singleton_keeps_tied_endowment_and_ignores_seat_ids(self):
        for prefs, expected in [([[[0, 1, 2]]], 2), ([[[0, 1], [2]]], 0)]:
            instance = market(prefs, [2], [1, 0])
            for fast in ("0", "1"):
                with patch.dict(os.environ, VACANCY_FAST_TTC=fast):
                    direct = trade(instance, [0], {1, 2})
                    full = trade(instance, [0], {1, 2}, reference_singletons=True)
                    self.assertEqual(direct, full)
                    self.assertEqual(schools(instance, direct[0]), [expected])

    def test_extend_both_orders_before_trading(self):
        # Initially only 0 is unsatisfied. Its school 0 precedes 1 and
        # 2 in the extended O even though it started last.
        prefs = [[[1], [0], [2]], [[0, 1], [2]], [[1, 2], [0]]]
        instance = market(prefs, [0, 1, 2])
        args = dict(priority=[2, 1, 0], school_order=[2, 1, 0])
        outcome, trace = offline_indifference_ttc(prefs, return_trace=True, **args)
        self.assertEqual(trace[0]["school_order"], [0, 1, 2])
        self.assertEqual(outcome, {0: 1, 1: 0, 2: 2})
        self.assertEqual(offline_ttc_ranks(instance.ranks, [0, 1, 2], **args), outcome)


if __name__ == "__main__":
    unittest.main()
