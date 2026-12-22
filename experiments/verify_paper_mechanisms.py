"""Exactly ten local test markets; all larger tests are server-only."""
import os
import numpy as np
from VacancyTTC import generate_instance, offline_benchmark
from ICOptimizeTTC import run_candidate
from paper_mechanisms import canonical_units, singleton_counts, school_outcome, baseline, allocation_metrics, wic_grid


def main():
    for case in range(10):
        instance = canonical_units(generate_instance(8, 4, [0., .25, .5][case % 3],
                                                       [0., .25, .5, .9, 1.][case % 5],
                                                       [0., 2.][case % 2], 290907000 + case))
        for ic, candidate in [("aIC", "a_depart"), ("dIC", "d_arrive"), ("SIC", "s_monotone_support")]:
            schools, metadata = singleton_counts(instance, ic, audit=True)
            existing, _ = run_candidate(instance, candidate, "history")
            assert np.array_equal(schools, school_outcome(instance, existing)), (case, ic)
            allocation_metrics(instance, schools)
            for history, closed in [(False, False), (True, False), (False, True)]:
                allocation, _ = baseline(instance, ic, history, closed)
                allocation_metrics(instance, allocation)
        allocation_metrics(instance, wic_grid(instance)[0])
        os.environ["VACANCY_FAST_TTC"] = "0"
        expected = offline_benchmark(instance)
        os.environ["VACANCY_FAST_TTC"] = "1"
        actual = offline_benchmark(instance)
        assert expected == actual
    print("PASS: exactly 10 local markets; school-count/adapter equivalence, fixed orders, IR/capacity, baseline variants, and fast/reference offline equality.")


if __name__ == "__main__":
    main()
