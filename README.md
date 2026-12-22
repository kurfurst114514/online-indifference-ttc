# Online Indifference TTC

**Hao Xu, Jinshan Zhang, and Feng Wang**

[Read the supplementary material (PDF)](supplement.pdf) · [Browse the experiment code](experiments/)

How should a school reallocation mechanism break a tie when students arrive and leave at different times? Giving a student either of two equally preferred schools can change which places remain available to later students. This repository contains the original Python implementations and experiments for *Online Indifference TTC*.

The [appendix](supplement.pdf) covers the offline Top Trading Cycles (TTC) subroutine, proofs and pseudocode, alternative trading times, partition baselines, and additional experimental results.

## Run the local check

Start at the repository root with Python 3.13 in a fresh virtual environment. The local check uses NumPy and SciPy and generates its own test markets.

```sh
python -m pip install numpy==2.4.0 scipy==1.17.0
python experiments/verify_paper_mechanisms.py
```

The script checks ten small markets. It compares the school-count and seat-based implementations, checks individual rationality and capacity constraints, exercises the partition baselines, and compares the fast and reference offline algorithms. A successful run prints `PASS`.

## Find the implementation

| Topic | Entry points |
| --- | --- |
| Online allocation | [paper_mechanisms.py](experiments/paper_mechanisms.py) implements `singleton_counts` for a-IC, d-IC, and SIC, and `wic_grid` for batch allocation. |
| Offline TTC | [OfflineIndiffTTC.py](experiments/OfflineIndiffTTC.py) and [FastOfflineIndiffTTC.py](experiments/FastOfflineIndiffTTC.py) implement the reference and accelerated routines. |
| Partition baselines | [ICTimingTTC.py](experiments/ICTimingTTC.py) forms trading groups. [VacancyTTC.py](experiments/VacancyTTC.py) tracks available seats and executes trades. |
| Markets and parameters | [paper_data.py](experiments/paper_data.py) constructs markets. [paper_experiment_config.json](experiments/paper_experiment_config.json) specifies the grids and random seeds. |
| Evaluation and figures | [run_paper_experiments.py](experiments/run_paper_experiments.py) evaluates paired markets. [report_paper_experiments.py](experiments/report_paper_experiments.py) aggregates results and plots figures. |
| Additional checks | [audit_paper_server.py](experiments/audit_paper_server.py) tests deviations on small markets. [baseline_robustness.py](experiments/baseline_robustness.py) varies the [baseline parameters](experiments/baseline_robustness_config.json). |

## Data and full experiments

The empirical experiments use preference profiles from [SUSHI](https://www.kamishima.net/sushi/), [AGH](https://preflib.github.io/PrefLib-Jekyll/dataset/00009), and [Mariner](https://preflib.github.io/PrefLib-Jekyll/dataset/00003). The code simulates capacities, initial assignments, and availability windows. To download the profiles from their original sources, run the following from the repository root with a new target directory.

```sh
cd experiments
python paper_data.py --download data
```

The downloader records the source URLs and file hashes in `data/sources.json`. The datasets are distributed by their respective providers.

The original run used Linux, Python 3.13.9, NumPy 2.4.0, and SciPy 1.17.0. Analysis and plotting also used pandas 3.0.1 and Matplotlib 3.10.8. The full experiment scripts retain the original server checks. On a different Linux machine, adapt the hostname checks in `run_paper_experiments.py`, `baseline_robustness.py`, and, if resuming, `resume_paper_experiments.py` before starting a run. The local check above is independent of these restrictions.

Section E of the appendix describes how the experiments compare each mechanism with its corresponding baseline on the same markets. A lower empirical competitive ratio indicates a lower rank cost relative to the fixed-priority offline TTC benchmark. A positive paired improvement indicates a lower rank cost than the partition baseline.
