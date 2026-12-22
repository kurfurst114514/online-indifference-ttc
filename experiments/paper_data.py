"""Download official empirical profiles and make explicitly semi-synthetic markets."""
import argparse
from dataclasses import replace
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.request
import zipfile

import numpy as np

from VacancyTTC import generate_instance
from paper_mechanisms import canonical_units


SOURCES = {
    "agh2003": "https://raw.githubusercontent.com/PrefLib/PrefLib-Data/main/datasets/00009%20-%20agh/00009-00000001.soc",
    "agh2004": "https://raw.githubusercontent.com/PrefLib/PrefLib-Data/main/datasets/00009%20-%20agh/00009-00000002.soc",
    "mariner": "https://raw.githubusercontent.com/PrefLib/PrefLib-Data/main/datasets/00003%20-%20nasa/00003-00000001.toc",
    "sushi": "https://www.kamishima.net/asset/sushi3-2016.zip",
}


def parse_preflib(text):
    m = int(re.search(r"# NUMBER ALTERNATIVES:\s*(\d+)", text).group(1))
    voters = int(re.search(r"# NUMBER VOTERS:\s*(\d+)", text).group(1))
    profiles = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        count, order = line.split(":", 1)
        tiers = [[int(x) - 1 for x in token.strip("{}").split(",")]
                 for token in re.findall(r"\{[^}]+\}|\d+", order)]
        assert sorted(h for tier in tiers for h in tier) == list(range(m))
        profiles.extend([tiers] * int(count))
    assert len(profiles) == voters
    return profiles, m


def download_sources(directory):
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for name, url in SOURCES.items():
        request = urllib.request.Request(url, headers={"User-Agent": "Academic preference mechanism experiment"})
        with urllib.request.urlopen(request, timeout=45) as response:
            payload = response.read()
        filename = name + (".zip" if name == "sushi" else ".txt")
        (target / filename).write_bytes(payload)
        if name == "sushi":
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                wanted = [p for p in archive.namelist() if p.endswith("sushi3a.5000.10.order")]
                assert len(wanted) == 1, archive.namelist()
                (target / "sushi.order").write_bytes(archive.read(wanted[0]))
                for entry in archive.namelist():
                    if entry.lower().endswith("readme-en.txt"):
                        (target / "sushi_readme.txt").write_bytes(archive.read(entry))
        profiles, m = load_profile(name, str(target))
        mean_classes = float(np.mean([len(p) for p in profiles]))
        manifest[name] = dict(url=url, filename=filename, sha256=hashlib.sha256(payload).hexdigest(),
                              respondents=len(profiles), alternatives=m, mean_classes=mean_classes,
                              original_ties=any(any(len(t) > 1 for t in p) for p in profiles))
        print(json.dumps({name: manifest[name]}), flush=True)
    (target / "sources.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@lru_cache(maxsize=8)
def load_profile(name, directory):
    if name != "sushi":
        return parse_preflib((Path(directory) / (name + ".txt")).read_text(encoding="utf-8"))
    lines = (Path(directory) / "sushi.order").read_text().splitlines()
    profiles = []
    for line in lines[1:]:
        row = list(map(int, line.split()))
        assert len(row) == 12 and row[1] == 10, row
        assert sorted(row[2:]) == list(range(10))
        profiles.append([[h] for h in row[2:]])
    assert len(profiles) == 5000
    return profiles, 10


def coarsen(preference, probability, rng):
    if probability == 0:
        return [list(t) for t in preference]
    tiers = [list(preference[0])]
    for tier in preference[1:]:
        if rng.random() < probability:
            tiers[-1].extend(tier)
        else:
            tiers.append(list(tier))
    return tiers


def make_instance(task, data_directory):
    n, m, seed = task["n"], task["schools"], task["seed"]
    instance = generate_instance(n, m, task["vacancy_rate"],
                                 max(0, task["tie_probability"]), max(0, task["popularity"]), seed)
    if task["dataset"] != "random":
        profiles, actual_m = load_profile(task["dataset"], str(data_directory))
        assert actual_m == m
        rng = np.random.default_rng(seed ^ 0xAD13009)
        if task["dataset"].startswith("agh"):
            assert n == len(profiles)
            sampled = rng.permutation(n)
        else:
            sampled = rng.choice(len(profiles), n, replace=task["dataset"] == "mariner")
        preferences = [coarsen(profiles[int(i)], max(0, task["tie_probability"]), rng) for i in sampled]
        instance = replace(instance, preferences=preferences)
    if task["time_model"] != "uniform":
        width = float(task["time_model"].split("_")[1])
        rng = np.random.default_rng(seed ^ 0xDEAD101)
        arrivals = rng.uniform(0, 1 - width, n)
        instance = replace(instance, arrivals=arrivals.tolist(), departures=(arrivals + width).tolist())
    return canonical_units(instance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", required=True)
    args = parser.parse_args()
    download_sources(args.download)
