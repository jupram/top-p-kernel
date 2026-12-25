# SPDX-License-Identifier: Apache-2.0
"""Validate sweep.csv and write the medians in summary.csv."""
import csv
import itertools
import math
import statistics
from collections import defaultdict

KEY = ("batch", "vocab", "sigma", "p")
METRICS = ("boundary_pct", "dyadic_us", "radix_us", "sort_us",
           "dyadic_logits_us", "hf_logits_us")
SPEEDUPS = ("vs_radix", "vs_sort", "vs_transformers")


def summarize():
    groups = defaultdict(dict)
    with open("sweep.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) if k != "p" else float(row[k]) for k in KEY)
            seed = int(row["seed"])
            if seed in groups[key]:
                raise ValueError(f"Duplicate entry for {key} seed {seed}")
            values = {k: float(row[k]) for k in METRICS}
            if not all(math.isfinite(v) and v > 0 for v in values.values()):
                raise ValueError(f"Invalid measurement for {key} seed {seed}")
            if values["boundary_pct"] > 100:
                raise ValueError(f"Invalid bucket size for {key} seed {seed}")
            groups[key][seed] = values

    expected = list(itertools.product((1, 32, 256, 512), (32768, 128256),
                                      (1, 4), (0.7, 0.8, 0.9, 0.95)))
    if set(groups) != set(expected) or any(set(g) != {42, 43, 44} for g in groups.values()):
        raise ValueError("Expected all 64 configurations with three distinct seeds each")

    with open("summary.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow((*KEY, *METRICS, *SPEEDUPS))
        for key in expected:
            runs = groups[key].values()
            med = {k: statistics.median(run[k] for run in runs) for k in METRICS}
            ratios = (med["radix_us"] / med["dyadic_us"],
                      med["sort_us"] / med["dyadic_us"],
                      med["hf_logits_us"] / med["dyadic_logits_us"])
            writer.writerow((*key, *med.values(), *(round(v, 4) for v in ratios)))


if __name__ == "__main__":
    summarize()
