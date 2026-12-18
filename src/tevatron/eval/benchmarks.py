"""Benchmark registry — *which* datasets, *where* their qrels come from, and
*how* their scores aggregate into a headline table.

A `Benchmark` bundles the three benchmark-specific facts that the invariant
`metrics` core and the generic `summary` renderer must not hardcode:

  - `datasets`     — the ordered task list,
  - `evaluate()`   — resolve qrels for one dataset and score a ranklist
                     (delegates the actual metric math to `metrics.score`),
  - `summary_layout` — the row/aggregate structure for `summary.render`.

Adding a new benchmark (MTEB, BRIGHT, a private set) = adding one entry to
`BENCHMARKS`; nothing in `metrics`/`run`/`summary`/`backends` changes.
"""

from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass, field
from typing import Callable, List, Literal

from tevatron.eval.metrics import DEFAULT_K_VALUES, read_ranklist, score
from tevatron.eval.summary import Aggregate, SummaryLayout, SummaryRow

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# BEIR task structures (was hardcoded across beir_eval + aggregate + eval_beir15)
# --------------------------------------------------------------------------- #
BEIR_13 = [
    "arguana", "climate-fever", "dbpedia-entity", "fever", "fiqa", "hotpotqa",
    "nfcorpus", "nq", "quora", "scidocs", "scifact", "trec-covid",
    "webis-touche2020",
]
CQADUP_SUBS = [
    "cqadupstack-android", "cqadupstack-english", "cqadupstack-gaming",
    "cqadupstack-gis", "cqadupstack-mathematica", "cqadupstack-physics",
    "cqadupstack-programmers", "cqadupstack-stats", "cqadupstack-tex",
    "cqadupstack-unix", "cqadupstack-webmasters", "cqadupstack-wordpress",
]
PRIVATE_BEIR = ["bioasq", "robust04", "signal1m", "trec-news"]
# msmarco sits between BEIR-13 and cqadupstack in the 15-task set.
BEIR_15 = BEIR_13 + ["msmarco"] + CQADUP_SUBS
BEIR_19 = BEIR_15 + PRIVATE_BEIR
BEIR_18 = [d for d in BEIR_19 if d != "msmarco"]

DEFAULT_BEIR_CACHE = os.environ.get(
    "BEIR_CACHE_DIR", os.path.expanduser("~/.cache/tevatron/beir_qrels"))


@dataclass
class Benchmark:
    name: str                                  # display name, e.g. "BEIR-15"
    datasets: List[str]                        # ordered task list
    load_qrels: Callable[[str, str], dict]     # (dataset, cache_dir) -> qrels
    split_for: Callable[[str], str]            # dataset -> split name
    summary_layout: SummaryLayout              # row/aggregate structure
    default_cache_dir: str | None = None       # qrels cache/download root

    def evaluate(self, dataset: str, ranklist_path: str,
                 k_values=DEFAULT_K_VALUES, beir_cache_dir: str | None = None) -> dict:
        """Resolve qrels for `dataset`, score `ranklist_path`, return a metrics dict.

        The returned dict is `metrics.score(...)` plus a small provenance header
        (dataset/split/counts), matching the legacy `beir_eval.evaluate` schema so
        cached `*.metrics.json` files stay compatible.
        """
        cache_dir = beir_cache_dir or self.default_cache_dir
        qrels = self.load_qrels(dataset, cache_dir)
        results = read_ranklist(ranklist_path)
        m = score(qrels, results, k_values=k_values)
        return {
            "dataset": dataset,
            "split": self.split_for(dataset),
            "n_queries_qrels": len(qrels),
            "n_queries_ranked": len(results),
            **m,
        }


# --------------------------------------------------------------------------- #
# BEIR qrels loader (was beir_eval._beir_url_and_subdir + the GenericDataLoader
# block inside beir_eval.evaluate). Shared with utils/prepare_queries.
# --------------------------------------------------------------------------- #
def beir_url_and_subdir(dataset: str) -> tuple[str, str]:
    """Map a dataset name to (BEIR archive URL, on-disk data folder)."""
    base = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
    if dataset.startswith("cqadupstack-"):
        sub = dataset[len("cqadupstack-"):]
        return f"{base}/cqadupstack.zip", os.path.join("cqadupstack", sub)
    return f"{base}/{dataset}.zip", dataset


def beir_split_for(
    dataset: str, split: Literal["dev", "eval"] = "eval"
) -> str | None:
    if split == "dev":
        if dataset in [
            "dbpedia-entity",
            "fever",
            "fiqa",
            "hotpotqa",
            "msmarco",
            "nfcorpus",
            "quora",
        ]:
            return "dev"
        return None
    return "dev" if dataset == "msmarco" else "test"


def beir_data_path(dataset: str, beir_cache_dir: str) -> str:
    """Download/unzip the BEIR archive and return the dataset's data folder."""
    from beir import util

    os.makedirs(beir_cache_dir, exist_ok=True)
    url, subdir = beir_url_and_subdir(dataset)
    archive_root = util.download_and_unzip(url, beir_cache_dir)
    return os.path.join(os.path.dirname(archive_root), subdir) \
        if dataset.startswith("cqadupstack-") else archive_root


def _read_qrels(path: str) -> dict:
    """Read a BEIR qrels TSV (`query-id`, `corpus-id`, `score`) into {qid: {pid: rel}}."""
    qrels: dict[str, dict[str, int]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid = str(row["query-id"])
            pid = str(row["corpus-id"])
            qrels.setdefault(qid, {})[pid] = int(float(row["score"]))
    return qrels


def _beir_load_qrels(dataset: str, beir_cache_dir: str | None) -> dict:
    data_path = beir_data_path(dataset, beir_cache_dir or DEFAULT_BEIR_CACHE)
    split = beir_split_for(dataset)
    qrels_path = os.path.join(data_path, "qrels", f"{split}.tsv")
    return _read_qrels(qrels_path)


def _beir_summary_layout(benchmark: str) -> SummaryLayout:
    """Summary table for BEIR-15 / BEIR-18 / BEIR-19.

    13 plain BEIR rows + a collapsed cqadupstack row (one averaged unit over
    its 12 sub-forums), plus msmarco for BEIR-15/19 and the 4 private datasets
    for BEIR-18/19. BEIR-13 is only the base dataset list, not a reported eval.
    """
    base_units = [[d] for d in BEIR_13]
    cq_unit = [list(CQADUP_SUBS)]
    private_units = [[d] for d in PRIVATE_BEIR]

    rows = [SummaryRow(label=d, members=[d]) for d in BEIR_13]
    rows.append(SummaryRow(label="cqadupstack (avg of {n})", members=CQADUP_SUBS,
                           show_if_absent=False))
    if benchmark in ("beir15", "beir19"):
        rows.append(SummaryRow(label="msmarco", members=["msmarco"], show_if_absent=False))
    if benchmark in ("beir18", "beir19"):
        rows.extend(SummaryRow(label=d, members=[d]) for d in PRIVATE_BEIR)

    aggregates = []
    if benchmark in ("beir15", "beir19"):
        aggregates.append(Aggregate(
            label="BEIR-15 avg (of {n})",
            units=base_units + [["msmarco"]] + cq_unit,
        ))
    if benchmark in ("beir18", "beir19"):
        aggregates.append(Aggregate(
            label="BEIR-18 avg (of {n})",
            units=base_units + cq_unit + private_units,
        ))
    if benchmark == "beir19":
        aggregates.append(Aggregate(
            label="BEIR-19 avg (of {n})",
            units=base_units + [["msmarco"]] + cq_unit + private_units,
        ))
    return SummaryLayout(rows=rows, aggregates=aggregates)


BENCHMARKS: dict[str, Benchmark] = {
    name: Benchmark(
        name=name.upper().replace("BEIR", "BEIR-"),
        datasets=list(datasets),
        load_qrels=_beir_load_qrels,
        split_for=beir_split_for,
        summary_layout=_beir_summary_layout(name),
        default_cache_dir=DEFAULT_BEIR_CACHE,
    )
    for name, datasets in (
        ("beir15", BEIR_15),
        ("beir18", BEIR_18),
        ("beir19", BEIR_19),
    )
}


def get_benchmark(name: str) -> Benchmark:
    if name not in BENCHMARKS:
        raise KeyError(f"Unknown benchmark {name!r}. Available: {sorted(BENCHMARKS)}")
    return BENCHMARKS[name]


__all__ = [
    "Benchmark", "BENCHMARKS", "get_benchmark",
    "BEIR_13", "CQADUP_SUBS", "PRIVATE_BEIR", "BEIR_15", "BEIR_18", "BEIR_19",
    "DEFAULT_BEIR_CACHE",
    "beir_url_and_subdir", "beir_split_for", "beir_data_path",
]
