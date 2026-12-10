import csv
import json
import os
import random
import shutil
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from datasets import Dataset, load_dataset
from transformers import HfArgumentParser

from tevatron.eval.benchmarks import DEFAULT_BEIR_CACHE, beir_data_path, beir_split_for
from tevatron.utils.eval.approximate_corpus import (
    ApproximateCorpusSettings,
    build_approximate_corpus,
)
from tevatron.utils.eval.generate_qrels import find_matching_passages
from tevatron.utils.prepare_queries import materialize


@dataclass
class ValidationDataset:
    name: str
    source: Literal["beir", "train_dataset", "hf"]
    config: str | None = None
    split: str = "train"


@dataclass
class ValidationSet:
    name: str
    tag: str
    queries: ValidationDataset
    corpus: ValidationDataset
    match_query_doc_id: bool = False
    exact_corpus: bool = True
    split_portion: float = 0.1
    max_queries: int | None = None

    def __post_init__(self):
        if isinstance(self.corpus, dict):
            self.corpus = ValidationDataset(**self.corpus)

        if isinstance(self.queries, dict):
            self.queries = ValidationDataset(**self.queries)

        if not 0 < self.split_portion <= 1.0:
            raise ValueError(
                f"split_portion must be in (0, 1], got {self.split_portion}"
            )
        if self.max_queries is not None and self.max_queries <= 0:
            raise ValueError(f"max_queries must be positive, got {self.max_queries}")


@dataclass
class ValidationSetGeneratorSettings:
    train_dataset: str
    train_dataset_subset_column: str
    random_seed: int
    output_dir: str
    cache_dir: str
    validation_sets: list[
        dict
    ]  # Should be ValidationSet, HfArgumentParser doesn't support nested stuff
    approximate_corpus_settings: ApproximateCorpusSettings


def parse_args():
    p = ArgumentParser()
    p.add_argument("settings_path", type=str, help=".json for the settings file")

    return p.parse_args()


def load_corpus(corpus_set: ValidationDataset) -> Dataset:
    if corpus_set.source == "hf":
        return load_dataset(corpus_set.name, corpus_set.config)["train"]

    raise ValueError(f"Source not known: {corpus_set.source}")


QRELS_FIELDS = ["query-id", "corpus-id", "score"]


def load_queries(queries_path: Path) -> list[dict]:
    with open(queries_path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_queries(queries_path: Path, queries: list[dict]):
    with open(queries_path, "w") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in queries)


def read_qrels(qrels_path: Path) -> list[dict]:
    with open(qrels_path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_qrels(qrels_path: Path, qrels: list[dict]):
    with open(qrels_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=QRELS_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(qrels)


def cap_queries(queries: list[dict], max_queries: int | None, seed) -> list[dict]:
    if max_queries is None or len(queries) <= max_queries:
        return queries
    random.Random(seed).shuffle(queries)
    return queries[:max_queries]


def prepare_beir_queries(
    validation_set: ValidationSet,
    output_path: Path,
    seed,
    beir_cache_dir: str,
):
    """Materialize a BEIR dev split, optionally capping the queries and qrels."""
    materialize(
        validation_set.queries.name, str(output_path / "queries.jsonl"), split="dev"
    )

    data_path = beir_data_path(validation_set.queries.name, beir_cache_dir)
    split = beir_split_for(validation_set.queries.name, "dev")
    shutil.copy(
        os.path.join(data_path, "qrels", f"{split}.tsv"),
        str(output_path / "qrels.tsv"),
    )

    queries = load_queries(output_path / "queries.jsonl")
    capped = cap_queries(queries, validation_set.max_queries, seed)
    if len(capped) == len(queries):
        return

    keep = {str(q["query_id"]) for q in capped}
    write_queries(output_path / "queries.jsonl", capped)
    write_qrels(
        output_path / "qrels.tsv",
        [row for row in read_qrels(output_path / "qrels.tsv") if row["query-id"] in keep],
    )


def prepare_train_queries(
    train_dataset: Dataset,
    validation_set: ValidationSet,
    output_path: Path,
    index_path: Path,
    corpus: Dataset,
    subset_column,
    seed,
) -> Dataset:
    """Split held-out dev queries out of train, match qrels, return the new train."""
    ds_subset: Dataset = train_dataset.filter(
        lambda x: x[subset_column] == validation_set.queries.name
    )

    if validation_set.split_portion >= 1.0:
        dev_set = ds_subset
    else:
        dev_set = ds_subset.train_test_split(
            test_size=validation_set.split_portion,
            shuffle=True,
            seed=seed,
        )["test"]

    if validation_set.max_queries is not None and validation_set.max_queries < len(dev_set):
        dev_set = dev_set.shuffle(seed=seed).select(
            range(validation_set.max_queries)
        )

    dev_queries = set(dev_set["query"])
    new_train = train_dataset.filter(
        lambda x: (
            x[subset_column] != validation_set.queries.name
            or x["query"] not in dev_queries
        )
    )

    queries, qrels = find_matching_passages(
        corpus, dev_set, index_path, validation_set.match_query_doc_id
    )
    write_queries(output_path / "queries.jsonl", queries)
    write_qrels(output_path / "qrels.tsv", qrels)
    return new_train


def prepare_queries_qrels(
    train_dataset: Dataset,
    validation_set: ValidationSet,
    output_path: Path,
    index_path: Path,
    corpus: Dataset | None = None,
    subset_column=None,
    seed=None,
    beir_cache_dir: str = DEFAULT_BEIR_CACHE,
) -> Dataset:
    os.makedirs(output_path, exist_ok=True)

    if validation_set.queries.source == "beir":
        prepare_beir_queries(validation_set, output_path, seed, beir_cache_dir)
        return train_dataset

    if validation_set.queries.source == "train_dataset":
        if corpus is None:
            corpus = load_corpus(validation_set.corpus)
        return prepare_train_queries(
            train_dataset,
            validation_set,
            output_path,
            index_path,
            corpus,
            subset_column,
            seed,
        )

    raise ValueError("Unknown queries dataset source:", validation_set.queries.source)


def coerce_approximate_settings(settings) -> ApproximateCorpusSettings:
    raw = settings.approximate_corpus_settings
    if isinstance(raw, ApproximateCorpusSettings):
        return raw
    return ApproximateCorpusSettings(**dict(raw))


if __name__ == "__main__":
    hf_parser = HfArgumentParser(ValidationSetGeneratorSettings)
    args = parse_args()
    settings: ValidationSetGeneratorSettings = hf_parser.parse_json_file(
        json_file=args.settings_path
    )[0]

    train_dataset = load_dataset(settings.train_dataset)["train"]
    output_path = Path(settings.output_dir)
    cache_path = Path(settings.cache_dir)

    for validation_set in settings.validation_sets:
        validation_set = ValidationSet(**validation_set)
        group_dir = output_path / validation_set.name

        index_path = cache_path / "bm25index" / validation_set.name
        corpus = load_corpus(validation_set.corpus)
        train_dataset = prepare_queries_qrels(
            train_dataset,
            validation_set,
            group_dir,
            index_path,
            corpus=corpus,
            subset_column=settings.train_dataset_subset_column,
            seed=settings.random_seed,
        )

        if not validation_set.exact_corpus:
            queries = load_queries(group_dir / "queries.jsonl")
            gold_docids = {
                str(row["corpus-id"]) for row in read_qrels(group_dir / "qrels.tsv")
            }
            corpus = build_approximate_corpus(
                corpus,
                queries,
                coerce_approximate_settings(settings),
                index_path,
                embeddings_cache_path=cache_path / "corpus" / validation_set.name,
                corpus_name=validation_set.corpus.name,
                corpus_config=validation_set.corpus.config,
                name=validation_set.name,
                gold_docids=gold_docids,
            )

        corpus_jsonl = group_dir / "corpus.jsonl"
        if corpus_jsonl.exists():
            corpus_jsonl.unlink()
        corpus.to_json(str(corpus_jsonl), lines=True)

    train_out = output_path / "train"
    if train_out.exists():
        shutil.rmtree(train_out)
    train_dataset.save_to_disk(str(train_out))
