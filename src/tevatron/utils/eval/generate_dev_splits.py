import csv
import json
import os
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

    def __post_init__(self):
        if isinstance(self.corpus, dict):
            self.corpus = ValidationDataset(**self.corpus)

        if isinstance(self.queries, dict):
            self.queries = ValidationDataset(**self.queries)


@dataclass
class ValidationSetGeneratorSettings:
    train_dataset: str
    train_dataset_subset_column: str
    random_seed: str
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
        # materialize queries, assume dev split is already done for us
        materialize(
            validation_set.queries.name, str(output_path / "queries.jsonl"), split="dev"
        )

        # copy qrels
        data_path = beir_data_path(validation_set.queries.name, beir_cache_dir)
        split = beir_split_for(validation_set.queries.name, "dev")
        qrels_path = os.path.join(data_path, "qrels", f"{split}.tsv")
        shutil.copy(qrels_path, str(output_path / "qrels.tsv"))

        return train_dataset

    if validation_set.queries.source == "train_dataset":
        ds_subset: Dataset = train_dataset.filter(
            lambda x: x[subset_column] == validation_set.queries.name
        )
        ds_subset_split = ds_subset.train_test_split(
            test_size=0.1,
            shuffle=True,
            seed=seed,  # TODO make a cap on this
        )

        # Remove new dev queries BY CONTENT, filters out query duplicates
        dev_queries = set(ds_subset_split["test"]["query"])
        new_train = train_dataset.filter(
            lambda x: (
                x[subset_column] != validation_set.queries.name
                or x["query"] not in dev_queries
            )
        )

        # We have to find the most appropriate document to assign the qrel here
        dev_set = ds_subset_split["test"]

        if corpus is None:
            if validation_set.corpus is None:
                raise ValueError(
                    "Validation set corpus must be passed for matching passage to corpus document"
                )
            corpus = load_corpus(validation_set.corpus)

        # TODO save queries, but we wait for them to come back in case we want to reassign qrel ids
        queries, qrels = find_matching_passages(
            corpus, dev_set, index_path, validation_set.match_query_doc_id
        )

        # save queries jsonl
        with open(output_path / "queries.jsonl", "w") as f:
            f.writelines([json.dumps(q, ensure_ascii=False) + "\n" for q in queries])

        fieldnames = qrels[0].keys()
        with open(output_path / "qrels.tsv", "w") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            writer.writerows(qrels)

        return new_train

    raise ValueError("Unknown queries dataset source:", validation_set.queries.source)


def load_queries(queries_path: Path) -> list[dict]:
    with open(queries_path) as f:
        return [json.loads(line) for line in f if line.strip()]


def coerce_approximate_settings(settings) -> ApproximateCorpusSettings:
    raw = settings.approximate_corpus_settings
    if isinstance(raw, ApproximateCorpusSettings):
        return raw
    raw = dict(raw)
    return ApproximateCorpusSettings(**raw)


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
            gold_docids = set()
            with open(group_dir / "qrels.tsv", newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    gold_docids.add(str(row["corpus-id"]))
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
