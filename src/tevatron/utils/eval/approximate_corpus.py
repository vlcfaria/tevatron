"""
Functions to construct an Asyncval/DPR-like evaluation corpus.

The approximate corpus is built by cascading one or more retrievers (BM25 /
dense): each retriever fills `docs_per_query` new docids per query, skipping
docids already selected for that query by earlier retrievers, deepening the
search until the quota is met or the corpus is exhausted. Qrels positives are
always included. Queries and qrels are produced upstream (see `generate_qrels`);
this module only samples and saves the corpus, keeping the original
`docid`/`title`/`text` so the qrels still resolve.
"""

import glob
import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import bm25s
import torch
import torch.multiprocessing as mp
from datasets import Dataset, DatasetDict

from tevatron.retriever.arguments import (
    DataArguments,
    ModelArguments,
    TrainingArguments,
)
from tevatron.retriever.driver.encode import main as main_encode
from tevatron.retriever.driver.search import (
    get_parser,
    main as main_search,
    pickle_load,
    pickle_save,
)
from tevatron.utils.eval.generate_qrels import join_title_text_batched

logger = logging.getLogger(__name__)


def configure_logging():
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )


@dataclass
class RetrieverSettings:
    name: str
    type: Literal["bm25", "dense"]
    docs_per_query: int = 100
    model: str | None = None
    model_args: dict = field(default_factory=dict)
    data_args: dict = field(default_factory=dict)
    train_args: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.name:
            raise ValueError("retriever requires a `name`")
        if self.type not in ("bm25", "dense"):
            raise ValueError(f"Unknown retriever type: {self.type!r}")
        if self.type == "dense" and not self.model:
            raise ValueError("dense retriever requires a `model`")


@dataclass
class ApproximateCorpusSettings:
    retrievers: list[RetrieverSettings]

    def __post_init__(self):
        self.retrievers = [
            r if isinstance(r, RetrieverSettings) else RetrieverSettings(**r)
            for r in self.retrievers
        ]
        names = [r.name for r in self.retrievers]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate retriever names: {names}")


@dataclass
class DatasetInfo:
    encode_corpus_name: str
    encode_corpus_config: str | None = None
    query_name: str | None = None
    query_config: str | None = None


class DatasetOutput:
    def __init__(self, dataset: DatasetInfo, output_dir: str, retriever_name: str):
        dataset_stem = dataset.encode_corpus_name.split("/")[-1]
        self.config_dir = Path(
            output_dir,
            dataset_stem,
            dataset.encode_corpus_config or "default",
            retriever_name,
        )
        self.dataset = dataset

        os.makedirs(self.config_dir, exist_ok=True)

    def get_corpus_file_name(self, rank) -> Path:
        return self.config_dir / f"corpus-{rank}.pkl"

    def get_passage_reps(self) -> Path:
        return self.config_dir / "corpus-*.pkl"

    def get_corpus_data_args(
        self, data_args: DataArguments, rank: int, num_shards: int
    ) -> DataArguments:
        return replace(
            data_args,
            dataset_name=self.dataset.encode_corpus_name,
            dataset_config=self.dataset.encode_corpus_config,
            dataset_number_of_shards=num_shards,
            dataset_shard_index=rank,
            encode_output_path=self.get_corpus_file_name(rank),
            encode_is_query=False,
        )

    def get_query_file_name(self) -> Path:
        return self.config_dir / "query.pkl"

    def get_query_data_args(self, data_args: DataArguments) -> DataArguments:
        return replace(
            data_args,
            dataset_name=self.dataset.query_name,
            dataset_config=self.dataset.query_config,
            dataset_split="test",
            dataset_number_of_shards=1,
            encode_output_path=self.get_query_file_name(),
            encode_is_query=True,
        )


def encode_worker(
    rank: int,
    num_shards: int,
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: TrainingArguments,
    output: DatasetOutput,
    is_query: bool,
):
    """Encode the given corpus shard with a single gpu"""

    configure_logging()
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    logger.info("[Process %d] Initialized on device: %s", rank, device)

    data_args = (
        output.get_query_data_args(data_args)
        if is_query
        else output.get_corpus_data_args(data_args, rank, num_shards)
    )

    if os.path.exists(data_args.encode_output_path):
        logger.info(
            "Skipping encoding %s: File already exists.",
            data_args.encode_output_path,
        )
        return

    logger.info("%s", data_args)

    main_encode(model_args, data_args, training_args, device=device)


def encode_dataset(
    model_args: ModelArguments,
    data_args: DataArguments,
    training_args: TrainingArguments,
    output: DatasetOutput,
    encode_corpus: bool = True,
):
    """Encode a corpus dataset and a query dataset.

    Splits encoding and shards the corpus dataset among `torch.cuda.device_count()` workers.
    """
    num_proc = torch.cuda.device_count()

    if encode_corpus:
        logger.info("Encoding Corpus")
        mp.spawn(
            fn=encode_worker,
            args=(num_proc, model_args, data_args, training_args, output, False),
            nprocs=num_proc,
            join=True,
        )

    logger.info("Encoding Queries")
    mp.spawn(
        fn=encode_worker,
        args=(1, model_args, data_args, training_args, output, True),
        nprocs=1,
        join=True,
    )


def prepare_bm25(
    corpus: Dataset,
    queries: list[dict],
    index_path: Path,
):
    """Load/build the BM25 index and tokenize queries once.

    Reuses the index built by `generate_qrels` when present.
    """
    corpus_normalized = corpus.map(join_title_text_batched, batched=True)
    texts = corpus_normalized["text_combined"]
    docids = corpus["docid"]

    if os.path.isdir(index_path):
        retriever = bm25s.BM25.load(index_path)
    else:
        corpus_toks = bm25s.tokenize(texts, stopwords=False)
        retriever = bm25s.BM25()
        retriever.index(corpus_toks)
        retriever.save(index_path)

    query_toks = bm25s.tokenize(
        [q["query"] for q in queries], stopwords=False, return_ids=False
    )
    return retriever, docids, query_toks


INITIAL_DEPTH_MULTIPLIER = 2


def bm25_retrieve_rankings(
    retriever, docids, query_toks, query_indices: list[int], depth: int
) -> list[list[str]]:
    """Per-query ranked docids (score > 0) for the given query indices."""
    k = min(depth, len(docids))
    toks = [query_toks[i] for i in query_indices]
    cand_ids, cand_scores = retriever.retrieve(toks, k=k, n_threads=-1)
    return [
        [str(docids[int(i)]) for i, score in zip(row_ids, row_scores) if score > 0]
        for row_ids, row_scores in zip(cand_ids, cand_scores)
    ]


def prepare_dense(
    corpus_name: str,
    corpus_config: str | None,
    queries: list[dict],
    retriever: RetrieverSettings,
    cache_dir: Path,
):
    """Encode queries/corpus once (reusing existing reps when present)."""
    queries_path = cache_dir / "queries"
    if not queries_path.exists():
        DatasetDict({"test": Dataset.from_list(queries)}).save_to_disk(queries_path)

    info = DatasetInfo(
        encode_corpus_name=corpus_name,
        encode_corpus_config=corpus_config,
        query_name=str(queries_path),
    )
    output = DatasetOutput(info, str(cache_dir), retriever_name=retriever.name)

    model_args = ModelArguments(
        model_name_or_path=retriever.model, **retriever.model_args
    )
    data_args = DataArguments(**retriever.data_args)
    training_args = TrainingArguments(**retriever.train_args)

    have_corpus = bool(glob.glob(str(output.get_passage_reps())))
    if have_corpus and output.get_query_file_name().exists():
        logger.info("Reusing encoded reps in %s", output.config_dir)
    else:
        encode_dataset(
            model_args,
            data_args,
            training_args,
            output,
            encode_corpus=not have_corpus,
        )

    q_reps, _ = pickle_load(output.get_query_file_name())
    return output, q_reps


def dense_retrieve_rankings(
    output: DatasetOutput, q_reps, query_indices: list[int], depth: int
) -> list[list[str]]:
    """Per-query ranked docids for the given query indices, via the search driver."""
    query_file = output.config_dir / f"query-{depth}.pkl"
    rank_file = output.config_dir / f"rank-{depth}.pkl"
    pickle_save((q_reps[query_indices], list(query_indices)), str(query_file))

    search_args = get_parser(False).parse_args([])
    search_args.passage_reps = str(output.get_passage_reps())
    search_args.query_reps = str(query_file)
    search_args.save_ranking_to = str(rank_file)
    search_args.depth = depth
    search_args.shard_search = True
    search_args.quiet = True
    main_search(search_args)

    _, docs = pickle_load(rank_file)
    return [[str(d) for d in row] for row in docs]


def build_approximate_corpus(
    corpus: Dataset,
    queries: list[dict],
    settings: ApproximateCorpusSettings,
    index_path: Path,
    embeddings_cache_path: Path,
    corpus_name: str,
    corpus_config: str | None = None,
    name: str = "default",
    gold_docids: set[str] | None = None,
) -> Dataset:
    """Sample a corpus proxy: cascade `docs_per_query` new docs per query/retriever.

    `gold_docids` are always injected into the corpus. We utilize a cascading setup
    where each retriever contributes exact `k` new documents to the proxy corpus.
    Only queries still short of `k` are searched when the depth grows.
    """
    n_docs = len(corpus)
    n_queries = len(queries)
    cache_dir = Path(embeddings_cache_path)

    docids: set[str] = {str(d) for d in (gold_docids or ())}
    if n_docs == 0 or n_queries == 0:
        return corpus.filter(
            lambda x: str(x["docid"]) in docids, load_from_cache_file=False
        )

    selected = [set() for _ in range(n_queries)]

    bm25_state = None
    for index, retriever in enumerate(settings.retrievers):
        k = retriever.docs_per_query
        added = [0] * n_queries
        depth = min(max(k * INITIAL_DEPTH_MULTIPLIER, 1), n_docs)
        dense_state = None
        logger.info(
            "[%s] retrieving %d docs/query with %s (order %d)",
            name,
            k,
            retriever.type,
            index,
        )

        while True:
            pending = [qi for qi in range(n_queries) if added[qi] < k]
            if not pending:
                break

            if retriever.type == "bm25":
                if bm25_state is None:
                    bm25_state = prepare_bm25(corpus, queries, index_path)
                rankings = bm25_retrieve_rankings(*bm25_state, pending, depth)
            else:
                if dense_state is None:
                    dense_state = prepare_dense(
                        corpus_name,
                        corpus_config,
                        queries,
                        retriever,
                        cache_dir,
                    )
                rankings = dense_retrieve_rankings(*dense_state, pending, depth)

            for qi, ranking in zip(pending, rankings):
                if added[qi] >= k:
                    continue
                for docid in ranking:
                    if docid in selected[qi]:
                        continue
                    selected[qi].add(docid)
                    docids.add(docid)
                    added[qi] += 1
                    if added[qi] >= k:
                        break

            if all(count >= k for count in added) or depth >= n_docs:
                break
            depth = min(n_docs, depth * 2)

        short = sum(1 for count in added if count < k)
        if short:
            logger.warning(
                "[%s] %s filled %d/%d queries (shortfall on %d)",
                name,
                retriever.type,
                n_queries - short,
                n_queries,
                short,
            )

    sampled = corpus.filter(
        lambda x: str(x["docid"]) in docids, load_from_cache_file=False
    )
    logger.info("[%s] sampled %d/%d corpus docs", name, len(sampled), len(corpus))
    return sampled
