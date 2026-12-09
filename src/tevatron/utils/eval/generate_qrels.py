"""
Helper functions to associate each train positive document with a real corpus document.
Utilizes exact matching -> BM25 retrieval + fastfuzz for identifying duplicates.
"""

import os
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import bm25s
from datasets import Dataset
from rapidfuzz import fuzz


def normalize_text(s: str):
    norm = unicodedata.normalize("NFKC", s.lower()).strip()
    return norm


def join_title_text(obj) -> str:
    t, txt = obj["title"], obj["text"]

    return (
        f"{t} {txt}"
        if t and txt
        else txt or t  # Covers both title and txt, only txt, only title
    )


def join_title_text_batched(batch):
    return {
        "text_combined": [
            normalize_text(join_title_text({"title": t, "text": txt}))
            for t, txt in zip(batch["title"], batch["text"])
        ],
    }


def exact_match_passages(
    corpus_passages: list[str],
    corpus_ids: list,
    positive_passages: list[str],
):
    matched = []
    unmatched = []
    corpus_set = {x: id for id, x in zip(corpus_ids, corpus_passages)}

    for p in positive_passages:
        if p in corpus_set:
            matched.append((p, corpus_set[p]))
            continue
        unmatched.append(p)

    return matched, unmatched


@dataclass
class FuzzyMatchSettings:
    top_k: int = 10
    bm25_b: float = 0.1
    min_match_score: float = 50.0
    min_ambiguous_score: float = 50.0
    min_margin: float = 10.0


def fuzzy_match_passages(
    val_passages,
    corpus_passages,
    corpus_ids,
    index_path,
    settings: FuzzyMatchSettings | None = None,
):
    if settings is None:
        settings = FuzzyMatchSettings()

    # Tokenize validation passages
    val_toks = bm25s.tokenize(val_passages, stopwords=False, return_ids=False)

    # Tokenize + index BM25 (if needed)
    if os.path.isdir(index_path):
        print("loading from saved index")
        retriever = bm25s.BM25.load(index_path, b=settings.bm25_b)
    else:
        corpus_toks = bm25s.tokenize(corpus_passages, stopwords=False)
        retriever = bm25s.BM25(b=settings.bm25_b)
        retriever.index(corpus_toks)
        retriever.save(index_path)

    k = min(settings.top_k, len(corpus_passages))
    cand_ids, cand_scores = retriever.retrieve(val_toks, k=k, n_threads=-1)

    # fuzzy match per token on retrieved passages
    matched, ambiguous, unmatched = [], [], []
    for idx, (p, p_toks) in enumerate(zip(val_passages, val_toks)):
        if cand_scores[idx, 0] == 0:
            unmatched.append(p)
            continue

        # Retokenize corpus candidates for scoring
        cand_toks = bm25s.tokenize(
            [corpus_passages[i] for i in cand_ids[idx]],
            return_ids=False,
            stopwords=False,
            show_progress=False,
        )

        # Apply fuzzy searching to top-k
        scored = sorted(
            (
                (fuzz.partial_ratio(p_toks, c_toks), float(bm_s), int(bid))
                for bid, bm_s, c_toks in zip(cand_ids[idx], cand_scores[idx], cand_toks)
                if bm_s > 0
            ),
            key=lambda x: (x[0], x[1], -x[2]),
            reverse=True,
        )

        # Find out best score, and if it's ambiguous
        best_score, _, best_bid = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0

        if (
            best_score >= settings.min_match_score
            and (best_score - second_score) >= settings.min_margin
        ):
            matched.append((p, corpus_ids[best_bid]))
        elif best_score < settings.min_ambiguous_score:
            unmatched.append(p)
        else:
            ambiguous.append((p, scored[:2]))

    return matched, ambiguous, unmatched


def cascade_match_passages(
    passages: list[str],
    corpus_passages: list[str],
    corpus_ids: list[str],
    index_path: Path,
):
    exact_matched, exact_unmatched = exact_match_passages(
        corpus_passages,
        corpus_ids,
        passages,
    )

    # Run fuzzy matching on remaining
    fuzzy_matched, fuzzy_ambiguous, fuzzy_unmatched = [], [], []
    if exact_unmatched:
        fuzzy_matched, fuzzy_ambiguous, fuzzy_unmatched = fuzzy_match_passages(
            exact_unmatched,
            corpus_passages,
            corpus_ids,
            index_path,
        )

    matched_passages = exact_matched + fuzzy_matched

    print(f"Matched {len(matched_passages)}/{len(passages)}")
    print(f"Total ambiguous: {len(fuzzy_ambiguous)}")
    print(f"Total unmatched: {len(fuzzy_unmatched)}")

    return matched_passages


def find_matching_passages(
    corpus: Dataset, train: Dataset, index_path: Path, match_query_doc_id=False
):
    """Matches positive document -> actual corpus document. Assumes corpus and trains are Tevatron-format corpus and training datasets."""

    corpus_normalized = corpus.map(join_title_text_batched, batched=True)

    unique_passage_to_queries = defaultdict(list)
    for q_idx, row in enumerate(train):
        pos_passages_normalized = [
            normalize_text(join_title_text(p)) for p in row["positive_passages"]
        ]

        for normalized_passage in pos_passages_normalized:
            unique_passage_to_queries[normalized_passage].append(q_idx)

    matched_passages = cascade_match_passages(
        list(unique_passage_to_queries.keys()),
        corpus_normalized["text_combined"],
        corpus_normalized["docid"],
        index_path,
    )

    # add option to match query and doc id - relevant for arguana, etc

    # Record all queries which had at least one matching document
    matched_queries = set(
        chain.from_iterable(
            [unique_passage_to_queries[passage] for passage, _ in matched_passages]
        )
    )

    # Also match queries => docids
    if match_query_doc_id:
        normalized_queries = [normalize_text(q) for q in train["query"]]

        matched_query_docids = cascade_match_passages(
            normalized_queries,
            corpus_normalized["text_combined"],
            corpus_normalized["docid"],
            index_path,
        )

        query_docid_map = {q: bid for q, bid in matched_query_docids}

    queries = {}
    qrels = {}
    for p, corpus_id in matched_passages:
        for q_idx in unique_passage_to_queries[p]:
            if match_query_doc_id:
                normalized_query = normalized_queries[q_idx]
                if normalized_query not in query_docid_map:
                    continue
                query_id = query_docid_map[normalized_query]
                if corpus_id == query_id:  # query doesnt map to itself
                    continue
            else:
                query_id = train[q_idx]["query_id"]

            queries[query_id] = {
                "query_id": query_id,
                "query": train[q_idx]["query"],
            }
            qrels[(query_id, corpus_id)] = {
                "query-id": query_id,
                "corpus-id": corpus_id,
                "score": 1,
            }

    queries = list(queries.values())
    qrels = sorted(qrels.values(), key=lambda x: x["query-id"])

    print(len(unique_passage_to_queries))
    print(len(matched_queries))

    return queries, qrels
