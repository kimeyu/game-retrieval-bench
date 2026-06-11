from __future__ import annotations


def validate_qrels_against_corpus(
    corpus: dict[str, str], qrels: dict[str, dict[str, int]]
) -> None:
    """Hard-fail if any judged doc_id is absent from the corpus.

    A relevance/corpus key mismatch silently mis-scores results (Design Sec 6),
    so it must fail loud at load time rather than corrupt the numbers.
    """
    corpus_ids = set(corpus)
    missing = sorted(
        {doc_id for judged in qrels.values() for doc_id in judged if doc_id not in corpus_ids}
    )
    if missing:
        raise ValueError(
            f"{len(missing)} judged doc_ids are missing from the corpus "
            f"(e.g. {missing[:5]}); refusing to score against a mismatched join."
        )


def load_scifact() -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Load BEIR SciFact (test split) as (corpus, queries, qrels) via ir_datasets.

    Lazy-imports ir_datasets; the dataset downloads on first use and is cached by
    ir_datasets. Doc text is title + abstract. qrels are graded (doc_id -> int).
    """
    import ir_datasets

    dataset = ir_datasets.load("beir/scifact/test")
    corpus = {
        doc.doc_id: (f"{doc.title}. {doc.text}" if doc.title else doc.text)
        for doc in dataset.docs_iter()
    }
    queries = {query.query_id: query.text for query in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qrel in dataset.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)
    validate_qrels_against_corpus(corpus, qrels)
    return corpus, queries, qrels
