"""D2: build and verify the persistent policy retrieval index."""

from pathlib import Path

import numpy as np

from src.partD_retrieval import (
    MODEL_NAME,
    EMBEDDING_DIM,
    CHUNK_SIZE,
    STORE_PATH,
    COLLECTION_NAME,
    load_corpus,
    recursive_split,
    embed_texts,
    build_collection,
    dense_search,
)

REPORT = Path("reports/partD_support_assistant.md")
START = "<!-- BEGIN D2 -->"
END = "<!-- END D2 -->"


def update_report(section):
    """Preserve D1 and replace only D2 when rerunning."""
    previous = REPORT.read_text(encoding="utf-8")

    d1_start = "<!-- BEGIN D1 -->"
    d1_end = "<!-- END D1 -->"

    assert previous.count(d1_start) == 1
    assert previous.count(d1_end) == 1

    d1_before = previous.split(d1_start, 1)[1].split(d1_end, 1)[0]

    block = START + "\n" + section.strip() + "\n" + END

    if START in previous or END in previous:
        assert previous.count(START) == 1
        assert previous.count(END) == 1

        first, remainder = previous.split(START, 1)
        _, last = remainder.split(END, 1)

        content = first + block + last
    else:
        content = previous.rstrip() + "\n\n" + block + "\n"

    d1_after = content.split(d1_start, 1)[1].split(d1_end, 1)[0]

    assert d1_before == d1_after

    REPORT.write_text(
        content, encoding="utf-8", newline="\n"
    )

    print("Existing D1 report content preserved: PASS")


def main():
    corpus = load_corpus()

    ids = [d["doc_id"] for d in corpus]
    raw = [d["text"] for d in corpus]
    indexed = [d["indexed_text"] for d in corpus]

    raw_max = max(map(len, raw))
    indexed_max = max(map(len, indexed))

    raw_chunks = [
        recursive_split(text, CHUNK_SIZE)
        for text in raw
    ]

    indexed_chunks = [
        recursive_split(text, CHUNK_SIZE)
        for text in indexed
    ]

    assert all(
        chunks == [text]
        for chunks, text in zip(raw_chunks, raw)
    )

    assert all(
        chunks == [text]
        for chunks, text in zip(indexed_chunks, indexed)
    )

    # Test the recursive splitter on a longer synthetic string.
    long_text = "Refund policy details. " * 50
    long_chunks = recursive_split(long_text, CHUNK_SIZE)

    assert len(long_chunks) > 1
    assert max(map(len, long_chunks)) <= CHUNK_SIZE
    assert "".join(long_chunks) == long_text

    raw_count = sum(map(len, raw_chunks))
    indexed_count = sum(map(len, indexed_chunks))

    print("Corpus documents:", len(corpus))
    print("Maximum raw text length:", raw_max)
    print("Maximum indexed text length:", indexed_max)
    print("Chunk size:", CHUNK_SIZE)
    print("Raw chunks:", raw_count)
    print("Indexed chunks:", indexed_count)
    print("Recursive chunking checks: PASS")

    print("Loading MiniLM and encoding policies...", flush=True)

    vectors = embed_texts(indexed)
    norms = np.linalg.norm(vectors, axis=1)
    max_error = float(np.max(np.abs(norms - 1.0)))

    print("Embedding model:", MODEL_NAME)
    print("Embedding shape:", vectors.shape)
    print("Minimum vector norm:", float(norms.min()))
    print("Maximum vector norm:", float(norms.max()))
    print("Maximum norm error:", max_error)
    print("Embedding assertions: PASS")

    collection = build_collection(corpus, vectors)

    stored = collection.get(
        include=["documents", "metadatas", "embeddings"],
    )

    assert len(stored["ids"]) == 18
    assert set(stored["ids"]) == set(ids)

    by_id = {d["doc_id"]: d for d in corpus}
    vector_by_id = dict(zip(ids, vectors))

    stored_vectors = np.asarray(stored["embeddings"])

    assert stored_vectors.shape == (18, EMBEDDING_DIM)

    assert np.allclose(
        np.linalg.norm(stored_vectors, axis=1),
        1.0,
        atol=1e-6,
        rtol=0,
    )

    for i, doc_id in enumerate(stored["ids"]):
        assert (
            stored["documents"][i]
            == by_id[doc_id]["indexed_text"]
        )

        assert stored["metadatas"][i] == {
            "category": by_id[doc_id]["category"]
        }

        assert np.allclose(
            stored_vectors[i],
            vector_by_id[doc_id],
            atol=1e-6,
            rtol=0,
        )

    print("Collection name:", COLLECTION_NAME)
    print("Collection count:", collection.count())
    print("Stored documents, metadata and embeddings: PASS")

    question = "How do I get a refund for missing items?"

    results = dense_search(
        question,
        top_k=3,
        category="RF",
        collection=collection,
    )

    expected_ids = {
        d["doc_id"] for d in corpus
        if d["category"] == "RF"
    }

    assert len(results) == 3
    assert {r["doc_id"] for r in results} == expected_ids
    assert all(r["category"] == "RF" for r in results)

    # Independently confirm Chroma cosine distances.
    qvec = embed_texts([question])[0]
    errors = []

    for row in results:
        expected_similarity = float(
            np.dot(qvec, vector_by_id[row["doc_id"]])
        )

        errors.append(
            abs(row["similarity"] - expected_similarity)
        )

    max_cosine_error = max(errors)
    assert max_cosine_error <= 1e-6

    table = [
        "| Rank | Document ID | Category | Cosine distance | Similarity | Indexed text |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for rank, row in enumerate(results, 1):
        table.append(
            f"| {rank} | {row['doc_id']} | {row['category']} | "
            f"{row['distance']:.8f} | {row['similarity']:.8f} | "
            f"{row['indexed_text']} |"
        )

    print("\nMetadata-filtered query:", question)
    print('Filter: {"category": "RF"}')
    print("\n".join(table))
    print("Maximum cosine agreement error:", max_cosine_error)
    print("Metadata filter and cosine agreement: PASS")

    section = "\n".join([
        "## D2 - Retrieval index",
        "",
        f"Embedding model: `{MODEL_NAME}`.",
        "",
        "Actual sentence-transformer embeddings are used on CPU; "
        "no TF-IDF fallback is used.",
        "",
        "| Check | Actual result |",
        "| --- | --- |",
        f"| Corpus documents | {len(corpus)} |",
        f"| Maximum policy text length | {raw_max} characters |",
        f"| Maximum indexed string length | {indexed_max} characters |",
        f"| Recursive splitter chunk size | {CHUNK_SIZE} |",
        f"| Raw text chunks | {raw_count} |",
        f"| Indexed text chunks | {indexed_count} |",
        f"| Embedding dimension | {EMBEDDING_DIM} |",
        f"| Embedding matrix shape | {vectors.shape} |",
        f"| Minimum vector norm | {float(norms.min()):.9f} |",
        f"| Maximum vector norm | {float(norms.max()):.9f} |",
        f"| Maximum norm error | {max_error:.9e} |",
        f"| Normalization tolerance | 1e-6 |",
        f"| Chroma collection count | {collection.count()} |",
        "| Distance metric | Cosine |",
        "",
        "### Chunking justification",
        "",
        f"The longest raw text is {raw_max} characters and the "
        f"longest ID-prefixed text is {indexed_max} characters. "
        f"Both are shorter than the {CHUNK_SIZE}-character limit. "
        "The recursive splitter leaves each policy unchanged as "
        "one chunk. Further splitting would separate related "
        "conditions and outcomes within these self-contained policies.",
        "",
        "### Index configuration",
        "",
        'Every document is indexed as "<doc_id>: <text>". '
        "Policy identifiers are included because customers can "
        "search using those identifiers.",
        "",
        "The same embedding model and normalization settings "
        "are used for documents and queries.",
        "",
        f"Persistent store: `{STORE_PATH}`.",
        "",
        f"Collection: `{COLLECTION_NAME}`.",
        "",
        'Configuration: `{"hnsw": {"space": "cosine"}}`.',
        "",
        'Metadata: `{"category": <two-letter policy category>}`.',
        "",
        "Cosine similarity is calculated as 1 minus the "
        "distance returned by ChromaDB.",
        "",
        "### Metadata-filtered retrieval",
        "",
        f"Question: {question}",
        "",
        'Filter: `{"category": "RF"}`.',
        "",
        *table,
        "",
        f"Maximum absolute difference between Chroma similarity "
        f"and independent vector dot products: {max_cosine_error:.9e}.",
        "",
        "All returned documents belong to the requested category. "
        "Document IDs, indexed texts, stored embeddings and "
        "metadata were verified after insertion.",
        "",
        "### Reproduction",
        "",
        "`python -m scripts.partD_build_index`",
        "",
        "The script rebuilds the named collection from the "
        "original help-centre corpus. The persistent database "
        "directory is excluded from Git.",
        "",
    ])

    update_report(section)

    print("D2 index and retrieval assertions: PASS")
    print("Report saved:", REPORT)


if __name__ == "__main__":
    main()
