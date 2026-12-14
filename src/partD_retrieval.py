"""Shared policy corpus, embeddings and Chroma retrieval."""

import json
import random
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

SEED = 42
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
CHUNK_SIZE = 300
STORE_PATH = Path("chroma_store")
COLLECTION_NAME = "zomato_help_center"


def load_corpus():
    """Read original policies and construct ID-prefixed text."""
    source = json.loads(
        Path("data/help_center.json").read_text(encoding="utf-8")
    )

    assert len(source) == 18
    assert len({d["doc_id"] for d in source}) == 18

    corpus = []

    for document in source:
        doc_id = document["doc_id"]
        text = document["text"]

        assert re.fullmatch(r"ZPOL-[A-Z]{2}-[0-9]{2}", doc_id)
        assert isinstance(text, str) and text.strip()

        corpus.append({
            "doc_id": doc_id,
            "text": text,
            "indexed_text": f"{doc_id}: {text}",
            "category": doc_id.split("-")[1],
        })

    return corpus


def recursive_split(
    text,
    chunk_size=CHUNK_SIZE,
    separators=("\n\n", "\n", " ", ""),
):
    """Recursively split long text, preserving its content."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    if len(text) <= chunk_size:
        return [text]

    separator = separators[0]

    if not separator:
        return [
            text[i:i + chunk_size]
            for i in range(0, len(text), chunk_size)
        ]

    parts = text.split(separator)

    # Keep separators so no original text is lost.
    parts = [
        part + separator if i < len(parts) - 1 else part
        for i, part in enumerate(parts)
    ]

    smaller = []

    for part in parts:
        if len(part) > chunk_size:
            smaller.extend(
                recursive_split(part, chunk_size, separators[1:])
            )
        elif part:
            smaller.append(part)

    chunks = []
    current = ""

    for part in smaller:
        if len(current) + len(part) > chunk_size:
            if current:
                chunks.append(current)
            current = part
        else:
            current += part

    if current:
        chunks.append(current)

    return chunks


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load one shared CPU embedding model per process."""
    import torch
    from sentence_transformers import SentenceTransformer

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        trust_remote_code=False,
    )

    model.eval()

    assert model.get_embedding_dimension() == EMBEDDING_DIM

    return model


def embed_texts(texts):
    """Encode documents and queries using identical settings."""
    assert len(texts) > 0

    model = get_embedding_model()

    vectors = model.encode(
        texts,
        batch_size=1,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    vectors = np.asarray(vectors, dtype=np.float32)

    assert vectors.shape == (len(texts), EMBEDDING_DIM)
    assert np.isfinite(vectors).all()

    norms = np.linalg.norm(vectors, axis=1)

    assert np.allclose(
        norms, 1.0, atol=1e-6, rtol=0
    ), "Embeddings are not unit-normalized"

    return vectors


def persistent_client():
    """Open the local persistent vector database."""
    import chromadb

    return chromadb.PersistentClient(path=str(STORE_PATH))


def open_collection():
    """Open an existing collection without rebuilding it."""
    client = persistent_client()

    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
    )


def build_collection(corpus, vectors):
    """Rebuild only the named project policy collection."""
    assert len(corpus) == len(vectors) == 18
    assert vectors.shape == (18, EMBEDDING_DIM)

    client = persistent_client()

    names = [
        item if isinstance(item, str) else item.name
        for item in client.list_collections()
    ]

    # Replace only our policy collection, not the entire store.
    if COLLECTION_NAME in names:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )

    collection.add(
        ids=[d["doc_id"] for d in corpus],
        documents=[d["indexed_text"] for d in corpus],
        embeddings=vectors.tolist(),
        metadatas=[
            {"category": d["category"]}
            for d in corpus
        ],
    )

    assert collection.count() == len(corpus)

    return collection


def dense_search(question, top_k=10, category=None, collection=None):
    """Search using normalized query embeddings and cosine distance."""
    if top_k < 1:
        raise ValueError("top_k must be positive")

    if collection is None:
        collection = open_collection()

    options = {}
    available = collection.count()

    if category is not None:
        where = {"category": category}
        options["where"] = where

        filtered = collection.get(
            where=where,
            include=["metadatas"],
        )

        available = len(filtered["ids"])

    if available == 0:
        return []

    query_vector = embed_texts([question])

    result = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=min(top_k, available),
        include=["documents", "metadatas", "distances"],
        **options,
    )

    rows = []

    for doc_id, text, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        distance = float(distance)

        rows.append({
            "doc_id": doc_id,
            "indexed_text": text,
            "category": metadata["category"],
            "distance": distance,
            "similarity": 1.0 - distance,
        })

    return sorted(
        rows,
        key=lambda row: (-row["similarity"], row["doc_id"]),
    )
