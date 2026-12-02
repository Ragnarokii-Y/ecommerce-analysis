"""Local inference for the pinned English Model2Vec phrase encoder."""

from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer


MODEL_ID = "minishlab/potion-base-8M"
MODEL_REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
MODEL_DIR = "results/models/semantic_encoder"
DIMENSIONS = 256
MAX_TOKENS = 256
BATCH_SIZE = 1024
ASSET_SHA256 = {
    "model.safetensors": "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
    "tokenizer.json": "e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
}


@lru_cache(maxsize=2)
def load_encoder(model_dir, max_tokens):
    for name, expected in ASSET_SHA256.items():
        path = model_dir / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing encoder file: {path}. Download {MODEL_ID} revision "
                f"{MODEL_REVISION} as described in docs/features.md."
            )
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for semantic encoder file: {path}")

    embeddings = load_file(model_dir / "model.safetensors")["embeddings"]
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=max_tokens, direction="right")
    if embeddings.shape[1] != DIMENSIONS:
        raise ValueError(f"Expected {DIMENSIONS} embedding dimensions")
    unknown_id = tokenizer.token_to_id("[UNK]")
    if unknown_id is None:
        raise ValueError("The encoder tokenizer must define an unknown token")
    return tokenizer, embeddings, unknown_id


def encode_texts(texts, project, settings):
    """Return order-preserving float32 unit vectors, or zero for empty input."""
    metadata = semantic_metadata(project, settings)
    model_dir = (Path(project) / metadata["model_dir"]).resolve()
    tokenizer, embeddings, unknown_id = load_encoder(model_dir, metadata["max_tokens"])
    batch_size = int(settings.get("batch_size", BATCH_SIZE))
    if batch_size < 1:
        raise ValueError("Semantic batch_size must be positive")

    vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        encodings = tokenizer.encode_batch_fast(batch, add_special_tokens=False)
        for row, encoding in enumerate(encodings, start=start):
            token_ids = [index for index in encoding.ids if index != unknown_id]
            if token_ids:
                vectors[row] = embeddings[token_ids].mean(axis=0)
        block = vectors[start : start + len(batch)]
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        np.divide(block, norms, out=block, where=norms > 0)
    return vectors


def semantic_metadata(project, settings):
    """Describe the immutable model and the preprocessing that defines its cache."""
    max_tokens = int(settings.get("max_tokens", MAX_TOKENS))
    if max_tokens < 1:
        raise ValueError("Semantic max_tokens must be positive")
    return {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "model_dir": str(settings.get("model_dir", MODEL_DIR)),
        "sha256": dict(ASSET_SHA256),
        "dimension": DIMENSIONS,
        "max_tokens": max_tokens,
        "token_policy": "keep first tokens, omit added special and unknown tokens",
        "pooling": "mean then L2 normalize",
    }
