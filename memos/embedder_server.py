from typing import List, Union, Optional
import argparse

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id",
        default="ai-forever/FRIDA",
        help="HuggingFace/SentenceTransformer model id",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="Model name expected in /v1/embeddings request. Defaults to model-id.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    return parser.parse_args()


args = parse_args()

MODEL_ID = args.model_id
SERVED_MODEL_NAME = args.served_model_name or MODEL_ID

device = args.device
model = SentenceTransformer(MODEL_ID, device=device)

app = FastAPI(title="Embeddings API")


class EmbeddingsRequest(BaseModel):
    model: str
    input: Union[str, List[str]]
    encoding_format: Optional[str] = "float"


class EmbeddingItem(BaseModel):
    object: str
    index: int
    embedding: List[float]


class Usage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingsResponse(BaseModel):
    object: str
    data: List[EmbeddingItem]
    model: str
    usage: Usage


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": SERVED_MODEL_NAME,
        "hf_model_id": MODEL_ID,
        "device": device,
    }


@app.post("/v1/embeddings", response_model=EmbeddingsResponse)
def create_embeddings(req: EmbeddingsRequest):
    if req.model != SERVED_MODEL_NAME:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{req.model}'. Expected '{SERVED_MODEL_NAME}'.",
        )

    texts = req.input if isinstance(req.input, list) else [req.input]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    if isinstance(embeddings, np.ndarray) and embeddings.ndim == 1:
        embeddings = embeddings[None, :]

    data = [
        EmbeddingItem(
            object="embedding",
            index=i,
            embedding=emb.astype(float).tolist(),
        )
        for i, emb in enumerate(embeddings)
    ]

    approx_tokens = sum(len(text.split()) for text in texts)

    return EmbeddingsResponse(
        object="list",
        data=data,
        model=SERVED_MODEL_NAME,
        usage=Usage(
            prompt_tokens=approx_tokens,
            total_tokens=approx_tokens,
        ),
    )


if __name__ == "__main__":
    uvicorn.run(
        "embedder_server:app",
        host=args.host,
        port=args.port,
    )