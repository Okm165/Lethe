"""DeBERTa NLI inference server.

Loads DeBERTa-v3-large-mnli-fever-anli-ling-wanli and exposes
bidirectional entailment classification over HTTP.

Endpoints:
    GET  /health          — readiness probe
    POST /classify_batch  — batch (premise, hypothesis) classification

Output per pair: calibrated softmax probabilities
    {entailment, neutral, contradiction} summing to 1.0.
"""

from __future__ import annotations

import os
from http import HTTPStatus
from typing import Any

import torch
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_MODEL_NAME = os.environ.get(
    "NLI_MODEL", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
)
_MAX_LENGTH = int(os.environ.get("NLI_MAX_LENGTH", "512"))
_DEVICE = os.environ.get("NLI_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

_tokenizer: AutoTokenizer | None = None
_model: AutoModelForSequenceClassification | None = None
_label_indices: tuple[int, int, int] = (0, 1, 2)


def _load_model() -> None:
    global _tokenizer, _model, _label_indices  # noqa: PLW0603
    _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
    _model = AutoModelForSequenceClassification.from_pretrained(_MODEL_NAME).to(_DEVICE)
    _model.eval()
    id2label: dict[int, str] = _model.config.id2label  # type: ignore[assignment]
    label_order = {label.lower(): idx for idx, label in id2label.items()}
    _label_indices = (
        label_order.get("entailment", 0),
        label_order.get("neutral", 1),
        label_order.get("contradiction", 2),
    )


async def health(request: Request) -> JSONResponse:
    if _model is None:
        return JSONResponse(
            {"status": "loading", "model": _MODEL_NAME, "device": _DEVICE},
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
        )
    return JSONResponse({"status": "ok", "model": _MODEL_NAME, "device": _DEVICE})


async def classify_batch(request: Request) -> JSONResponse:
    if _model is None or _tokenizer is None:
        return JSONResponse(
            {"error": "model not loaded"}, status_code=HTTPStatus.SERVICE_UNAVAILABLE
        )

    body: dict[str, Any] = await request.json()
    pairs: list[dict[str, str]] = body.get("pairs", [])
    if not pairs:
        return JSONResponse([])

    premises = [p.get("premise", "") for p in pairs]
    hypotheses = [p.get("hypothesis", "") for p in pairs]

    inputs = _tokenizer(
        premises,
        hypotheses,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=_MAX_LENGTH,
    ).to(_DEVICE)

    with torch.no_grad():
        logits = _model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().tolist()

    e_idx, n_idx, c_idx = _label_indices
    results = []
    for row in probs:
        results.append(
            {
                "scores": {
                    "entailment": row[e_idx],
                    "neutral": row[n_idx],
                    "contradiction": row[c_idx],
                },
            }
        )
    return JSONResponse(results)


routes = [
    Route("/health", health, methods=["GET"]),
    Route("/classify_batch", classify_batch, methods=["POST"]),
]


def on_startup() -> None:
    _load_model()


app = Starlette(routes=routes, on_startup=[on_startup])
