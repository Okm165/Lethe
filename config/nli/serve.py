"""DeBERTa NLI inference server.

Loads DeBERTa-v3-large-mnli-fever-anli-ling-wanli and exposes
bidirectional entailment classification over HTTP.

Endpoints:
    GET  /health          — readiness probe
    POST /classify_batch  — batch (premise, hypothesis) classification

Output per pair: calibrated softmax probabilities
    {entailment, neutral, contradiction} summing to 1.0.

Model is loaded at module level (before uvicorn starts its async event
loop) because ROCm/HIP GPU memory transfers hang inside async contexts.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

import torch
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

if TYPE_CHECKING:
    from starlette.requests import Request

_MODEL_NAME = os.environ.get(
    "NLI_MODEL", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
)
_MAX_LENGTH = int(os.environ.get("NLI_MAX_LENGTH", "512"))
_DEVICE = os.environ.get("NLI_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
_log = logging.getLogger("nli.serve")


def _load_model() -> tuple[
    AutoTokenizer, AutoModelForSequenceClassification, tuple[int, int, int]
]:
    """Load model and tokenizer. Must run outside async event loop."""
    _log.info("NLI_LOAD: model=%s device=%s", _MODEL_NAME, _DEVICE)

    actual_device = _DEVICE
    if _DEVICE == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "NLI_DEVICE=cuda but torch.cuda.is_available()=False. "
                "Check ROCm/HIP installation, GPU device mounts, and group permissions."
            )
        _log.info(
            "NLI_GPU: hip=%s device_count=%d device_name=%s",
            getattr(torch.version, "hip", None),
            torch.cuda.device_count(),
            torch.cuda.get_device_name(0),
        )

    tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
    _log.info("NLI_STEP: loading model weights...")
    if actual_device == "cuda":
        quant_cfg = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            _MODEL_NAME, quantization_config=quant_cfg, device_map={"": 0}
        )
        _log.info("NLI_STEP: on GPU (int8), free=%.0fMB", torch.cuda.mem_get_info()[0] / 1e6)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            _MODEL_NAME, torch_dtype=torch.float16
        )
    model.eval()

    if actual_device == "cuda":
        on_gpu = next(model.parameters()).is_cuda
        is_int8 = getattr(model, "is_loaded_in_8bit", False) or getattr(
            model, "is_quantized", False
        )
        if not on_gpu:
            raise RuntimeError("NLI model not on GPU after loading with device_map={'': 0}")
        if not is_int8:
            raise RuntimeError(
                "NLI_INT8_FAIL: model loaded but int8 quantization NOT active. "
                "Check bitsandbytes version and ROCm compatibility."
            )

    try:
        import bitsandbytes as bnb

        _log.info("NLI_BNB: version=%s", bnb.__version__)
    except ImportError:
        _log.warning("NLI_BNB: bitsandbytes not importable")

    id2label: dict[int, str] = model.config.id2label  # type: ignore[assignment]
    label_order = {label.lower(): idx for idx, label in id2label.items()}
    label_indices = (
        label_order.get("entailment", 0),
        label_order.get("neutral", 1),
        label_order.get("contradiction", 2),
    )
    param_count = sum(p.numel() for p in model.parameters())
    _log.info(
        "NLI_READY: device=%s params=%.1fM labels=%s",
        actual_device,
        param_count / 1e6,
        list(id2label.values()),
    )
    return tokenizer, model, label_indices


_tokenizer, _model, _label_indices = _load_model()
_ACTUAL_DEVICE = "cuda" if next(_model.parameters()).is_cuda else "cpu"
if _ACTUAL_DEVICE != _DEVICE:
    _log.warning("NLI_DEVICE_MISMATCH: requested=%s actual=%s", _DEVICE, _ACTUAL_DEVICE)


async def health(request: Request) -> JSONResponse:
    gpu_name = torch.cuda.get_device_name(0) if _ACTUAL_DEVICE == "cuda" else None
    quantized = getattr(_model, "is_loaded_in_8bit", False) or getattr(
        _model, "is_quantized", False
    )
    vram_free = torch.cuda.mem_get_info()[0] / 1e6 if _ACTUAL_DEVICE == "cuda" else None
    return JSONResponse(
        {
            "status": "ok",
            "model": _MODEL_NAME,
            "device": _ACTUAL_DEVICE,
            "gpu": gpu_name,
            "int8": quantized,
            "vram_free_mb": vram_free,
        }
    )


_SUB_BATCH = int(os.environ.get("NLI_SUB_BATCH", "8"))


def _infer_sub_batch(premises: list[str], hypotheses: list[str]) -> list[list[float]]:
    """Run inference on a sub-batch, halving on OOM until batch_size=1."""
    n = len(premises)
    bs = min(_SUB_BATCH, n)
    all_probs: list[list[float]] = []
    i = 0
    while i < n:
        chunk_p = premises[i : i + bs]
        chunk_h = hypotheses[i : i + bs]
        inputs = _tokenizer(
            chunk_p,
            chunk_h,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=_MAX_LENGTH,
        ).to(_ACTUAL_DEVICE)
        try:
            with torch.inference_mode():
                logits = _model(**inputs).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
            all_probs.extend(probs)
            i += bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs > 1:
                bs = max(1, bs // 2)
                _log.warning("NLI_OOM_RETRY: halved sub-batch to %d", bs)
            else:
                _log.error("NLI_OOM: failed even at batch_size=1, returning neutral")
                all_probs.extend([[0.0, 1.0, 0.0, True]] * len(chunk_p))
                i += 1
    return all_probs


async def classify_batch(request: Request) -> JSONResponse:
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)
    pairs: list[dict[str, str]] = body.get("pairs", [])
    if not pairs:
        return JSONResponse([])

    premises = [p.get("premise", "") for p in pairs]
    hypotheses = [p.get("hypothesis", "") for p in pairs]

    try:
        probs = _infer_sub_batch(premises, hypotheses)
    except Exception as exc:
        _log.error(
            "NLI_INFER_FAIL: %s(%s) — returning neutral for %d pairs",
            type(exc).__name__,
            str(exc)[:120],
            len(pairs),
        )
        neutral = {
            "scores": {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0},
            "oom": False,
        }
        return JSONResponse([neutral] * len(pairs))

    e_idx, n_idx, c_idx = _label_indices
    return JSONResponse(
        [
            {
                "scores": {
                    "entailment": row[e_idx],
                    "neutral": row[n_idx],
                    "contradiction": row[c_idx],
                },
                "oom": bool(len(row) > 3 and row[3]),
            }
            for row in probs
        ]
    )


async def classify_bidirectional(request: Request) -> JSONResponse:
    """Classify pairs in both directions in a single GPU pass.

    Input: {"pairs": [{"premise": "...", "hypothesis": "..."}]}
    Output: [{"fwd": {scores}, "bwd": {scores}}]

    Internally interleaves fwd (A→B) and bwd (B→A) into one batch,
    halving HTTP round-trips vs two /classify_batch calls.
    """
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)
    pairs: list[dict[str, str]] = body.get("pairs", [])
    if not pairs:
        return JSONResponse([])

    premises_fwd = [p.get("premise", "") for p in pairs]
    hypotheses_fwd = [p.get("hypothesis", "") for p in pairs]
    all_premises = premises_fwd + hypotheses_fwd
    all_hypotheses = hypotheses_fwd + premises_fwd

    try:
        all_probs = _infer_sub_batch(all_premises, all_hypotheses)
    except Exception as exc:
        _log.error(
            "NLI_BIDI_FAIL: %s(%s) — returning neutral for %d pairs",
            type(exc).__name__,
            str(exc)[:120],
            len(pairs),
        )
        neutral_scores = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}
        return JSONResponse(
            [{"fwd": neutral_scores, "bwd": neutral_scores, "oom": False}] * len(pairs)
        )

    n = len(pairs)
    e_idx, n_idx, c_idx = _label_indices
    results = []
    for i in range(n):
        fwd_row = all_probs[i]
        bwd_row = all_probs[n + i]
        fwd_oom = bool(len(fwd_row) > 3 and fwd_row[3])
        bwd_oom = bool(len(bwd_row) > 3 and bwd_row[3])
        results.append({
            "fwd": {
                "entailment": fwd_row[e_idx],
                "neutral": fwd_row[n_idx],
                "contradiction": fwd_row[c_idx],
            },
            "bwd": {
                "entailment": bwd_row[e_idx],
                "neutral": bwd_row[n_idx],
                "contradiction": bwd_row[c_idx],
            },
            "oom": fwd_oom or bwd_oom,
        })
    return JSONResponse(results)


routes = [
    Route("/health", health, methods=["GET"]),
    Route("/classify_batch", classify_batch, methods=["POST"]),
    Route("/classify_bidirectional", classify_bidirectional, methods=["POST"]),
]

app = Starlette(routes=routes)
