FROM rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.7.1

WORKDIR /app

RUN pip install --no-cache-dir --no-deps 'bitsandbytes>=0.49.2,<0.50' && \
    pip install --no-cache-dir \
    'transformers>=4.51,<5' \
    'accelerate>=1.7' \
    'starlette>=0.46' \
    'uvicorn>=0.34' \
    'httptools>=0.6' && \
    python -c "import bitsandbytes as bnb; import torch; \
        assert torch.version.hip, 'ROCm PyTorch required — pip may have overwritten it'; \
        print(f'bnb={bnb.__version__} hip={torch.version.hip}')"

RUN python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; \
    AutoTokenizer.from_pretrained('MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'); \
    AutoModelForSequenceClassification.from_pretrained('MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli')"

COPY serve.py .

EXPOSE 8070

ENTRYPOINT ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8070", "--log-level", "info"]
