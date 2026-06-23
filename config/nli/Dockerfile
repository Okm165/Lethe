FROM rocm/pytorch:rocm6.4_ubuntu24.04_py3.12_pytorch_release_2.7.0

WORKDIR /app

RUN pip install --no-cache-dir \
    transformers>=4.51 \
    starlette>=0.46 \
    uvicorn>=0.34 \
    httptools>=0.6

RUN python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; \
    AutoTokenizer.from_pretrained('MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'); \
    AutoModelForSequenceClassification.from_pretrained('MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli')"

COPY serve.py .

EXPOSE 8070

ENTRYPOINT ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8070"]
