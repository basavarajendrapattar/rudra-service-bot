FROM python:3.13-slim

WORKDIR /app

# Install Tesseract OCR so uploaded PNG/JPEG screenshots and invoices extract text in production
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY kb_pipeline ./kb_pipeline
COPY samples ./samples

ENV PYTHONUNBUFFERED=1
EXPOSE 8080

CMD ["sh", "-c", "mkdir -p kb_data/source_docs kb_data/orgs/org-nullclass/source_docs && cp -n samples/ecommerce_kb/* kb_data/source_docs/ && cp -n samples/knowledge_base/* kb_data/orgs/org-nullclass/source_docs/ && cp -n samples/config.example.json kb_data/config.json && python3 -m kb_pipeline --config kb_data/config.json update || true; python3 -m kb_pipeline --config kb_data/config.json serve --host 0.0.0.0 --port ${PORT:-8080}"]
