FROM python:3.13-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY kb_pipeline ./kb_pipeline
COPY samples ./samples

ENV PYTHONUNBUFFERED=1
EXPOSE 8080

CMD ["sh", "-c", "mkdir -p kb_data/source_docs && cp -n samples/knowledge_base/* kb_data/source_docs/ && cp -n samples/config.example.json kb_data/config.json && python3 -m kb_pipeline --config kb_data/config.json update || true; python3 -m kb_pipeline --config kb_data/config.json serve --host 0.0.0.0 --port ${PORT:-8080}"]
