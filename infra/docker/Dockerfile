FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml .
RUN pip install uv && uv pip install --system -e ".[dev]"
COPY src/ src/
COPY configs/ configs/
COPY scripts/ scripts/

ENV PYTHONUNBUFFERED=1
CMD ["python", "scripts/run_pipeline.py"]
