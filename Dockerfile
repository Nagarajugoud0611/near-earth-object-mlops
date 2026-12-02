FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code + monitoring module + champion model & benchmark reports produced by `dvc repro`
COPY app.py neo_features.py params.yaml ./
COPY src/ ./src/
COPY models/ ./models/
COPY reports/ ./reports/

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
