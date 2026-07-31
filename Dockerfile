# syntax=docker/dockerfile:1
FROM python:3.11-slim

# System deps: PuLP's CBC solver needs a C toolchain available at install time
# on some platforms; keeping this minimal since python:slim lacks build tools.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first (separate layer — only re-runs on requirements.txt
# changes, not on every code edit, which speeds up rebuilds significantly).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now the application code.
COPY app.py optimizer.py live_features.py ./
COPY templates/ templates/
COPY model/ model/

# Cloud Run injects $PORT and expects the container to listen on 0.0.0.0 —
# already handled by the Procfile's --bind 0.0.0.0:$PORT, reused here directly
# so behavior is identical between Render/Heroku-style platforms and Cloud Run.
ENV PORT=8080
EXPOSE 8080

CMD gunicorn --workers 2 --threads 4 --worker-class gthread --timeout 90 \
    --bind 0.0.0.0:$PORT app:app
