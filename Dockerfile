# syntax=docker/dockerfile:1
FROM python:3.11-slim

# System deps: PuLP's CBC solver needs a C toolchain available at install time
# on some platforms; keeping this minimal since python:slim lacks build tools.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Force unbuffered stdout/stderr — without this, plain print() statements can
# sit invisibly in an internal buffer and never reach Cloud Run's log
# collector while the process keeps running, even though the code is
# genuinely executing. This was silently hiding every diagnostic print in
# this app (bundle load status, EIA comparison errors) — confirmed directly:
# the xgboost unpickling warning (stderr, unbuffered) appeared in logs while
# our own print() calls (stdout, buffered) never did, in the same request.
ENV PYTHONUNBUFFERED=1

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