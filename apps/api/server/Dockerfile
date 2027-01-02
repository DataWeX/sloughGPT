# SloughGPT API server image — build from the REPO ROOT (context must be the
# root: main.py walks ancestors to find `domain/` + `apps/`):
#   docker build -f apps/api/server/Dockerfile -t sloughgpt/server .
#
# Supersedes the previous standalone version, which (a) built with the server
# dir as context so `domain` was unresolvable at runtime, and (b) ran
# `pip install fastapi>=0.100.0 ...` unquoted — the shell turned `>=0.100.0`
# into a redirect to a file named `0.100.0`, installing unpinned bare names.
# Behaviour now matches infra/docker/Dockerfile (the published image); this
# file remains as the server-local alias the rot gate build-checks.

FROM python:3.12-slim

LABEL maintainer="SloughGPT"
LABEL description="SloughGPT API Server (server-local Dockerfile)"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    SLO_ENV="production" \
    SLO_LOG_LEVEL="INFO" \
    SLO_HOST="0.0.0.0" \
    SLO_API_PORT=8000 \
    PYTHONPATH="/app:/app/apps/api/server:/app/packages/aml:/app/packages/arken/src:/app/packages/avion/src:/app/packages/bawl/src:/app/packages/chargectl/src:/app/packages/devtools/src:/app/packages/downcraft:/app/packages/grib/src:/app/packages/infra-lib:/app/packages/mogdb/src:/app/packages/planner/src:/app/packages/sdk-py:/app/packages/voyager/src:/app/packages/wire-py:/app/packages/journeys/src"

WORKDIR /app

COPY requirements-live.txt /tmp/requirements-live.txt
RUN pip install --no-cache-dir -r /tmp/requirements-live.txt

COPY domain/ /app/domain/
COPY apps/api/ /app/apps/api/
COPY packages/ /app/packages/
COPY config/ /app/config/
COPY config.yaml /app/config.yaml
COPY pyproject.toml README.md LICENSE /app/

RUN mkdir -p /app/data /app/logs /app/cache /app/models /app/datasets

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1

CMD ["python", "/app/apps/api/server/main.py"]
