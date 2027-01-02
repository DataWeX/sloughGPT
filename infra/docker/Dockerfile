# SloughGPT API image — the one ci_cd.yml publishes as ghcr.io/datawex/sloughgpt.
# Build from the REPO ROOT context:
#   docker build -f infra/docker/Dockerfile -t sloughgpt:api .
#
# Why this file copies the whole monorepo python trees (domain/, apps/api/,
# packages/): apps/api/server/main.py boots by walking ancestors to the repo
# root and importing `domain.*`, plus sibling packages resolved by path
# (downcraft, chargectl, grib, mogdb, ...). The previous version of this file
# copied only apps/api/server + sdk-py and pip-installed `-e .` over a tree
# that contained neither — the published image could not import `domain` at
# all. PYTHONPATH below mirrors scripts/python's per-package layout
# discovery (src-layout → src/, flat → project dir).
#
# torch is intentionally absent: SloNet (pure NumPy) is the default engine
# and the server boots, health-checks, and passes its 1,650-test suite
# without torch/transformers (see requirements-live.txt). HF/ONNX extras live
# in apps/api/server/requirements.txt for images that want them.

FROM python:3.12-slim

LABEL maintainer="SloughGPT"
LABEL description="SloughGPT API Server"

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

RUN mkdir -p /app/data /app/logs /app/cache /app/models /app/datasets \
    && useradd --create-home --uid 10001 sloughgpt \
    && chown -R sloughgpt:sloughgpt /app/data /app/logs /app/cache /app/models /app/datasets
USER sloughgpt

EXPOSE 8000

# python:*-slim has no curl/wget — probe with the interpreter that must exist.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1

CMD ["python", "/app/apps/api/server/main.py"]
