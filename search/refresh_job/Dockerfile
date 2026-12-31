# The weekly top-up of the search corpus, as a Cloud Run job
# (search/refresh_job/DEPLOY.md). Each run reads and writes a bucket mounted at
# /data: the live corpus with its datasets, the base the next run is set
# against, and the tokenizer that prices the new passages. The OpenRouter key,
# and the Hugging Face token when the job publishes, come from Secret Manager
# as environment variables, never from a file. Built from the repository root
# with search/refresh_job/cloudbuild.yaml.
ARG PYTHON_IMAGE=python:3.11-slim@sha256:61e01f72680f86a5279ad510818ab7b2ee9f049822589d4e34e33e044360356c
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MAKTSPRAK_DATA_ROOT=/data \
    REFRESH_PUBLISH=off \
    REFRESH_DEPLOY=off

WORKDIR /app
COPY search/refresh_job/requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.lock \
    && rm /tmp/requirements.lock

COPY search/ search/
COPY search_service/ search_service/
COPY data/reports/search/ data/reports/search/

ENTRYPOINT ["sh", "search/refresh_job/run_job.sh"]
