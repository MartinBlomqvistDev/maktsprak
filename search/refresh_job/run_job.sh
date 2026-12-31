#!/bin/sh
# One run of the weekly top-up (search/refresh_job/DEPLOY.md): fetch and build
# the live corpus, embed the passages the base does not hold, and build the
# search service's package from it. With REFRESH_PUBLISH=on the package is
# also published as a new revision of the dataset, if it is new and has the
# settings of the one the service runs. With REFRESH_DEPLOY=on a published
# package the service does not run yet is built into the service's image and
# deployed. Any failure ends the job with a non-zero code, so Cloud Run marks
# the execution as failed and the alert in Cloud Monitoring sends an email.
set -eu

python search/pipeline/09_refresh_corpus.py run
python search/pipeline/09_refresh_corpus.py balance
python search/pipeline/09_refresh_corpus.py embed --paid
python search/pipeline/09_refresh_corpus.py package
if [ "${REFRESH_PUBLISH:-off}" = "on" ]; then
  python search/refresh_job/publish.py
fi
if [ "${REFRESH_DEPLOY:-off}" = "on" ]; then
  python search/refresh_job/deploy.py
fi
