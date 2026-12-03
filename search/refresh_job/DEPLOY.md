# The weekly top-up of the search corpus

Step 09 (`search/pipeline/09_refresh_corpus.py`) tops up the corpus the search
service runs: it fetches what the Riksdag has published, builds the corpus
again by the rules of corpus v1, embeds the passages whose text the last
package did not hold, and builds a new package of the same system. This
directory runs it once a week as a Cloud Run job, and publishes and deploys
its package.

- `Dockerfile`, `requirements.txt` and `requirements.lock`: the job's image.
- `run_job.sh`: one run, `run`, `balance`, `embed --paid` and `package`, and
  `publish.py` when `REFRESH_PUBLISH` is `on`. Any failure ends the job with a
  non-zero code.
- `publish.py`: uploads the package as a new revision of the dataset and
  writes the revision and the manifest's hash to `published.json`.
- `cloudbuild.yaml` and `gcloudignore`: build the job's image.
- `cloudbuild-search.yaml`: builds the search service's image with a published
  package, in place of the one `search_service/Dockerfile` pins.
- `alert-policy.json`: the alert that mails when an execution fails.

The daily check of the outcome is `scripts/check_search_freshness.py`, run by
the workflow `search-freshness.yml`: it fails when the Riksdag published a
speech more than nine days ago that the index behind maktsprak.se/fraga does
not reach.

The commands are for PowerShell 7, run from the root of a checkout of the
commit to deploy, and every command names the project, as in
`search_service/DEPLOY.md`.

## Once per terminal

```powershell
$env:CLOUDSDK_PYTHON = "C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\platform\bundledpython\python.exe"
$project = "maktsprak-inference"
$region = "us-central1"
$bucket = "maktsprak-refresh-state"
$refresher = "maktsprak-refresh@$project.iam.gserviceaccount.com"
$jobImage = "us-central1-docker.pkg.dev/$project/cloud-run-source-deploy/maktsprak-refresh"
$image = "us-central1-docker.pkg.dev/$project/cloud-run-source-deploy/maktsprak-search"
$dataRoot = "C:\DS24\MaktsprakAI"  # the main checkout, where data/search/live is
$email = "cm.blomqvist@gmail.com"
```

## Setting it up, once

The bucket has a hierarchical namespace, so that a folder can be renamed in
one step: `09 package` makes the new base by renaming one folder into place.
The job keeps its state there between runs: the live datasets with their
manifest, and the base, which is the corpus and vector index of the last
package. The first upload takes them from the local run. The live corpus, its
BM25 index and the package are built again by every run and stay behind.

```powershell
# 1. The APIs.
gcloud services enable run.googleapis.com cloudbuild.googleapis.com cloudscheduler.googleapis.com monitoring.googleapis.com --project $project

# 2. The bucket, and the state of the last local run: the datasets with their
#    manifest, the reports and the base. Each folder is copied on its own,
#    since an --exclude pattern did not hold in PowerShell on Windows.
gcloud storage buckets create "gs://$bucket" --project $project --location $region --uniform-bucket-level-access --enable-hierarchical-namespace
foreach ($dir in "raw", "reports", "base") {
  gcloud storage rsync --recursive "$dataRoot\data\search\live\$dir" "gs://$bucket/data/search/live/$dir" --project $project
}
gcloud storage cp "$dataRoot\data\search\live\anforanden_manifest.json" "gs://$bucket/data/search/live/anforanden_manifest.json" --project $project
$revision = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
$tokenizer = "data/search/candidate_check/tokenizers/Qwen/Qwen3-Embedding-8B/$revision/tokenizer.json"
gcloud storage cp "$dataRoot\$tokenizer" "gs://$bucket/$tokenizer" --project $project

# 3. The job's own account: it reads the OpenRouter key and writes the bucket.
gcloud iam service-accounts create maktsprak-refresh --display-name "maktsprak-refresh" --project $project
gcloud secrets add-iam-policy-binding openrouter-api-key --member="serviceAccount:$refresher" --role="roles/secretmanager.secretAccessor" --project $project
gcloud storage buckets add-iam-policy-binding "gs://$bucket" --member="serviceAccount:$refresher" --role="roles/storage.objectAdmin" --project $project

# 4. The image.
$tag = git rev-parse --short HEAD
gcloud builds submit --project $project --region $region --config search/refresh_job/cloudbuild.yaml --ignore-file search/refresh_job/gcloudignore --substitutions "_TAG=$tag" .

# 5. The job, with the bucket at /data, publishing off.
gcloud run jobs deploy maktsprak-refresh --project $project --region $region --image "${jobImage}:$tag" --service-account $refresher --cpu 4 --memory 16Gi --task-timeout 3600 --max-retries 0 --set-env-vars "MAKTSPRAK_DATA_ROOT=/data,REFRESH_PUBLISH=off" --set-secrets "OPENROUTER_API_KEY=openrouter-api-key:latest" --add-volume "name=state,type=cloud-storage,bucket=$bucket" --add-volume-mount "volume=state,mount-path=/data"

# 6. One run by hand, and its log.
gcloud run jobs execute maktsprak-refresh --project $project --region $region --wait
gcloud storage cat "gs://$bucket/data/search/live/reports/refresh.json"

# 7. Every Saturday at 05:30 in Stockholm. The account may run its own job.
gcloud run jobs add-iam-policy-binding maktsprak-refresh --project $project --region $region --member="serviceAccount:$refresher" --role="roles/run.invoker"
gcloud scheduler jobs create http maktsprak-refresh-weekly --project $project --location $region --schedule "30 5 * * 6" --time-zone "Europe/Stockholm" --uri "https://run.googleapis.com/v2/projects/$project/locations/$region/jobs/maktsprak-refresh:run" --http-method POST --oauth-service-account-email $refresher --description "Tops up the search corpus every Saturday"

# 8. An email when an execution fails. gcloud has no command for alert
#    policies, so the two calls go to Cloud Monitoring's API.
$token = gcloud auth print-access-token
$headers = @{ Authorization = "Bearer $token" }
$channel = Invoke-RestMethod -Method Post -Uri "https://monitoring.googleapis.com/v3/projects/$project/notificationChannels" -Headers $headers -ContentType "application/json" -Body (@{ type = "email"; displayName = "Martin"; labels = @{ email_address = $email } } | ConvertTo-Json)
$policy = Get-Content search/refresh_job/alert-policy.json -Raw | ConvertFrom-Json
$policy.notificationChannels = @($channel.name)
Invoke-RestMethod -Method Post -Uri "https://monitoring.googleapis.com/v3/projects/$project/alertPolicies" -Headers $headers -ContentType "application/json" -Body ($policy | ConvertTo-Json -Depth 10)
```

Step 6 holds when the execution succeeds and `refresh.json` names the day of
the run.

## Publishing from the job

With publishing on, every run ends with a new revision of the dataset. The
job then needs a Hugging Face token with write access to the dataset, as a
secret of its own:

```powershell
# The token is read from the clipboard, written to a temporary file without a
# line end, and never shown; a line end would become part of the token.
$file = New-TemporaryFile
[IO.File]::WriteAllText($file, (Get-Clipboard).Trim())
gcloud secrets create hf-token --data-file=$file --project $project
Remove-Item $file
gcloud secrets add-iam-policy-binding hf-token --member="serviceAccount:$refresher" --role="roles/secretmanager.secretAccessor" --project $project
gcloud run jobs update maktsprak-refresh --project $project --region $region --update-env-vars "REFRESH_PUBLISH=on" --update-secrets "HF_TOKEN=hf-token:latest"
```

## Deploying a published package

The image of the search service bakes its package in, so a new package needs a
new image. `published.json` gives the two values the image is pinned to: in
the bucket after a run with publishing on, or in
`data\search\live\reports` after `python search/refresh_job/publish.py` on the
machine.

```powershell
$published = gcloud storage cat "gs://$bucket/data/search/live/reports/published.json" | ConvertFrom-Json
$tag = "refresh-" + (Get-Date -Format "yyyyMMdd")
gcloud builds submit --project $project --region $region --config search/refresh_job/cloudbuild-search.yaml --substitutions "_TAG=$tag,_INDEX_REVISION=$($published.revision),_INDEX_MANIFEST_SHA256=$($published.manifest_sha256)" .
gcloud run deploy maktsprak-search --image "${image}:$tag" --region $region --project $project
```

The deploy holds when `/health`, asked with the key, gives the new
`manifest_sha256` and `last_date`, and the next run of `fraga-check.yml`
passes. If it does not, the traffic goes back to the revision before:

```powershell
gcloud run revisions list --service maktsprak-search --region $region --project $project --limit 3
gcloud run services update-traffic maktsprak-search --to-revisions "PREVIOUS_REVISION=100" --region $region --project $project
```

The cleanup policy of the service's images keeps the two latest
`maktsprak-search` images. The job's own image changes only with its code;
an old one can be deleted by hand.

## What it costs

On a laptop, the run of 2026-12-03 took 13 minutes, most of it the build of
the corpus, and its package about two minutes; the first run used at most
4.75 GB of memory. The job has 4 vCPU and 16 GiB, since files written to a
mounted bucket are staged in memory. Its first run in the cloud, on
2026-12-03, found nothing new to embed and still built the package; it took
26 minutes. At Cloud Run's listed price for jobs in us-central1, 0.000018 USD
a vCPU-second and 0.000002 USD a GiB-second, that comes to about 0.16 USD, and
four runs a month to about 0.64 USD, before any free tier. A run of 45 minutes
would cost about 0.28 USD. The vectors of a week's new passages cost 0.003 USD
at the median since 2022 and at most 0.008 USD. The scheduler's job is the
second of the three free on a billing account. After a run the bucket holds
about 7.2 GB: the 3.1 GB the next run needs, and the live corpus, its BM25
index and the package the run built. The image of the service and its build
cost the same as any deploy (`search_service/DEPLOY.md`).
