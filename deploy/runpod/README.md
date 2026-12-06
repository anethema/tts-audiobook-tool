# Render audiobooks on Runpod Serverless

The Gradio app sends audiobook renders to your own Runpod queue endpoint. Workers run Breeze TTS 2 and, when enabled, Whisper validation. You import, analyze, and cast the book in the local app. The app collects the generated audio and timing data and assembles the M4B on your computer.

## Set up from the audiobook app

1. Open **Audiobook generation → Render on → Runpod**. Paste your Runpod API key. For a new endpoint and volume, enable `account:read`, `catalog:read`, `serverless:read`, `serverless:write`, `volumes:read`, and `volumes:write`. Select **Remember API key** if you want the app to keep the key for your Windows user.
2. Start with **Max workers** set to **1**. If you want to reuse a particular regional Network Volume, enter its name or ID in the setup options. Choose storage you control because it will hold voice samples, book text, and rendered audio.
3. Click **Set up Runpod**. The app looks for a compatible audiobook endpoint and storage. When it needs new resources, it provisions an RTX 5090 queue with zero active workers and a 50 GB regional Network Volume. Storage starts accruing charges when created. Workers can scale to zero between books.
4. The app fills in and saves the endpoint ID. Use **Test connection** to check queue access, then render a short line range to check worker startup and audio generation. The first worker installs the speech runtime on its local disk and saves a compressed copy on the Network Volume. Later workers unpack it onto their local disks. All workers share the model cache on the volume.

Keep using the saved endpoint for later books. The setup button can restore a disabled app-managed worker limit or raise it when you want more GPUs. Existing manually deployed endpoints can also be used by entering their endpoint ID.

### Download completed audio directly

For a regional Network Volume with S3 support, your PC can download each finished batch while the GPUs render the rest of the book. In Runpod, open **Credentials → S3 API keys → Create an S3 API key**. In the audiobook app, open **Advanced Runpod settings → Direct volume downloads**, enter the access key ID and secret, and select **Save S3 credentials**. The app discovers the attached volume using the Runpod API key's `serverless:read` and `volumes:read` permissions. [Runpod S3 setup and supported regions](https://docs.runpod.io/storage/s3-api)

Direct downloads work with previously submitted batches on the same endpoint and volume. The app verifies file sizes, checksums, audio, and any required Whisper timing before adding each batch to the local saved-line count. With no saved S3 credentials, it collects through the worker queue. An unsuccessful batch that never published its file manifest may also need a worker to recover partial audio.

## Manually build the worker image

From the repository root, replace the example image name with a versioned tag in your Docker Hub account. The [worker Dockerfile](Dockerfile) builds an x86-64 Linux image with CUDA 12.8, Python 3.12, Breeze, Whisper, and the Runpod handler.

```bash
image=docker.io/your-account/audiobook-runpod:v1
docker build --platform linux/amd64 -f deploy/runpod/Dockerfile -t "$image" .
docker login
docker push "$image"
```

Only the worker image is pushed to the registry. Keep API keys, project files, and voice recordings out of the repository and image. For a private image, add the registry's pull credential in Runpod and select it for the worker. The endpoint API key goes in the local app. [Deploying a worker image](https://docs.runpod.io/serverless/workers/deploy), [Runpod credentials](https://docs.runpod.io/get-started/credentials).

### Let Runpod build from GitHub

After the worker files are pushed to GitHub, connect Runpod to the fork under **Settings → Connections → GitHub**. In **Serverless → New Endpoint → Import Git Repository**, select the fork, set **Branch** to `feature/runpod-serverless`, and enter `deploy/runpod/Dockerfile` in **Dockerfile Path**. Choose **Next** and apply the queue, GPU, and shared Network Volume settings below. Runpod builds and deploys the image, and the endpoint's **Builds** tab shows its progress. [Deploying a worker from GitHub](https://docs.runpod.io/serverless/workers/github-integration).

## Configure the endpoint

1. In Runpod **Storage**, create one private POSIX **Network Volume** in a single data center with a suitable GPU. Allow room for the model cache, uploaded book and reference audio, and rendered checkpoints. Attach that one volume through the endpoint's **Advanced → Network Volumes** setting so every worker sees the same files at `/runpod-volume`. The worker uses POSIX file locks and atomic renames to publish shared checkpoints. Runpod **Global Volumes** are incompatible with this setup. [Network volumes](https://docs.runpod.io/storage/network-volumes), [Global Volume limitations](https://docs.runpod.io/storage/globalvolume/overview).
2. For a registry image, open **Serverless → New Endpoint → Import from Docker Registry** and enter your image tag. For either build method, select the **Queue** endpoint type and use the image's default command. Select one NVIDIA GPU per worker with native bfloat16 and support for CUDA 12.8 or newer in the volume's data center. [Deploying a worker image](https://docs.runpod.io/serverless/workers/deploy), [Endpoint settings](https://docs.runpod.io/serverless/endpoints/endpoint-configurations).
3. Start with **Active workers** set to `0`, **Max workers** set to `1`, and the **Idle timeout** set to `5` seconds. Raise **Max workers** when you want more render batches to run in parallel. The app's **Parallel submissions** setting controls how many requests it sends at once and Runpod's **Max workers** controls how many GPU workers can run. [Endpoint settings](https://docs.runpod.io/serverless/endpoints/endpoint-configurations).
4. Copy the endpoint ID. Create a restricted Runpod API key with read and write access to that endpoint so the app can submit, check, collect, and cancel jobs. [Runpod credentials](https://docs.runpod.io/get-started/credentials).

### What you pay for

Runpod charges for each worker's running time, including cold starts, model downloads performed by the running worker, job execution, and the idle timeout. With **Active workers** set to `0`, workers can scale to zero after the queue drains. A 5-second idle timeout adds about five seconds per worker each time it waits out the full timeout. A new request within that window keeps the worker available. Uploading the book and collecting audio also use workers and can start one again. Network volume storage remains billable at zero workers. [Serverless billing](https://docs.runpod.io/serverless/pricing), [Network volume pricing](https://docs.runpod.io/storage/network-volumes).

Estimate compute cost by multiplying billable seconds by the GPU's per-second rate and adding the cost of all workers. For example, one billed worker for 600 seconds at a hypothetical $0.0002 per second costs $0.12 in compute, before storage. Use the rate for your GPU and worker type to estimate your bill. [Runpod GPU pricing](https://www.runpod.io/pricing).

## Start, reconnect, and collect

1. Import the book in **Audiobook**, analyze dialogue if needed, and finish assigning your narrator and character voices. Review the cast and line assignments. Use **Save new project** before starting so you can reopen the same project later.
2. In **Audiobook generation**, set **Render on** to **Runpod**. Setup fills in the endpoint ID. For a manually deployed endpoint, enter its ID in the Runpod settings. **Test connection** reads the endpoint's health status. On Windows or WSL, **Save settings and key** stores the endpoint and encrypts the key for your Windows user. You can also paste the key for the current browser session. **Forget key** removes the saved local copy. To revoke a key, use Runpod's credentials page. [Runpod credentials](https://docs.runpod.io/get-started/credentials).
3. In **Generation settings**, choose the line range, batch size, and Breeze performance cues. Keep **Validate audio with Whisper** on to verify the speech and save Whisper timings. Turn off **Force CPU for speech synthesis** in **Settings → Speech runtime preferences** for Runpod. Clear any Breeze LoRA selection before starting. Use **Export M4B when all lines are ready** to assemble an M4B after the whole book has checkpoint audio.
4. Select **Generate or resume audiobook**. The first worker may need to download model weights to the shared cache. Wait until **Console output** shows `Runpod running`, which indicates submission is complete. Submitted render jobs continue if you close the browser or stop the local app, and Runpod continues billing for worker activity.
5. To collect after a disconnect, reopen the same project and text revision with the same endpoint and volume. Choose **Resume saved Runpod render**. The app retrieves completed audio and validation timing files from the volume, including when the provider no longer shows the original job result. Keep the app open while it collects results. Use **Download M4B** when the full export is ready or **Review and export generated audio** to review and export available takes.

### Failed or interrupted runs

- If worker logs show `apt-get install --no-download` exiting with code 100 or a nine-minute `pip install` timeout under `/runpod-volume`, start the updated app and click **Set up Runpod** with the existing endpoint ID. Setup replaces the affected worker startup command on the same endpoint. If the app already reported a staging timeout, use **Resume saved Runpod render** after the repaired worker starts.
- If a worker failed or a connection dropped, check the endpoint queue and worker logs, then choose **Resume saved Runpod render**. The app collects the checkpoints it can recover and retries incomplete work using the saved render settings. If a submission is awaiting a receipt, check the queue and reconnect after the worker starts so the app can find the original submission.
- If Runpod reduced **Max workers** to zero after days of endpoint inactivity, direct S3 downloads can still read completed batches. To generate more audio or use worker-based collection, click **Set up Runpod** to reactivate an app-managed endpoint. For a manually deployed endpoint, raise its limit to at least one in Runpod. [Endpoint settings](https://docs.runpod.io/serverless/endpoints/endpoint-configurations).
- Use **Stop generation** while the app is following the render, or **Cancel saved Runpod render** after reconnecting. If Runpod cannot confirm cancellation, check the endpoint queue and retry the cancellation. Collected local takes remain available for review.
- Resume uses the cast and settings from submission. To apply an edited book, a revised cast, or a smaller batch size after an out-of-memory error, settle or cancel the saved run, then start a new render with the updated project and settings.

## Project data and cleanup

The worker receives a snapshot of the book text, cast, voice directions, and reference recordings and transcripts. Selecting a line range limits what gets rendered. Use an endpoint and shared volume you control for material you have permission to upload. Save the finished M4B and local project before retiring the endpoint or removing the volume. The volume retains uploaded snapshots and render files under `audiobook-render-v1/` across worker shutdowns. Keep it attached and available until you finish collecting every render you need.
