# Full-mix music AI worker

Melora's main API now has a provider-neutral integration for a separately hosted SonicMaster GPU worker.

## Main API configuration

Set these environment variables on the existing Melora API service only after a compatible worker has been deployed and protected:

- `MELORA_MUSIC_AI_URL`: HTTPS base URL of the worker, without a trailing slash.
- `MELORA_MUSIC_AI_TOKEN`: long random bearer token shared only by the API and worker.

Do not put the token in the browser, source code, GitHub files, or public issue comments. If either variable is absent, or the worker is not healthy, the API reports music restoration unavailable and the endpoint returns HTTP 503. No uploaded audio is sent to a third party while the worker is unconfigured.

## Worker contract

The worker must implement:

### `GET /health`

Require `Authorization: Bearer <token>`. Return JSON only when the model is loaded:

```json
{
  "status": "ok",
  "engine": "sonicmaster",
  "model_loaded": true,
  "model": "SonicMaster",
  "device": "cuda"
}
```

A worker still downloading weights or unable to allocate its model must return `model_loaded: false`.

### `POST /v1/restore`

Require the same bearer token. Accept multipart form fields:

- `file`: original audio file
- `prompt`: restoration instruction
- `num_inference_steps`: requested inference steps (Melora sends 10)

Return a WAV or FLAC audio file. Include these response headers where known:

- `X-Model-Revision`
- `X-Sample-Rate-Hz`
- `X-Audio-Channels`

The worker must preserve the full mix and return a new file; it must never overwrite the source. It must enforce its own upload, duration, concurrency and timeout limits, and clean temporary files after success or failure.

## Selected model and deployment gate

SonicMaster is the current evaluation candidate because it targets whole-mix restoration/mastering. Its upstream repository describes a 0.9B F32 checkpoint and 30-second windows with 10-second overlap. Its model code and checkpoint are published as Apache-2.0, but its reference inference also loads the Stable Audio Open Oobleck VAE, which has separate Community License/access requirements. The upstream README asks for Python 3.13 while its published requirements pin older Torch 2.4.0 packages; this runtime combination must be resolved and tested rather than copied blindly.

The existing Render service is a small CPU web service, not a suitable host for this model. The worker therefore needs a compatible GPU runtime and a licence-cleared VAE. No GPU worker is currently deployed or connected. Do not enable the AI music button unless the worker health check confirms the loaded model.

## Verification before public enablement

1. Pin upstream source, model revision and checksums.
2. Confirm the model and VAE terms, access eligibility and commercial use obligations.
3. Test worker startup and health on the actual GPU runtime.
4. Run licensed full-mix tests covering bass guitar, kick/snare, cymbals, guitars, keys, vocals, quiet passages and dense stereo mixes.
5. Check output duration, stereo image, peaks, clipping, chunk boundaries and level-matched blind listening.
6. Test memory, latency, concurrency, cleanup and failure recovery.
7. Configure the two secrets on the existing API and worker services; never commit them.

## Current truth

The Melora API and studio now include the authenticated worker adapter, status reporting, and a dedicated full-mix restoration endpoint. The AI music feature is **not live yet** because the compatible GPU worker, model weights and VAE runtime have not been deployed and validated. Existing speech AI remains a separate speech-focused engine.
