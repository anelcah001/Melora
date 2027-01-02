# SonicMaster public-demo integration

Melora can route full-mix music restoration to the official public AMAAI Lab SonicMaster Hugging Face Space. This is a test/integration provider, not a Melora-operated production service.

## Provider

- Space: https://huggingface.co/spaces/amaai-lab/SonicMaster
- API host: https://amaai-lab-sonicmaster.hf.space
- API endpoint: `/enhance_audio_ui`
- Model: `amaai-lab/SonicMaster`
- Provider hardware observed during integration: Hugging Face ZeroGPU (A10G).
- Space revision observed during integration: `0a646b0ade90dc0e48dbe22ad753516b88882f68`.

The Space exposes a Gradio Audio filepath input and a text prompt. Melora uses `gradio_client.Client` and `handle_file` to upload the audio, invoke `/enhance_audio_ui`, and download the returned audio file. The original upload is never overwritten.

## User data and privacy

This provider is public and operated by a third party. When a user selects AI music restoration, the audio is uploaded to Hugging Face and processed by AMAAI Lab's public Space. The studio explicitly discloses this before processing. Do not use this provider for confidential, private, client-owned or sensitive recordings unless the uploader has the right to share them with the external provider.

The public demo may have shared GPU quotas, queue delays, cold starts, temporary outages and request-duration limits. Availability checks confirm the Space is running; they cannot guarantee the model weights have already been downloaded or that an individual inference will succeed. Model weights are downloaded lazily on first use by the upstream app.

## API status and override

By default, Melora checks the Hugging Face Space runtime status and reports the public demo as available only when the Space runtime and domain are ready. This is not a claim that the model is already loaded. The user-facing status explicitly identifies external processing.

A private worker can override the public demo by setting both `MELORA_MUSIC_AI_URL` and `MELORA_MUSIC_AI_TOKEN` on the server. Do not expose tokens in the browser or commit them to Git.

## Quality and release gates

Before production use:
1. Pin and record the model and VAE revisions and verify all code/weight/VAE license obligations.
2. Run controlled tests using music that the user has rights to share.
3. Listen level-matched to original and restored versions; check that bass, drums, guitars, keys, vocals, transients and stereo image remain natural.
4. Measure duration, channel count, sample rate, peak and clipping; investigate any output drift or missing segments.
5. Benchmark cold-start time, processing time, queue behaviour and maximum input duration.
6. Add a dedicated production GPU worker with Melora-controlled retention, privacy, concurrency and deletion before relying on this demo for customer recordings.

## Current truth

The live public Space status was verified as RUNNING on ZeroGPU/A10G, and its Gradio API schema was inspected. The Melora repository now contains a Gradio client integration. A real audio inference has **not** yet been run from this environment, and Melora's Render deployment has not yet been updated. The first end-to-end test must confirm that the returned Gradio audio object is handled correctly and that a short test track is processed successfully.
