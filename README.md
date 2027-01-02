# Melora

**Where every sound finds its beauty.**

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/anelcah001/Melora)

Melora Studio is also installable as a Progressive Web App on supported Android browsers.

Melora is an independent, preservation-first media restoration project. Music is the first priority. The same engine serves a responsive multilingual browser studio and experimental video soundtrack processing.

## Open the studio

Run the API and visit `/` for the browser studio, or `/docs` for the interactive API reference.

The current browser interface supports English, French, Kiswahili and Lingala. It provides audio/video mode selection, file preview, analysis, restoration controls, result playback and downloads.

## Install on Android

Melora is currently an installable Progressive Web App (PWA), not a native APK. After deployment over HTTPS, open the site in Chrome on Android, open the three-dot menu, choose **Install app** or **Add to Home screen**, then confirm. The app shell can be cached, but uploads and restoration still require an internet connection. See [the Android guide](docs/ANDROID.md).

## Current engine capabilities

- Audio input currently supported by the engine: WAV, FLAC, OGG and AIFF.
- Audio analysis: duration, sample rate, channels, peak, RMS, clipping estimate, DC offset and stereo correlation.
- Conservative peak normalization to a new 24-bit PCM WAV.
- Neural speech/voice enhancement using the optional DeepFilterNet-RS / Hush runtime. This is a real neural inference path for speech, not a music restoration model.
- Full-mix music AI integration path: a dedicated authenticated worker adapter, live worker health reporting and a separate restoration endpoint are now in the API and studio. The SonicMaster GPU worker is not yet deployed, so this feature remains unavailable until a compatible worker and licensed VAE are configured. The current upstream Python package is alpha; benchmark it before production use.
- Experimental stationary-noise reduction using a soft STFT spectral gate and a user-selected noise-only opening segment.
- Experimental video input: MP4, MOV, M4V, MKV and WebM, depending on the installed FFmpeg build.
- Video workflow extracts the soundtrack, applies the experimental DSP noise reducer, then copies the original video stream without re-encoding it. Processed audio is encoded as AAC.

**Important quality disclosure:** AI speech enhancement is now integrated as a distinct neural path for speech and vocals only, with a 3-minute per-file limit on the current server. It must not be marketed as full-mix music restoration. The music noise reducer remains conventional DSP, not an AI model. It targets relatively stationary noise and can damage speech or music if the selected profile contains wanted sound. For video, the selected opening segment must contain noise only. This is an engineering baseline, not studio-quality AI restoration. Always audition the output against the untouched original.

## API

- `GET /` — browser studio
- `GET /health` — service health
- `GET /v1/ai/status` — reports installed AI engines and unavailable capabilities
- `POST /v1/ai/restore/speech` — neural speech/voice cleanup (DeepFilterNet-RS)
- `POST /v1/ai/restore/music` — full-mix music restoration proxy to the configured authenticated GPU worker (HTTP 503 while unavailable)
- `POST /v1/analyze`
- `POST /v1/restore/level?target_peak_dbfs=-1`
- `POST /v1/restore/noise?noise_profile_seconds=0.5&reduction_db=8`
- `POST /v1/compare`
- `POST /v1/video/restore-audio?noise_profile_seconds=0.5&reduction_db=6` (legacy direct-upload route; 50 MB cap)
- `POST /v1/video/upload-sessions`, chunk/complete endpoints and `DELETE /v1/video/upload-sessions/{session_id}` (chunked video upload; 200 MB total cap; abandoned sessions expire after six hours)

Public launch upload limits: audio 50 MB and video 200 MB. The 200 MB video cap is enforced by the server for every visitor. Larger paid tiers and daily quotas are deferred until authenticated accounts and reliable per-user plan enforcement exist. Video processing requires FFmpeg. See `/docs` for API schemas.

## Run locally

Python 3.11+ and FFmpeg:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[ai-speech,dev]"
uvicorn melora_api.main:app --reload
pytest
```

## Deploy

A Dockerfile and Render Blueprint are included. To deploy, connect this repository to Render and create a new Blueprint from `render.yaml`. The free instance tier can sleep when idle and has limited CPU/RAM; large media and neural-model inference need more compute. The app is currently a prototype and should not be exposed for unrestricted public uploads without authentication, rate limits, storage quotas, retention controls and security hardening.

## Music restoration model evaluation

SonicMaster is now connected in the repository through the official public Hugging Face ZeroGPU demo using its Gradio API. This is an external test provider, not a Melora-operated production engine. Audio is transferred to Hugging Face when a user starts this operation. The Space was verified running, but an end-to-end audio inference and listening evaluation remain outstanding. See the [public-demo integration and privacy notes](docs/MUSIC_AI_WORKER_DEPLOYMENT.md) and [model selection plan](docs/MUSIC_RESTORATION_ENGINE_SELECTION.md).

## Engineering principles

- Preserve the original; never overwrite it.
- Report what the engine actually did, not what the user hopes it did.
- Keep algorithms modular and replaceable.
- Validate quality with objective regression tests and level-matched listening tests.
- Audit licenses for code, model implementations, weights and datasets independently.

## Roadmap

1. Validate and benchmark the DSP baseline across real music and recordings.
2. Add robust job handling, authenticated private storage and production safeguards.
3. Expand the hybrid model router with music source separation, music-safe denoising and declipping models after license and quality review.
4. Improve video dialogue/music handling and test audio/video synchronization across formats.
5. Build the Android client against the same API.

The DeepFilterNet-RS runtime is separately licensed under MIT; Melora uses its bundled Hush speech model weights, which are distributed under Apache-2.0. Melora's own repository remains all rights reserved unless a project license is added.
