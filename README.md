# Melora

**Where every sound finds its beauty.**

Melora is an independent, preservation-first media restoration project. Music is the first priority. The architecture supports audio restoration and an experimental video workflow that processes the soundtrack while stream-copying the original picture.

## Current engine capabilities

- Audio input: WAV, FLAC, OGG and AIFF.
- Audio analysis: duration, sample rate, channels, peak, RMS, clipping estimate, DC offset and stereo correlation.
- Conservative peak normalization to a new 24-bit PCM WAV.
- Experimental stationary-noise reduction using a soft STFT spectral gate and a user-selected noise-only opening segment.
- Experimental video input: MP4, MOV, M4V, MKV and WebM, where supported by the installed FFmpeg build.
- Video workflow extracts the soundtrack, applies the same experimental DSP noise reducer, then copies the original video stream without re-encoding it. The processed audio is encoded as AAC.

**Important quality disclosure:** the current noise reducer is conventional DSP, not an AI model. It targets relatively stationary noise and can damage speech or music if the selected profile contains wanted sound. For video, the beginning of the soundtrack must contain noise only for the selected profile duration. This is an engineering baseline, not yet studio-quality AI restoration. Always audition the output and compare it with the untouched original.

## API

- `GET /health`
- `POST /v1/analyze`
- `POST /v1/restore/level?target_peak_dbfs=-1`
- `POST /v1/restore/noise?noise_profile_seconds=0.5&reduction_db=8`
- `POST /v1/compare`
- `POST /v1/video/restore-audio?noise_profile_seconds=0.5&reduction_db=6`

Audio uploads are limited to 50 MB; video uploads to 200 MB. Video processing requires FFmpeg to be installed on the server. Interactive API docs are available at `/docs`.

## Local development

Python 3.11+ and FFmpeg:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn melora_api.main:app --reload
pytest
```

## Engineering principles

- Preserve the original; never overwrite it.
- Report what the engine actually did, not what the user hopes it did.
- Keep algorithms modular and replaceable.
- Validate quality with objective regression tests and level-matched listening tests.
- Audit licenses for code, model implementations, weights and datasets independently.
- Before production: add authenticated private storage, quotas, retention controls, malware scanning, observability and deployment hardening.

## Roadmap

1. Validate and benchmark the DSP baseline across real music and recordings.
2. Add a polished web studio with upload, job progress, A/B listening and export.
3. Add AI denoising, declipping and music-aware restoration models after license, compute and quality evaluation.
4. Improve the video workflow with scene-aware dialogue/music handling, format tests and synchronization regression tests.
5. Build the Android client against the same API.

No open-source license has been selected; all rights are reserved by default.
