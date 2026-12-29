# Melora

**Where every sound finds its beauty.**

Melora is an independent, music-focused audio restoration platform built around preservation first: improve recordings while respecting musical character, performance, transients, ambience, and dynamics.

## Current engine capabilities

- WAV, FLAC, OGG and AIFF input.
- Basic technical analysis: duration, sample rate, channels, peak, RMS and clipping estimate.
- Conservative peak normalization to a new 24-bit PCM WAV.
- Experimental stationary-noise reduction using a soft STFT spectral gate and an explicitly supplied initial noise-only profile.

**The noise reducer is a conventional DSP baseline, not an AI model.** It is intended for relatively stationary noise and may create musical-noise artefacts. The selected profile segment must contain noise only, not wanted music. Always audition the result and compare it with the untouched original.

## API

- `GET /health`
- `POST /v1/analyze`
- `POST /v1/restore/level?target_peak_dbfs=-1`
- `POST /v1/restore/noise?noise_profile_seconds=0.5&reduction_db=8`

All processing writes a separate output file. The source upload is not modified. Uploads are currently limited to 50 MB.

## Local development

Python 3.11+:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn melora_api.main:app --reload
pytest
```

Interactive API docs: `/docs`.

## Engineering principles

- Preserve the original; never overwrite it.
- Report what the engine actually did, not what the user hopes it did.
- Keep algorithms modular and replaceable.
- Validate quality with objective regression tests and listening tests.
- Audit licenses for code, model implementations, weights and datasets independently.
- Before production: add authenticated private storage, quotas, retention controls, malware scanning, observability and deployment hardening.

## Roadmap

1. Validate and benchmark this DSP baseline across real music and recordings.
2. Add listening-based A/B comparison and restoration reports.
3. Add transient-aware declipping research and music-aware denoising.
4. Evaluate stem separation and instrument-aware models, including license and compute costs.
5. Build mastering and video-audio workflows only after core restoration quality is demonstrated.

No open-source license has been selected; all rights are reserved by default.
