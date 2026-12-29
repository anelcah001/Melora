# Melora

**Where every sound finds its beauty.**

Melora is an independent, music-focused audio restoration platform. Its guiding principle is preservation first: improve recordings while respecting the musical character, performance, transients, ambience, and dynamics that make them unique.

## Product principles

- Keep the uploaded original untouched.
- Diagnose before processing and explain what was measured.
- Make restoration intensity adjustable and provide honest results.
- Never claim to reconstruct audio information that was not captured.
- Keep processing modules replaceable and the system portable.

## Current engine milestone

This repository begins with a deliberately modest, testable audio-engine foundation:

- WAV upload and basic technical analysis.
- Peak, RMS, duration, sample-rate, channel and clipping estimates.
- A conservative peak-normalization operation that writes a new WAV file.
- Explicit distinction between level adjustment and AI restoration.

**Important:** peak normalization is not denoising, declipping, source separation, mastering, or generative restoration. Those capabilities will be added as separately tested processing modules.

## Development

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn melora_api.main:app --reload
```

OpenAPI documentation is available at `/docs`.

Run tests:

```bash
pytest
```

## API

- `GET /health` — service status.
- `POST /v1/analyze` — analyze an uploaded audio file.
- `POST /v1/restore/level` — create a new WAV with conservative peak normalization.

## Safety and file handling

The API validates supported input types and size limits, uses temporary processing files, and never overwrites the uploaded source. Production deployment still requires authentication, private object storage, malware scanning, quotas, retention controls, and a reviewed licensing/model policy.

## Architecture direction

The engine is organized around replaceable processing components. Future denoising, declipping, stem separation, instrument-aware restoration, and mastering modules must pass listening tests and objective regression checks before being presented as production features.

## License

No open-source license has been selected yet. All rights are reserved by default until the project owner makes an explicit licensing decision.
