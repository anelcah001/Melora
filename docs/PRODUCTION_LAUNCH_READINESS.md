# Melora production launch readiness

This document separates implemented prototype functionality from requirements for a safe public launch.

## Implemented in the repository

- Responsive browser studio and installable PWA shell.
- FastAPI backend with health, analysis, measured comparison, level adjustment and experimental stationary-noise endpoints.
- Optional DeepFilterNet-RS/Hush neural speech enhancement path. This is speech/voice enhancement, not full-mix music restoration.
- Experimental FFmpeg video soundtrack denoising path that copies the video stream.
- Chunked video upload path with a 200 MB total server-side cap (5 MB chunks), six-hour abandoned-session expiry and an explicit cancellation endpoint. The browser studio can cancel an active transfer or processing request and asks the server to remove its unfinished session. The legacy one-request `/v1/video/restore-audio` endpoint remains capped at 50 MB; the browser studio uses the chunked endpoint for video restoration. Audio uploads remain capped at 50 MB.
- Regression tests and GitHub Actions workflow.
- Original uploads are processed to separate output files; source files are not intentionally overwritten.

## Not approved for unrestricted public launch

- No user authentication or ownership-aware authorization.
- No durable per-user quotas, abuse controls or billing.
- No production-grade private object storage or user deletion controls.
- No complete privacy notice, retention schedule, consent flow or incident process.
- Temporary-file cleanup and job isolation need production review and load testing.
- Existing Render service: https://melora-studio.onrender.com (`melora-studio`). The user successfully tested a prior deployed build on 2026-12-30, including a functioning restoration workflow whose quality still needed improvement.
- Latest available public inspection on 2027-01-02 found the existing Render service responding on `/` and `/health`, with live backend version `0.3.0`. Its OpenAPI document exposed the legacy analysis, level, noise, compare and chunked-video routes; `/v1/ai/status` and `/v1/ai/restore/speech` were not present on that live build. The repository is at `0.4.0`, so the live service is behind `main`. Render dashboard logs and the exact deployed commit still require authenticated inspection.
- The Render Blueprint currently has automatic deployment disabled, so updates require a deliberate deployment through the existing Render service.
- Neural music restoration, full-mix denoising, declipping and stem separation are not integrated. SonicMaster is only a candidate: its upstream reference requires Python 3.13 and the separate Stability AI Community-Licensed Stable Audio Open VAE, so it is not a drop-in or cleared commercial dependency.
- Speech AI and experimental DSP require listening tests on consented music and voice samples before quality claims.
- Android delivery is currently a PWA; there is no signed native APK in this repository.

## Required launch gates

1. Add authentication and authorization before exposing upload/processing endpoints publicly.
2. Add per-account rate limits, file quotas, job concurrency limits and abuse monitoring.
3. Use private object storage with short-lived download links and reliable deletion/retention enforcement.
4. Add explicit privacy, consent, retention and acceptable-use terms.
5. Harden file validation and media decoding in an isolated worker; test malformed and adversarial media.
6. Add operational monitoring, error reporting, backups and documented incident response.
7. Test the deployed service on real Android devices and supported browsers.
8. Run a listening-based evaluation suite for speech, vocals, bass, guitar, drums and full mixes.
9. Audit licenses for all code, runtime packages, model implementations, weights and datasets.
10. Verify deployment, health checks, resource limits and recovery before announcing availability.

## Current release recommendation

Keep the service private or in a controlled test environment until the security, privacy, quota and deployment gates above are satisfied. Do not invite the public to upload sensitive or valuable recordings yet.

Melora must not market experimental spectral filtering or speech enhancement as studio-grade restoration of complete musical mixes.
