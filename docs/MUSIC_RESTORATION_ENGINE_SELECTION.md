# Music restoration engine selection

Updated: 2027-01-02

## Decision

Melora's next music-engine prototype should evaluate **SonicMaster** first, behind a replaceable model adapter. It is the closest match found to Melora's broad full-mix goals: its model card describes text-conditioned or automatic restoration/mastering for reverb, distortion, clipping, tonal balance, dynamics and stereo width. Its published Hugging Face model card declares Apache-2.0. The published checkpoint is 0.9B parameters in F32 and is not hosted by Hugging Face Inference Providers, so it must not be assumed to run economically on a small CPU-only web instance.

Sources:
- https://huggingface.co/amaai-lab/SonicMaster
- https://arxiv.org/abs/2508.03448

This is a **candidate for controlled evaluation**, not an integrated or approved production dependency. The upstream repository currently specifies Python 3.13 for inference, whereas Melora's API is currently built for Python 3.11+. Its reference inference loads the separate `stabilityai/stable-audio-open-1.0` Oobleck VAE, so the Apache-2.0 SonicMaster model-card label does not by itself clear every runtime dependency for commercial use. That VAE is governed by Stability AI's Community License: the published terms allow qualifying commercial use below USD $1 million annual revenue but require registration, compliance with the licence and attribution/notice obligations when distributing the materials; above that threshold a separate Enterprise licence is required. Review the exact current terms and eligibility before integrating or distributing it. The model card reports 0.9B F32 parameters, and Hugging Face currently says it is not deployed by an Inference Provider. Before shipping, verify exact code/model/weight/VAE licence files, notices, model input/output contract, sample rate, context length, VRAM/RAM requirements, and redistribution obligations. Benchmark a pinned revision and checksum.

## Supporting specialist models

### Apollo

Apollo is a promising specialist for codec damage, particularly low-bitrate MP3 artefacts. It is not a general-purpose denoiser for traffic, room noise, hum or clipping. Its model card declares CC BY-SA 4.0, which creates attribution and share-alike obligations that need legal review before use in a commercial hosted product.

Source: https://huggingface.co/JusperLee/Apollo

### NVIDIA Audio-to-Audio Schrödinger Bridges (A2SB)

A2SB targets high-resolution music bandwidth extension and inpainting, and its authors describe training on permissively licensed music subsets. However, the repository states that both model and code are under NVIDIA non-commercial terms. It is therefore **not suitable for Melora's commercial product without a separate licence from NVIDIA**.

Source: https://github.com/NVIDIA/diffusion-audio-restoration

### UFormer Music Source Restoration

The published UFormer repository explicitly says its released checkpoints are baseline models and are not intended as production-ready solutions. Do not treat them as a shortcut to studio-quality restoration.

Source: https://github.com/yongyizang/music-source-restoration

## Upstream implementation constraints

The public SonicMaster repository's inference script loads a TangoFlux model from its own configuration and safetensors checkpoint, then loads `AutoencoderOobleck` from `stabilityai/stable-audio-open-1.0`. The VAE's Community License permits qualifying commercial use below the published USD $1 million annual-revenue threshold, subject to registration and other conditions; it is not an unrestricted Apache dependency. It converts input to stereo 44.1 kHz and uses 30-second chunks with 10-second overlap. Its README specifies Python 3.13. This is not a drop-in dependency for Melora's current Python 3.11 API. A separate inference worker/container or a compatible pinned environment is required, followed by real memory/latency tests. Do not download or vendor the 3.45 GB checkpoint or gated VAE into the API image before licence, access and deployment-cost decisions.

## Integration architecture

Keep the existing FastAPI service and browser/PWA client. Add a provider-neutral interface with explicit capability reporting:

- `analyze(input)`: inspect format, duration, sample rate, channels, clipping and peak level.
- `restore(input, profile, strength)`: return a new file plus a machine-readable processing report.
- `capabilities()`: report installed model, supported tasks, sample rates, max duration and actual availability.
- Preserve stereo unless a chosen model explicitly requires mono and a validated stereo reconstruction path is used.
- Process long tracks in overlapping windows only if the model supports it; crossfade overlaps and regression-test boundary artefacts.
- Keep input untouched; never silently upsample or claim recovered information that was not present.
- Match loudness before A/B comparisons so louder does not automatically sound "better".

## Acceptance tests before calling this AI music restoration

Use licensed/consented music and the same source mixes across clean and degraded pairs. Include vocals, bass guitar, acoustic/electric guitars, keyboards, drums, dense mixes and quiet passages. Degradations should include MP3/AAC compression, broadband hiss, hum, clipping, room reverb and bandwidth limitation.

Required gates:
1. Audio decodes and re-encodes without duration, channel or synchronization errors.
2. No NaN/Inf samples, unexpected silence, or clipping introduced by processing.
3. Level-matched blind listening against both original and reference-clean mix.
4. Preserve bass transients, kick/snare attacks, vocal consonants, cymbal texture, stereo image and ambience.
5. Report objective metrics where meaningful, but never substitute a single metric for listening tests.
6. Test CPU/GPU memory, latency, maximum track length and concurrency on the actual deployment hardware.
7. Record model revision, checksum, inference settings and processing report for reproducibility.

A model is not production-ready just because a demo runs or a paper reports good benchmark results.

## Current Melora status

As of 2027-01-02, Melora's API and studio include a provider-neutral authenticated worker adapter, a dedicated full-mix endpoint and live worker status reporting. The SonicMaster model itself is not loaded in the main Render service and no GPU worker is connected. The current stationary-noise path is experimental DSP; the optional neural path is speech-focused. SonicMaster has not been benchmarked on Melora's licensed test set or approved for production. The worker integration contract is documented in `docs/MUSIC_AI_WORKER_DEPLOYMENT.md`. Do not expose AI music restoration as available until the worker health check confirms loaded weights and listening gates pass.
