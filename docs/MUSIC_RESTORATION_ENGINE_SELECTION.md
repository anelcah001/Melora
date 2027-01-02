# Music restoration engine selection

Updated: 2027-01-02

## Decision

Melora's next music-engine prototype should evaluate **SonicMaster** first, behind a replaceable model adapter. It is the closest match found to Melora's broad full-mix goals: its model card describes text-conditioned or automatic restoration/mastering for reverb, distortion, clipping, tonal balance, dynamics and stereo width. Its published Hugging Face model card declares Apache-2.0. The published checkpoint is 0.9B parameters in F32 and is not hosted by Hugging Face Inference Providers, so it must not be assumed to run economically on a small CPU-only web instance.

Sources:
- https://huggingface.co/amaai-lab/SonicMaster
- https://arxiv.org/abs/2508.03448

This is a **candidate for controlled evaluation**, not an integrated or approved production dependency. Before shipping, verify the exact code repository, model-card and weight licence files, notices, model input/output contract, sample rate, context length, VRAM/RAM requirements, and redistribution obligations. Benchmark a pinned revision and checksum.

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

As of this update, Melora's API still reports full-mix music restoration as unavailable. The current stationary-noise path is experimental DSP; the optional neural path is speech-focused. No candidate model above has been integrated, benchmarked on Melora's own licensed test set, or approved for production. Do not expose a "Studio AI music restoration" claim until those steps pass.
