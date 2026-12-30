# Melora hybrid AI engine architecture

## Product contract

Melora must report the actual engine used for each operation. A neural model is never presented as a general-purpose music restoration model when it only handles speech. Every operation writes a new output and leaves the source unchanged.

## Current neural capability

### Hush speech enhancement
- Runtime: `deepfilternet-rs` (MIT-licensed Python/Rust runtime).
- Weights: Hush model weights are distributed under Apache-2.0.
- Task: speech and voice noise suppression.
- Input: mono or stereo PCM supported by the current adapter; each channel is processed independently.
- Model rate: 16 kHz; Melora resamples in and back to the source rate.\n- Current server duration limit: 3 minutes per file to protect the free-tier instance.
- Output: 24-bit PCM WAV at the original sample rate and channel count.
- Current package maturity: alpha. The bundled model/runtime must pass listening and regression tests before being called production-grade.
- Known boundary: not a full-mix music denoiser, not vocal/instrument separation, not declipping, and not video dialogue separation.

## Capability routing

| User intent | Current route | State |
|---|---|---|
| Speech / voice noise suppression | Hush neural model | Integrated; validate on real recordings |
| General music noise cleanup | Conservative STFT spectral gate | Experimental DSP fallback |
| Peak level adjustment | Peak normalizer | Available; not restoration |
| Vocals / drums / bass / instrument stems | Dedicated music source-separation model | Not integrated |
| Music declipping / repair | Music restoration model | Not integrated |
| Lossy-audio bandwidth restoration | Dedicated bandwidth-extension model | Not integrated |
| Video dialogue/music separation | Video-aware speech/music models | Not integrated |
| Video soundtrack denoise | FFmpeg `afftdn` | Experimental DSP |

## Next model integrations

1. **Music source separation:** evaluate current model families through the PyMSS inference ecosystem. Test vocals, drums, bass and accompaniment independently. Compare against licensed reference stems; test bleed, transient smearing and stereo image. Do not make piano/guitar stem promises until they pass.
2. **Music-safe denoising:** evaluate a full-band music denoiser separately from speech models. Preserve cymbals, reverb tails, breaths, bass attacks and stereo ambience.
3. **Declipping and restoration:** select models with explicit weights/code licenses and clean-reference evaluation. Never fabricate missing detail without a clearly labelled generative mode.
4. **Video audio:** demux audio, classify dialogue/music/effects, process separate stems, then remux while copying the original video stream. Verify duration, timestamps, frame count and A/V sync.
5. **Melora model router:** choose models by media type and user intent; keep model loading lazy; enforce duration/size limits; expose model name, version, method, warnings and processing time in the job result.

## Deployment and quality gates

- The Hush adapter is installed by the Docker build using the `ai-speech` extra. The standard development install remains lightweight unless the extra is selected.
- The free Render instance may not have enough CPU/RAM for long recordings or concurrent AI jobs. Keep jobs bounded and do not increase public limits without measurements.
- Do not silently fall back from AI to DSP. If AI is unavailable, say so and let the user choose the experimental DSP path.
- Add authenticated job ownership, request throttling, upload quotas, temporary-file cleanup, and privacy/retention controls before unrestricted public launch.
- Validate using consented or licensed speech and music, synthetic degradation tests, level-matched blind listening, and regression checks for duration, channel count, sample rate, clipping and stereo correlation.
- No method is called professional-grade until it passes the quality protocol in `QUALITY_PROTOCOL.md`.

## Truthful status reporting

`GET /v1/ai/status` is the source of truth for installed capabilities. An unavailable model must remain unavailable in the interface. Planned capabilities are not listed as active engines.
