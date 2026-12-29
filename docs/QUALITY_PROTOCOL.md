# Melora audio quality protocol

Melora must not equate a changed waveform with an improved recording. Every restoration method is evaluated separately by source type and failure mode.

## Required test material

Maintain licensed or user-consented test recordings covering:
- Spoken and sung vocals, including breaths and sibilants.
- Electric bass with sustained notes, fingerstyle and pick attacks.
- Clean and overdriven electric guitar.
- Acoustic guitar, piano and keyboards.
- Drum transients, cymbals and room ambience.
- Full mixes with dense arrangements.
- Field recordings with wind, traffic and handling noise.

Include clean references and controlled degradations where possible: broadband hiss, mains hum, clicks, clipping, codec artefacts and reverberation.

## Evaluation procedure

1. Keep the source file immutable and record its checksum.
2. Record format, sample rate, channel layout and measured input diagnostics.
3. Run a documented method at a stated strength.
4. Confirm output duration, alignment, sample rate and channel count.
5. Check for clipping, pumping, transient smearing, metallic artefacts, lost breaths, weakened bass attacks, phase changes and damaged ambience.
6. Conduct level-matched blind A/B listening. Do not let louder output win by default.
7. Compare against the clean reference for synthetic tests, but do not use objective metrics as a substitute for listening.
8. Publish limitations and failure cases with the result.

## Acceptance gates

A method cannot be called production-ready until it:
- Passes deterministic regression tests.
- Preserves the original and produces reproducible output.
- Has documented model/code/weight/data licenses.
- Is evaluated on multiple musical sources, not only speech.
- Has no unacceptable regression in transient or tonal preservation.
- Reports uncertainty and known limitations honestly.

## Current implementation status

The current stationary-noise method is an experimental STFT spectral gate using a user-specified noise-only profile. It is not an AI model and is not suitable for all music. The API's diagnostics are measurement-based flags, not a quality score or automatic restoration prescription.
