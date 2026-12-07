# Test audio provenance

`test_cs.wav` is a short Czech-language recording made by a Xamurai
maintainer. The speaker has explicitly approved its public distribution under
this repository's Apache-2.0 license for automated transcription,
diarization, speaker-enrollment, and end-to-end testing.

The recording is test data only. Do not replace it with customer audio or
other recordings without documented rights and speaker consent.

`test_en.wav` is synthetic English speech generated locally on 2026-09-19
with Windows System.Speech, Microsoft David Desktop, default rate, mono
16 kHz PCM16. It contains no human recording or personal information. Text:

> Today we are testing the recording player. Each spoken word should light up at
> the right moment. Can you follow the sentence as the audio plays? The first
> sentence ends here. After a short pause, a new sentence begins. Clear timing
> helps us review a recording without losing our place. Please check the words,
> the speaker labels, and the punctuation. This sample contains no personal
> information.

`demo-conversations/` holds two synthetic English conversations with reference
JSON files: `cardiology-consultation.wav` and `go-to-market-call.wav`.
Kokoro-82M (`hexgrad/Kokoro-82M`, revision
`f3ff3571791e39611d31c381e3a41a3af07b4987`) generated the speech from the
scripts in `utilities/demo_conversations/scripts/`. The model weights and the
voices `af_heart`, `am_michael`, `bf_emma` and `bm_george` are licensed under
Apache-2.0, which allows public use of the generated audio. The scripts are
fictional. The recordings contain no real voice, person, patient or company.
See [demo conversations](../../docs/demo-conversations.md).
