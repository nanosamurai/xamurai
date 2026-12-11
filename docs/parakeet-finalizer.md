# Parakeet final track

The `parakeet` final track runs NVIDIA Parakeet TDT 0.6B v3 Q8 and embedded
Sortformer v2 through the same pinned NeMo-Speech.cpp C ABI as Nemotron.
It reuses the existing finalizer Kafka/storage loop and `SessionTranscript`.
No additional ASR server, Python ML framework, alignment model, topic or database
schema is needed. Each worker keeps one recognizer warm. Independent recordings
can share native GPU work. Each recognition call creates its own decoder and speaker state.

The same pipeline also supports [semi-batch refinement](parakeet-refinement.md)
through a separate entrypoint and consumer group.

Build from Xamurai:

```sh
docker buildx bake --load parakeet-finalizer
```

The image uses `parakeet_worker/Dockerfile.finalizer` and the shared native base.
Run `python -m parakeet_worker.finalizer` to consume
`recordings.finished`. The image defaults `FINALIZER_TRACK_ID=parakeet`, with
consumer group `finalizer.parakeet`; replicas of that track share the group.
Each finalizer processes one recording at a time by default. Set `PARAKEET_MAX_INFLIGHT` (1–8) to override this. Two single-call finalizers had the lowest p95 in the local full-recording test. Each replica loads its own model pair.

`PARAKEET_GPU=0` selects the GPU (`-1` permits CPU). Existing Kafka, recording
storage and tracing environment variables apply. Final model metadata is
`nvidia/parakeet-tdt-0.6b-v3`. Different tracks retain the same source audio;
multiple final tracks still require `store_recording=true`.

## Scope and artifacts

Input is the recorder's mono 16 kHz WAV. Parakeet detects its own language;
the session language remains metadata and does not constrain recognition.
Native word timestamps populate existing segment/word fields. Adjacent words
are grouped by speaker, splitting gaps longer than one second. Sortformer
supports at most four anonymous speakers per recording, labelled `SPEAKER_00`
through `SPEAKER_03`; zero/unassigned native tags remain unknown. This track
does not perform enrolled-speaker matching. Sortformer retains state throughout
each recording, including native ASR splits for long inputs.

| Artifact | Revision | SHA-256 |
| --- | --- | --- |
| `nvidia/parakeet-tdt-0.6b-v3`, `parakeet-tdt-0.6b-v3.q8_0.gguf` | `541d1f99c6b0c3cd0b11a95167540bb8edefd82b` | `e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e` |
| Sortformer v2 Q8 | See [the shared Sortformer pins](nemotron-sortformer.md) | Verified before loading |

NeMo-Speech.cpp remains pinned to `4f9676226f667d14608487df744f375db87127f8`.
The finalizer sets the FastConformer encoder's offline attention window to 256
frames on each side for the whole recording, following [NVIDIA's long-form
configuration](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#transcribing-long-form-audio).
The small [native patch](../nemo_speech_native/offline-attention.patch) exposes
the existing encoder setting through the C ABI's size-checked model config.
Both published model files retain their original revision and digest checks.
Warm read-only model caches work as before. Each recording has one decoder
and one independent Sortformer speaker state. Refinement uses the GGUF's
trained attention defaults for its short windows.
Both model artifacts use CC BY 4.0; attribution is in NOTICE. Downloads require
no HF token, execute no model-repository code, and use immutable revisions and
content hashes. The worker runs as UID 10003, publishes no host ports and disables
HF telemetry. It publishes before committing input; inference/download failures
leave work for replay. Temporary recording downloads are removed after each job.

The whole waveform is loaded into memory; inference also needs model workspace.
Qualification on short recordings does not establish unlimited recording capacity.
Deployment memory and concurrency budgets must include both models and audio.

## Whole-recording regression

Full attention on the original Q8 model repeatedly produced a successful but
incomplete transcript for the 175.16 s synthetic cardiology recording. Input
audio remained intact. The greedy TDT decoder selected blank tokens through
the closing six spoken turns. NVIDIA's original FP32 model reproduced that
ending with full attention. The bounded-attention configuration recovered
the closing exchange. The separate 149.43 s marketing recording provides a
second independent speaker and content check.

Lightweight PR tests check which native settings each entrypoint selects and
that the coverage check rejects missing content. Before publishing the Parakeet
finalizer, the image workflow runs both [complete demo recordings](demo-conversations.md)
through the candidate finalizer entrypoint on CPU. Only Kafka delivery is replaced
by the fixture loop. The check requires a closing phrase, a final word within
2 s of the last scripted word, diarized output, whole-file word error at most
10%, and word error at most 15% for the six closing turns. It scores against
the known scripts. Production audio may legitimately end in silence.

Run the same CPU gate locally with BuildKit and access to the pinned public
model downloads on the first run:

```sh
docker buildx bake parakeet-finalizer --set parakeet-finalizer.target=coverage
```

The build cache stores verified models. Fixtures and test outputs stay outside
the published image. Model changes, timing changes and runtime upgrades should
also be qualified against additional languages, long pauses and overlapping
speakers on the target GPU.

## Validation

`tests/test_parakeet_finalizer_integration.py` exercises real speech, word timing,
speaker labels, repeated independent recordings, silence, empty input and rejected
stereo input inside the native image. The Community Edition repository owns the
real Compose smoke, including recorder, both final tracks, Kafka, Postgres and
HTTP playback. See `nanosamurai/docs/parakeet-finalizer.md` for invocation and
the deployment repository's spike evidence. No synthetic inference is used there.
