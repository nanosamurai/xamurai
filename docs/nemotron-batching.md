# Nemotron streaming batches

Set `RT_SERVING_MAX_SESSIONS=4` on a Nemotron realtime container to admit four
independently stateful streams and enable native cross-stream microbatching.
In NanoSamurai Community Compose the corresponding `.env` setting is
`NEMOTRON_RT_SERVING_MAX_SESSIONS=4`. Recreate the service after active
recordings finish. One slot is the default.

The shared recognizer sets the maximum native batch width and cache arena size
to the admission limit. It configures a 2 ms queue delay budget, a queue depth
of `max(4, 2 × slots)` and a 1 ms ingress cohort delay setting. The encoder
groups compatible audio work. Predictor and joint operations group compatible
decoder states. Width changes from step to step. Adding a container loads a
second model and starts a separate batcher.

## Local GPU qualification

The probe compared one slot with four on a GeForce RTX 5090 Laptop GPU (24 GB,
driver 621.14). It used the Community Q8 Nemotron 3.5 streaming 0.6B image
`sha-c3b6ee476908f7b0b13ba88a295b3b260e404863`, right context 6 (560 ms),
native VAD enabled and speaker labels disabled. It replayed four distinct ten-second
excerpts from the synthetic cardiology and go-to-market conversations, starting
at 0 and 25 seconds in each. Four separate threads pushed 100 ms chunks at
synchronized arrivals to exercise compatible work.

| Recognizer | Graph input | Width 1 | Width 2 | Width 3 | Width 4 |
| --- | --- | ---: | ---: | ---: | ---: |
| One slot, four successive clips | Encoder | 80 | 0 | 0 | 0 |
| One slot, four successive clips | RNN-T decoder | 628 | 0 | 0 | 0 |
| Four slots, four simultaneous clips | Encoder | 3 | 1 | 1 | 18 |
| Four slots, four simultaneous clips | RNN-T decoder | 384 | 67 | 6 | 23 |

Both encoder runs processed 80 stream items. The four-stream run grouped them
into 23 graph input uploads. Each final transcript matched its own scalar
control after case and punctuation normalization (27, 30, 25 and 25 words).
A second run also produced 18 four-stream encoder inputs and identical final words.
Agreement with the control measures stream isolation and output stability.
The run did not measure WER against a reference, wall-clock throughput, or
Sortformer capacity. Batch mixes vary with hardware and arrival timing.

## Repeat the probe

Use the Xamurai checkout and a local Docker Engine with NVIDIA GPU support.
Start Nemotron once using Community Compose to populate its pinned model
cache. If the project uses a different volume, set
`NEMOTRON_MODEL_CACHE_VOLUME` to that named volume for these commands.
The compile step builds a small observer. The verify step mounts it read-only
inside the shipping image and runs its native Python backend.

```sh
docker compose -p nemotron-batch-check -f tests/nemotron_batching/compose.yaml run --rm --no-deps compile
docker compose -p nemotron-batch-check -f tests/nemotron_batching/compose.yaml run --rm --no-deps verify
docker compose -p nemotron-batch-check -f tests/nemotron_batching/compose.yaml down -v
```

The probe checks the actual slot-index upload sizes at the GGML backend. The
encoder supplies two int32 columns with one cache slot per selected stream.
The RNN-T stage supplies one int32 column shared by several decoder paths.
The observer counts uploads by width and forwards each call to the original
implementation unchanged. It never reads audio, model tensors or transcripts.
The test compares final words in memory and prints counts and agreement only.
Both containers run without networking. Audio fixtures and the external model
cache are mounted read-only. Source layouts are pinned in the
[encoder](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/4f9676226f667d14608487df744f375db87127f8/src/asr/encoder/cache_aware_encoder.cpp)
and [decoder](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/4f9676226f667d14608487df744f375db87127f8/src/asr/model.cpp).
