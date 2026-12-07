# Demo conversations

Two synthetic English conversations support product screenshots, demos and
end-to-end tests. Each one has a WAV file and a reference JSON file in
`tests/data/demo-conversations/`.

The [nanosamurai repository](https://github.com/nanosamurai/nanosamurai) has
copies of both recordings and a replay tool. The tool streams a recording into
a running stack and compares the transcripts with the reference. See
[demo conversations](https://github.com/nanosamurai/nanosamurai/blob/master/docs/demo-conversations.md)
there.

| Recording | Speakers and Kokoro voices | Length |
| --- | --- | --- |
| `cardiology-consultation` | Cardiologist `af_heart`, patient `am_michael` (American English) | 2 min 55 s |
| `go-to-market-call` | Head of marketing `bf_emma`, head of sales `bm_george` (British English) | 2 min 29 s |

The cardiology consultation has a history, a short spoken examination, test
results and a plan. It uses specialist terms such as paroxysmal atrial
fibrillation, CHA₂DS₂-VASc score, NT-proBNP, transthoracic echocardiogram and
coronary CT angiography. It ends with the tests ordered, the medication changes
and a follow-up date. The go-to-market call reviews ARR, pipeline, win rate,
churn and customer acquisition cost by region. It agrees on a price change and
campaign dates, and ends with action items that have owners and due dates.
Both conversations contain spoken numbers, doses and percentages.

All people, products, companies and figures are fictional. The scripts contain
no real patient data or identifiers.

## How the recordings are made

The speech is synthetic. [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
generates it from the scripts. The weights are licensed under Apache-2.0, which
allows public use of the generated audio. The generator pins the model revision
`f3ff3571791e39611d31c381e3a41a3af07b4987` and uses the `kokoro` package 0.9.4.

The generator does the following for each script:

1. It synthesizes each turn with the speaker's voice and trims the silence at
   both ends.
2. It joins the turns with pauses of 0.3 to 0.8 seconds. The pauses come from
   the script's fixed random seed.
3. It resamples the audio from 24 kHz to 16 kHz.
4. It sets the loudness to -23 LUFS (EBU R128). The peak stays at or below
   -1 dBFS, so a recording with a loud peak can end up about 1 dB quieter.
5. It writes a 16 kHz mono 16-bit PCM WAV file. This is the format that
   `/ws/audio` ingests.
6. It writes the reference JSON file.

The output is reproducible. The same image and scripts give byte-identical files.

The reference JSON file contains the title, language, TTS model and revision,
the speakers (ID, name, role and voice), sample rate, duration in seconds,
the checked terms, and the segments. Each segment has a speaker ID, start and end
times in seconds, and the canonical text. The times come from the actual turn
positions in the WAV file.

## Files

| Path | Content |
| --- | --- |
| `utilities/demo_conversations/scripts/*.yaml` | Script sources |
| `utilities/demo_conversations/generate.py` | Generator |
| `utilities/demo_conversations/Dockerfile` | CPU-only image with Kokoro and its dependencies |
| `utilities/demo_conversations/requirements.in` | Direct dependencies |
| `utilities/demo_conversations/requirements.txt` | All dependencies, pinned with hashes |
| `tests/data/demo-conversations/*.wav`, `*.json` | Generated recordings and reference files |

## Script format

```yaml
id: cardiology-consultation
title: "Demo: cardiology consultation"
language: en
seed: 1101
speakers:
  - id: doctor
    name: Dr. Ines Halloran
    role: Cardiologist
    voice: af_heart
tts:
  "142 over 88": "one forty-two over eighty-eight"
  apixaban: "[apixaban](/əpˈɪksəbˌæn/)"
terms:
  - "apixaban"
turns:
  - doctor: "Blood pressure is 142 over 88, ..."
```

- `turns` holds the canonical text. It is the reference transcript. Each turn
  has one speaker ID and its text. Measurements use digits, as most speech
  models write them.
- `tts` changes only the text that Kokoro reads. A key matches whole words in
  the turns. A value is a spoken form or a phoneme override in the misaki
  format `[word](/phonemes/)`.
- `terms` lists domain terms and numbers. The nanosamurai replay tool reports
  the terms that a transcript does not contain.
- `voice` selects a Kokoro voice. Voices that start with `a` use American
  English pronunciation, and voices that start with `b` use British English.
  [VOICES.md](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md)
  lists the voices and their quality grades.

The generator stops with an error when a `tts` key or a term does not occur in
the turns, or when a recording is longer than 3 minutes.

The scripts use these pronunciation overrides:

| Script | Canonical text | Kokoro input |
| --- | --- | --- |
| Cardiology | `142 over 88` | `one forty-two over eighty-eight` |
| Cardiology | `158` | `one fifty-eight` |
| Cardiology | `CHA₂DS₂-VASc` | `/ʧˈædz tˈu vˈæsk/` ("chads two vasc") |
| Cardiology | `apixaban` | `/əpˈɪksəbˌæn/` |
| Cardiology | `Atorvastatin` | `/ətˌɔɹvəstˈætɪn/` |
| Cardiology | `metformin` | `/mɛtfˈɔɹmɪn/` |
| Cardiology | `Ramipril` | `/ɹˈæmɪpɹɪl/` |
| Cardiology | `Troponin` | `/tɹˈOpənɪn/` |
| Go-to-market | `logos` | `/lˈQɡQz/` |

## Regenerate the recordings

Run the commands from the repository root in PowerShell. Build the image once:

```powershell
docker build -t nanosamurai-demo-tts:local utilities/demo_conversations
```

Then regenerate both recordings with one command:

```powershell
docker run --rm -v nanosamurai-demo-tts-hf-cache:/home/tts/.cache/huggingface -v "${PWD}/utilities/demo_conversations:/app:ro" -v "${PWD}/tests/data/demo-conversations:/out" nanosamurai-demo-tts:local --out /out
```

In Git Bash, run `export MSYS_NO_PATHCONV=1` first and use `$(pwd -W)` in place
of `${PWD}`. Add `--only <id>` to regenerate one script.

The first run downloads the model and the voices (about 330 MB) into the
`nanosamurai-demo-tts-hf-cache` volume. Later runs use the cache. Synthesis
runs on the CPU and needs no GPU.

To check the pronunciation without writing files, print the Kokoro input and
phonemes of each turn:

```powershell
docker run --rm --network none -v "${PWD}/utilities/demo_conversations:/app:ro" nanosamurai-demo-tts:local --phonemes
```

The image contains only dependencies. The run command mounts the generator and
scripts read-only, so script changes need no rebuild. The container runs as a
non-root user and publishes no ports.

### Update the dependencies

Edit `requirements.in`. Then compile `requirements.txt` in a temporary
container. Set `--exclude-newer` to a date at least two weeks back:

```powershell
"uv==0.13.7 --hash=sha256:2c9bdc4a872b60a93c5f26c0791089ea11585a4f9d3b3c017d78eb8487505e25" | Set-Content -Encoding ascii .tmp\uv-requirements.txt
docker run --rm -v "${PWD}/utilities/demo_conversations:/work" -v "${PWD}/.tmp/uv-requirements.txt:/uv-requirements.txt:ro" -w /work python:3.12.16-slim-trixie@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b sh -c "pip install -q --require-hashes -r /uv-requirements.txt && uv pip compile requirements.in --generate-hashes --python-version 3.12 --python-platform x86_64-manylinux_2_28 --exclude-newer 2026-11-12T00:00:00Z --no-header -o requirements.txt"
```

Rebuild the image and regenerate the recordings afterwards. The image supports
`linux/amd64` only, because `requirements.txt` pins the x86-64 CPU wheel of
PyTorch.

## Provenance

[Test audio provenance](../tests/data/README.md) records the source and licence
of the recordings.
