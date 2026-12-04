"""Generate the synthetic demo conversations with Kokoro-82M.

Reads every script in scripts/*.yaml. For each script, writes <id>.wav
(16 kHz mono 16-bit PCM) and <id>.json (reference transcript with turn
timings) to --out. Runs in the Docker image from this folder; see
docs/demo-conversations.md.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

import kokoro
import numpy as np
import pyloudnorm
import soundfile
import torch
import yaml
from huggingface_hub import snapshot_download
from kokoro import KModel, KPipeline
from scipy.signal import resample_poly

REPO_ID = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
MODEL_FILE = "kokoro-v1_0.pth"
MODEL_LICENSE = "Apache-2.0"

TTS_RATE = 24000
OUT_RATE = 16000
LEAD_IN_S = 0.5
TAIL_S = 1.0
PAUSE_RANGE_S = (0.3, 0.8)
CHUNK_GAP_S = 0.15
TRIM_THRESHOLD_DBFS = -50.0
TRIM_MARGIN_S = 0.03
TARGET_LUFS = -23.0  # EBU R128
PEAK_LIMIT_DBFS = -1.0
MAX_DURATION_S = 180.0

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"


def load_script(path: Path) -> dict:
    script = yaml.safe_load(path.read_text(encoding="utf-8"))
    speakers = {speaker["id"]: speaker for speaker in script["speakers"]}
    for speaker in speakers.values():
        if speaker["voice"][0] not in "ab":
            raise ValueError(f"{path.name}: {speaker['voice']} is not an English voice")
    turns = []
    for item in script["turns"]:
        if len(item) != 1:
            raise ValueError(f"{path.name}: each turn needs exactly one speaker: {item}")
        ((speaker, text),) = item.items()
        if speaker not in speakers:
            raise ValueError(f"{path.name}: unknown speaker {speaker!r}")
        turns.append((speaker, " ".join(str(text).split())))
    canonical = " ".join(text for _, text in turns)
    missing = [term for term in script.get("terms", []) if term not in canonical]
    if missing:
        raise ValueError(f"{path.name}: terms not found in the turns: {missing}")
    script["speakers"] = speakers
    script["turns"] = turns
    return script


def tts_inputs(script: dict) -> list[str]:
    """Apply the script's `tts` replacements. The canonical text does not change."""
    replacements = script.get("tts") or {}
    texts = [text for _, text in script["turns"]]
    if not replacements:
        return texts
    keys = sorted(replacements, key=len, reverse=True)
    pattern = re.compile("|".join(rf"(?<![\w-]){re.escape(key)}(?![\w-])" for key in keys))
    used: set[str] = set()

    def replace(match: re.Match) -> str:
        used.add(match.group(0))
        return str(replacements[match.group(0)])

    texts = [pattern.sub(replace, text) for text in texts]
    unused = set(replacements) - used
    if unused:
        raise ValueError(f"{script['id']}: tts keys not found in any turn: {sorted(unused)}")
    return texts


def trim(audio: np.ndarray) -> np.ndarray:
    """Remove near-silence at both ends, so that pauses and timings are exact."""
    loud = np.flatnonzero(np.abs(audio) > 10 ** (TRIM_THRESHOLD_DBFS / 20))
    if loud.size == 0:
        raise ValueError("Kokoro returned silence")
    margin = int(TRIM_MARGIN_S * TTS_RATE)
    return audio[max(0, loud[0] - margin): loud[-1] + margin + 1]


def silence(seconds: float) -> np.ndarray:
    return np.zeros(round(seconds * TTS_RATE), dtype=np.float32)


def synthesize(pipeline: KPipeline, voice: str, text: str, speed: float) -> np.ndarray:
    pieces = []
    for result in pipeline(text, voice=voice, speed=speed, split_pattern=None):
        if result.audio is None:
            continue
        if pieces:
            pieces.append(silence(CHUNK_GAP_S))
        pieces.append(trim(result.audio.numpy().astype(np.float32)))
    if not pieces:
        raise ValueError(f"No audio for: {text}")
    return np.concatenate(pieces)


def normalize(audio: np.ndarray) -> tuple[np.ndarray, float]:
    """Set the integrated loudness to TARGET_LUFS. Use less gain if the peak would pass the limit."""
    meter = pyloudnorm.Meter(OUT_RATE)
    gain_db = TARGET_LUFS - meter.integrated_loudness(audio)
    peak_db = 20 * math.log10(float(np.max(np.abs(audio)))) + gain_db
    gain_db -= max(0.0, peak_db - PEAK_LIMIT_DBFS)
    audio = audio * 10 ** (gain_db / 20)
    return audio, meter.integrated_loudness(audio)


def print_phonemes(script: dict) -> None:
    pipelines = {code: KPipeline(lang_code=code, repo_id=REPO_ID, model=False) for code in "ab"}
    for index, ((speaker_id, _), spoken) in enumerate(zip(script["turns"], tts_inputs(script))):
        pipeline = pipelines[script["speakers"][speaker_id]["voice"][0]]
        phonemes = " | ".join(r.phonemes for r in pipeline(spoken, split_pattern=None))
        print(f"[{index:02d} {speaker_id}] {spoken}\n    {phonemes}")


def render(script: dict, model: KModel, voices: dict[str, str], out: Path) -> None:
    pipelines = {code: KPipeline(lang_code=code, repo_id=REPO_ID, model=model) for code in "ab"}
    rng = random.Random(script["seed"])
    parts = [silence(LEAD_IN_S)]
    cursor = len(parts[0])
    segments = []
    for index, ((speaker_id, text), spoken) in enumerate(zip(script["turns"], tts_inputs(script))):
        speaker = script["speakers"][speaker_id]
        if index:
            parts.append(silence(rng.uniform(*PAUSE_RANGE_S)))
            cursor += len(parts[-1])
        torch.manual_seed(script["seed"] * 1000 + index)
        audio = synthesize(pipelines[speaker["voice"][0]], voices[speaker["voice"]], spoken,
                           float(speaker.get("speed", 1.0)))
        segments.append({
            "speaker": speaker_id,
            "start": round(cursor / TTS_RATE, 3),
            "end": round((cursor + len(audio)) / TTS_RATE, 3),
            "text": text,
        })
        parts.append(audio)
        cursor += len(audio)
    parts.append(silence(TAIL_S))

    audio, loudness = normalize(resample_poly(np.concatenate(parts), 2, 3))
    duration = len(audio) / OUT_RATE
    if duration > MAX_DURATION_S:
        raise SystemExit(f"{script['id']}: {duration:.1f} s is longer than {MAX_DURATION_S:.0f} s")
    pcm = np.clip(np.round(audio * 32767), -32768, 32767).astype("<i2")

    reference = {
        "id": script["id"],
        "title": script["title"],
        "language": script["language"],
        "synthetic": True,
        "tts": {
            "model": REPO_ID,
            "model_revision": REVISION,
            "model_license": MODEL_LICENSE,
            "kokoro_version": kokoro.__version__,
        },
        "speakers": [
            {"id": s["id"], "name": s["name"], "role": s["role"], "voice": s["voice"]}
            for s in script["speakers"].values()
        ],
        "sample_rate": OUT_RATE,
        "duration": round(duration, 3),
        "terms": script.get("terms", []),
        "segments": segments,
    }
    out.mkdir(parents=True, exist_ok=True)
    soundfile.write(out / f"{script['id']}.wav", pcm, OUT_RATE, format="WAV", subtype="PCM_16")
    (out / f"{script['id']}.json").write_text(
        json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    words = sum(len(text.split()) for _, text in script["turns"])
    peak = 20 * math.log10(int(np.max(np.abs(pcm.astype(np.int32)))) / 32767)
    print(f"{script['id']}: {duration:.1f} s, {words} words, {len(segments)} turns, "
          f"{loudness:.1f} LUFS, peak {peak:.1f} dBFS")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="folder for the WAV and JSON files")
    parser.add_argument("--only", help="render only the script with this id")
    parser.add_argument("--phonemes", action="store_true",
                        help="print the TTS input and phonemes of each turn; write no files")
    args = parser.parse_args()
    if not args.phonemes and args.out is None:
        parser.error("--out is required unless --phonemes is set")

    scripts = [load_script(path) for path in sorted(SCRIPTS_DIR.glob("*.yaml"))]
    scripts = [script for script in scripts if args.only in (None, script["id"])]
    if not scripts:
        parser.error("no matching scripts")
    if args.phonemes:
        for script in scripts:
            print(f"== {script['id']}")
            print_phonemes(script)
        return 0

    names = sorted({s["voice"] for script in scripts for s in script["speakers"].values()})
    root = Path(snapshot_download(REPO_ID, revision=REVISION, allow_patterns=[
        "config.json", MODEL_FILE, *[f"voices/{name}.pt" for name in names]]))
    model = KModel(repo_id=REPO_ID, config=str(root / "config.json"), model=str(root / MODEL_FILE)).eval()
    voices = {name: str(root / "voices" / f"{name}.pt") for name in names}
    for script in scripts:
        render(script, model, voices, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
