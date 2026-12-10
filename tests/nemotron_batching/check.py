"""Compare scalar and four-stream native inference on distinct synthetic utterances."""
import ctypes
import json
import os
import re
import wave
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from threading import Barrier

from nemotron_rtservice.native import NativeNemotronBackend


def clips(fixtures):
    for offset in (0, 25):
        for name in ("cardiology-consultation", "go-to-market-call"):
            with wave.open(str(fixtures / (name + ".wav")), "rb") as wav:
                rate = wav.getframerate()
                assert wav.getsampwidth() == 2 and wav.getnchannels() == 1
                wav.setpos(offset * rate)
                yield f"{name}-{offset}", rate, wav.readframes(rate * 10)


def transcribe(backend, clip, barrier=None):
    label, rate, audio = clip
    session = backend.open(label, "en-US")
    finals = []
    try:
        # Feed 100 ms chunks at synchronized arrivals to exercise compatible work.
        chunk = rate // 10 * 2
        for start in range(0, len(audio), chunk):
            if barrier:
                barrier.wait(timeout=45)
            finals.extend(u.text for u in session.push(audio[start:start + chunk], rate) if u.final)
        finals.extend(u.text for u in session.finish() if u.final)
        words = re.findall(r"\w+", " ".join(finals).casefold())
        assert words, f"{label} had no final text"
        return words
    except BaseException:
        if barrier:
            barrier.abort()
        raise
    finally:
        session.close()


def main():
    workloads = list(clips(Path(os.environ["BATCH_FIXTURES"])))
    count = ctypes.CDLL(None).observed_uploads
    count.argtypes = [ctypes.c_uint, ctypes.c_uint]
    count.restype = ctypes.c_uint64
    baseline = None
    for slots in (1, 4):
        backend = NativeNemotronBackend(maximum_sessions=slots)
        try:
            before = [[count(stage, width) for width in range(5)] for stage in range(2)]
            if slots == 1:
                transcripts = [transcribe(backend, clip) for clip in workloads]
            else:
                barrier = Barrier(slots)
                with ThreadPoolExecutor(max_workers=slots) as pool:
                    transcripts = list(pool.map(lambda clip: transcribe(backend, clip, barrier), workloads))
            after = [[count(stage, width) - before[stage][width] for width in range(5)]
                     for stage in range(2)]
        finally:
            backend.close()
        print(json.dumps({"slots": slots, "widths": list(range(5)), "encoder": after[0],
                          "rnnt": after[1], "words": [len(text) for text in transcripts]}), flush=True)
        for stage in after:
            assert stage[0] == 0 and sum(stage[1:]) > 0, "missing or unexpected graph inputs"
            assert (sum(stage[2:]) > 0) == (slots > 1), "multi-stream width mismatch"
        assert after[0][slots] > 0, f"encoder never formed a width-{slots} batch"
        if slots == 1:
            baseline = transcripts
            assert len({tuple(t) for t in transcripts}) == len(workloads)
        else:
            # Q8 can change individual tokens when graph width changes. Reject
            # swapped streams or substantial divergence from each scalar control.
            for idx, words in enumerate(transcripts):
                matches = [SequenceMatcher(None, words, other, autojunk=False).ratio()
                           for other in baseline]
                similarity = matches[idx]
                print(json.dumps({"clip": workloads[idx][0], "scalar_words": len(baseline[idx]),
                                  "batched_words": len(words), "agreement": round(similarity, 4),
                                  "exact": words == baseline[idx]}), flush=True)
                assert similarity >= .9 and similarity > max(matches[:idx] + matches[idx+1:])


if __name__ == "__main__":
    main()
