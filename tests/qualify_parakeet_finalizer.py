"""Run the finalizer's production recognizer against both complete demo recordings."""

import argparse
import json
from pathlib import Path
import re
from unittest.mock import patch


def words(text):
    return re.findall(r"\w+", text.lower())


def word_error_rate(expected, actual):
    """Word-level Levenshtein distance divided by the number of reference words."""
    row = list(range(len(actual) + 1))
    for index, word in enumerate(expected, 1):
        previous, row = row, [index]
        for j, candidate in enumerate(actual, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (word != candidate)))
    return row[-1] / len(expected)


def check_transcript(turns, text, segments):
    """Check reference words, cadence of the final turns, and their timed ending."""
    expected = words(" ".join(turn["text"] for turn in turns))
    actual = words(text)
    closing = words(turns[-1]["text"])
    if actual[-len(closing):] != closing:
        raise AssertionError("Missing or incorrect reference closing phrase")
    timed = [word for segment in segments for word in segment["words"]]
    if not timed or abs(timed[-1]["end_s"] - turns[-1]["end"]) > 2.0:
        raise AssertionError("Last recognized word missed the scripted ending")
    if not any(segment["speaker"].startswith("SPEAKER_") for segment in segments):
        raise AssertionError("Expected diarized output")
    # Use the final six scripted turns. A single correct closing phrase cannot mask
    # a dropped passage in the missing 31 seconds of the cardiology regression.
    tail = turns[-6:]
    expected_tail = words(" ".join(turn["text"] for turn in tail))
    timed_tail = words(" ".join(word["text"] for word in timed if word["end_s"] >= tail[0]["start"]))
    full_wer = word_error_rate(expected, actual)
    tail_wer = word_error_rate(expected_tail, timed_tail)
    if full_wer > 0.10 or tail_wer > 0.15:
        raise AssertionError(f"Transcript coverage failed: full WER {full_wer:.2%}, tail WER {tail_wer:.2%}")
    return len(timed), timed[-1]["end_s"], full_wer, tail_wer


def qualify(directory):
    from parakeet_worker import finalizer

    def run_fixtures(pipeline, *, model, decoupled, max_inflight):
        for name in ("cardiology-consultation", "go-to-market-call"):
            reference = json.loads((directory / (name + ".json")).read_text(encoding="utf-8"))
            text, segments = pipeline(directory / (name + ".wav"))
            count, end, full, tail = check_transcript(reference["segments"], text, segments)
            print(f"{model} {name}: {count} words, last {end:.2f}s, full WER {full:.2%}, tail WER {tail:.2%}",
                  flush=True)

    # Replace only the Kafka delivery loop. Construct and close the real models
    # through the finalizer entrypoint so a configuration regression is observable.
    with patch.object(finalizer, "run_finalizer", run_fixtures):
        finalizer.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    qualify(parser.parse_args().fixtures)
