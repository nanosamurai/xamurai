"""Lightweight checks for model startup and the long-form publication gate."""
from unittest.mock import Mock, patch

import pytest

from parakeet_worker import finalizer, refinement
from parakeet_worker import pipeline
from tests.qualify_parakeet_finalizer import check_transcript


@pytest.mark.parametrize(("entrypoint", "delivery", "radius"), [
    (finalizer, "run_finalizer", 256),
    (refinement, "run_refinement", 0),
])
@pytest.mark.parametrize("slots", [None, 1, 2, 4])
def test_stage_selects_native_attention(entrypoint, delivery, radius, monkeypatch, slots):
    if slots is None:
        monkeypatch.delenv("PARAKEET_MAX_INFLIGHT", raising=False)
        slots = 1 if entrypoint is finalizer else 2
    else:
        monkeypatch.setenv("PARAKEET_MAX_INFLIGHT", str(slots))
    cfgs = []
    library = Mock()

    def create(cfg, handle):
        batching = cfg._obj.batching.contents
        cfgs.append((cfg._obj.model.contents.offline_attention_radius, batching.enable,
                     batching.max_batch_size, batching.state_arena_slots))
        return 0

    library.nemo_speech_asr_create.side_effect = create
    monkeypatch.setattr(pipeline.native, "load_library", lambda: library)
    files = Mock(return_value="/verified/model.gguf")
    monkeypatch.setattr(pipeline.native, "verified_model_path", files)
    with patch.object(entrypoint, delivery) as consume:
        entrypoint.main()
    assert cfgs == [(radius, slots > 1, slots, slots)]
    files.assert_any_call(pipeline.MODEL_ID, pipeline.MODEL_FILENAME, pipeline.MODEL_REVISION, pipeline.MODEL_DIGEST)
    consume.assert_called_once()
    assert consume.call_args.kwargs["max_inflight"] == slots
    if entrypoint is finalizer:
        assert consume.call_args.kwargs["decoupled"] == (slots > 1)


def test_release_gate_rejects_lost_turns_even_with_a_correct_closing_word():
    turns = [{"start": i, "end": i + .8, "text": f"word{i}"} for i in range(10)]
    timed = [{"text": t["text"], "end_s": t["end"]} for t in turns]
    def check(items):
        return check_transcript(turns, " ".join(w["text"] for w in items),
                                [{"speaker": "SPEAKER_00", "words": items}])
    assert check(timed)[2:] == (0.0, 0.0)
    with pytest.raises(AssertionError, match="closing phrase"):
        check(timed[:4])
    with pytest.raises(AssertionError, match="coverage failed"):
        check(timed[:4] + timed[-1:])
    with pytest.raises(AssertionError, match="scripted ending"):
        check(timed[:-1] + [{**timed[-1], "end_s": 1.0}])
