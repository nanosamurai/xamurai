"""Verify that independent sessions overlap without reordering windows or Kafka commits."""
from collections import deque
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from confluent_kafka import KafkaError, TopicPartition

from xamurai_serving.refinement_runtime import run_decoupled


class Message:
    def __init__(self, offset, session):
        self._offset = offset
        self.session = session

    def offset(self):
        return self._offset

    def value(self):
        return self.session

    def headers(self):
        return [("x-refinement-tracks", b"parakeet")]

    def error(self):
        return None if self.session else KafkaError(KafkaError._PARTITION_EOF)

    def topic(self):
        return "audio"

    def partition(self):
        return 0


class Consumer:
    def __init__(self, stop):
        self.messages = deque(Message(i, s) for i, s in enumerate(["a", "a", "b", None]))
        self.commits = []
        self.stop = stop
        self.timeout = monotonic() + 5

    def subscribe(self, topics, **callbacks):
        pass

    def assignment(self):
        return [TopicPartition("audio", 0)]

    def poll(self, timeout):
        assert monotonic() < self.timeout
        sleep(.001)
        return self.messages.popleft() if self.messages else None

    def commit(self, *, offsets, asynchronous):
        self.commits.extend(offset.offset for offset in offsets)
        if 3 in self.commits:
            self.stop.set()

    def close(self):
        pass


@pytest.mark.parametrize("fail", [False, True])
def test_two_sessions_overlap_but_one_sessions_windows_stay_ordered(fail):
    stop, second_session_started, first_window_done = Event(), Event(), Event()
    consumer = Consumer(stop)

    def publish(job):
        if job["session_id"] == "b":
            second_session_started.set()
            return
        if job["slice_index"] == 0:
            assert second_session_started.wait(3)
            assert all(offset <= 0 for offset in consumer.commits)
            if fail:
                raise RuntimeError("unacknowledged result")
            first_window_done.set()
        else:
            assert first_window_done.is_set()

    def run():
        run_decoupled(consumer=consumer, topic_audio="audio", slice_seconds=10, sample_rate=1,
                      session_idle_sec=0, track_id="parakeet", stop_event=stop, max_inflight=2,
                      parse_audio_chunk=lambda sid: SimpleNamespace(
                          tenant_id="tenant", session_id=sid, lang="en", bff_origin_uri="",
                          pcm16_le=bytes(20), sample_rate=1),
                      run_inference_and_publish=publish)

    if fail:
        with pytest.raises(RuntimeError, match="unacknowledged"):
            run()
        assert all(offset <= 0 for offset in consumer.commits)
    else:
        run()
        assert consumer.commits[-1] == 3
