"""Finalize complete recordings with Parakeet and embedded Sortformer."""
from parakeet_worker.pipeline import MODEL_ID, Parakeet
from xamurai_serving.finalization import main as run_finalizer


def main():
    pipeline = Parakeet(long_form=True)
    try:
        run_finalizer(pipeline, model=MODEL_ID, decoupled=pipeline.max_inflight > 1,
                      max_inflight=pipeline.max_inflight)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
