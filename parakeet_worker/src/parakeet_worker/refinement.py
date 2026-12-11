"""Refine audio windows with Parakeet and embedded Sortformer."""
from parakeet_worker.pipeline import MODEL_ID, Parakeet
from xamurai_serving.refinement import main as run_refinement


def main():
    pipeline = Parakeet(default_max_inflight=2)
    try:
        run_refinement(pipeline, model=MODEL_ID, max_inflight=pipeline.max_inflight)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
