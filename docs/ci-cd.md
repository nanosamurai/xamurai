# Xamurai CI and image publication

Xamurai owns validation and container-image publication for its ten speech
services. Full-stack orchestration, infrastructure provisioning, and
environment-specific release configuration are intentionally outside this
repository.

The Nemotron PR is stacked on `enable-realtime-replica-routing` while that
prerequisite is unmerged. Lightweight CI and secret scanning also run for this
base branch, so the provider delta keeps its review checks before retargeting
to `master`.

## Pull request validation

The lean refinement PR also receives lightweight CI and secret scanning while
its base is `implement-lean-final-tracks`. Full-history scanning remains enabled.
Two exact `.gitleaksignore` fingerprints cover synthetic UUID suffixes in the
retired `final_track_vector.json` fixture: the AWS-account-ID rule otherwise
misidentifies their twelve-digit tails in historical commits `03a52322` and
`0e5f97cd`. New findings, including new occurrences in that path, remain checked.

The `private-deployment-repository` rule blocks every link into the original
personal GitHub account instead of naming individual private repositories. Exact
`.gitleaksignore` fingerprints cover the reviewed historical README and
observability-doc links that predate it; history is not rewritten, and any new
link fails the scan.

Pull requests targeting `master` or the unmerged `validate-nemotron-realtime`
base run the lightweight CI and Gitleaks workflows. This lets the optional
Sortformer/enrollment PR be reviewed and checked independently of its ASR base.
They:

- install the pinned dependencies from `requirements.ci.txt`
- run unit tests that do not require Kafka, model downloads, or a GPU
- bind the real gRPC conformance test servers to loopback only
- scan the complete Git history for committed secrets without injecting any
  repository secret into pull request jobs

The WhisperX refinement tests exercise the shared publisher with a fake Kafka
producer. Polling delivers either a successful acknowledgment or a broker error.
A missing callback exercises the delivery deadline. Both failure paths must
raise before the worker can commit the input offset.

The CI workflow also runs recorder integration tests against Kafka and LocalStack
without model credentials. They verify WAV bytes, tenant/session checks, ordered
completion and idle expiry with local and S3 storage. Test services bind to
loopback; fixtures clean up their containers without a wildcard-bound Ryuk port.

Separate integration workflows cover the two ML dependency stacks:

- `integration-fastwhisper.yml` validates realtime gRPC behavior
- `integration-whisperx.yml` validates WhisperX refinement, diarization, and
  local/S3 enrollment behavior

The integration workflows disable pyannote telemetry and use constrained model
settings suitable for CI. They do not run for pull requests. Gated model access
is provided through the minimum required `HF_TOKEN` repository secret only on
trusted post-merge, manually dispatched, or scheduled runs.

Both ML lanes use Python 3.13 and the active-image constraints, which pin the
Torch 2.8 family and the security patch levels. The images preinstall the CUDA
12.8 Torch build and the lanes the CPU build; the shared pin stops pip from
replacing either with a newer PyPI Torch when a transitive dependency asks for
one, so lanes and images resolve the same packages.
They use Ubuntu 24.04 runners so system FFmpeg stays within TorchCodec 0.7's
supported major versions (4–7). Revisit this runner pin when upgrading TorchCodec.
System packages come from Ubuntu's official HTTPS archive with APT signature checks.
WhisperX integration uses the same 3.8.6 API and Torch 2.8 family as its image.
Checkpoint integrity, safe-loading and native audio-decoder compatibility tests run in both lanes; see
[model artifacts](model-artifacts.md). The `dependencies` Docker build target
retains installers for local test setup. Released runtime targets remove pip,
ensurepip and wheel after dependency checks; install test tools in a separate
test image rather than changing a deployed worker.

GitHub-hosted runners have no GPU, so the lanes cannot show whether an image
runs on one. CTranslate2 loads cuBLAS (`libcublas.so.12` today) by name on
first GPU use, and the rtservice image puts the cuBLAS wheel directory on
`LD_LIBRARY_PATH` for it. The build fails unless the cuBLAS version that
CTranslate2 names loads before Torch is imported, Torch ships the same CUDA
major version and TorchCodec loads against Torch. None of these checks needs a
GPU.

The repository ruleset for `master` must require these successful checks before
merge:

- `Python unit tests (lightweight)`
- `scan`

The ruleset must also require pull requests to be up to date with `master` and
must not permit routine bypass of required checks. Workflow triggers make the
checks run; the repository ruleset makes them merge prerequisites.

Repository secrets are not available to workflows triggered from forks. Never
use `pull_request_target` to execute untrusted pull request code with secrets.
Xamurai integration tests that require `HF_TOKEN` run only from a trusted
repository branch. Gitleaks runs from the pinned open-source container image and
does not require `GITLEAKS_LICENSE`.

## Image publication

On pushes to `master`, `publish-image.yml` first reuses the unit, Gitleaks, and
both integration workflows to validate the exact merged commit. Only after all
four gates succeed does it build each service from its own Dockerfile and
publish an immutable `sha-<git-sha>` tag:

- `ghcr.io/nanosamurai/xamurai-rtservice`
- `ghcr.io/nanosamurai/xamurai-whisperx-worker`
- `ghcr.io/nanosamurai/xamurai-recorder-worker`
- `ghcr.io/nanosamurai/xamurai-finalizer-worker`
- `ghcr.io/nanosamurai/xamurai-qwen-rtservice`
- `ghcr.io/nanosamurai/xamurai-qwen-finalizer`
- `ghcr.io/nanosamurai/xamurai-qwen-refinement`
- `ghcr.io/nanosamurai/xamurai-nemotron-rtservice`
- `ghcr.io/nanosamurai/xamurai-parakeet-finalizer`
- `ghcr.io/nanosamurai/xamurai-parakeet-refinement`

The publication job grants `contents: read`, `packages: write`, and the GitHub
attestation permissions. Authentication uses the workflow-scoped
`GITHUB_TOKEN`; no external registry credential is stored in the repository.

`packages: write` is limited to the image publication job. Validation jobs are
read-only; only the post-merge integration gates receive `HF_TOKEN`. A failed,
cancelled, or misconfigured gate skips every image build and push. The ten
image matrix entries remain independent after the shared gate succeeds, so one
Dockerfile failure does not cancel the other service builds.

### Image SBOMs

Each published image includes a full file-level SPDX JSON software bill of
materials as a GHCR-attached OCI attestation. The workflow validates the full
SBOM after the push and also uploads it as a workflow artifact named
`sbom-<service>-<git-sha>`.

Public repositories additionally publish a signed GitHub artifact attestation.
GitHub limits its uncompressed predicate to 16 MiB, so the signed predicate is
a compact package-focused SPDX document derived from the full SBOM. It retains
all package records and non-file relationships while omitting file records and
their relationships and marking packages as not file-analyzed. The workflow
checks the resulting size before invoking the attestation action. The full
file-level SBOM remains the canonical downloadable artifact and BuildKit OCI
attestation. GitHub signing is skipped while the repository is private.

Retrieve the canonical SBOM attached to an image with:

```bash
docker buildx imagetools inspect \
  ghcr.io/nanosamurai/<image>:sha-<git-sha> \
  --format "{{ json .SBOM.SPDX }}" > sbom.spdx.json
```

## Ownership boundary

Service Dockerfiles, dependency locks, unit tests, integration tests, and image
publication belong here. Stack wiring and local Community Edition smoke tests
belong in the public
[`nanosamurai/nanosamurai`](https://github.com/nanosamurai/nanosamurai)
repository.

This boundary keeps service changes independently testable and prevents
environment topology or deployment credentials from leaking into the public
service source.

## Release checks

Before publishing or promoting an image:

1. Run lightweight and applicable integration tests.
2. Run gitleaks against the complete branch history.
3. Build the affected final targets from the repository root with Docker Bake.
4. Confirm generated protobuf bindings match `proto/stream.proto`.
5. Use immutable image tags; do not publish mutable production references from
   unreviewed commits.
