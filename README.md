<p align="center">
  <img alt="arx" width="431" src="docs/arx-logo.svg">
</p>

arx runs AI agents on open-ended research tasks. Each task comes with a grader that measures one
quantity, such as a speedup or a held-out loss, and the agent's goal is to push that score as far as
it can in the time it has. arx does not prescribe a method; it supplies the machine, keeps the agent
working for the whole budget, and grades every submission on Modal in a fresh container on the
task's own hardware (GPUs included), returning the score while the agent keeps working.

<img alt="You start a run; the agent works in the task's environment on a box; every submit sends a snapshot to the judge on Modal, which grades it in a fresh container and sends the score back to the agent" width="100%" src="docs/arx-loop.svg">

Tasks use the [Harbor](https://github.com/harbor-framework/harbor) format with a grading section
added, so a task's environment, instruction and tests read the same as any Harbor task.

## Installation

Requirements:

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- A Modal account (`modal token new`), where the judge runs, and where runs go with
  `--box modal`, which needs nothing else
- An AWS account with EC2 access, only for runs on EC2 boxes (small tasks can also run in local
  Docker with `--box local`, without GPUs)
- A Google Cloud project with Compute Engine and the `gcloud` command signed in
  (`gcloud auth login`), only for tasks that ask for TPUs
- A subscription or API key for the agent you run

```bash
git clone https://github.com/Emulated-Labs/arx && cd arx
uv tool install -e .
```

## Quickstart

```bash
export CLAUDE_CODE_OAUTH_TOKEN=...          # from `claude setup-token`, or ANTHROPIC_API_KEY
arx run path/to/task --model claude-opus-5-5
arx logs <run> -f                           # follow the agent
arx status <run>                            # every submission with its scores
arx tui                                     # live dashboard
arx pull <run>                              # copy back the transcript, submissions and grades
```

`arx run` finds or launches a box, builds the task's images, deploys the task's judge on Modal and
starts the agent with the task's time budget. The run carries on when your laptop sleeps or goes
offline.

To check a task end to end without a model, `arx run <task> --agent oracle` runs the task's
`solution/solve.sh` through the same path.

## How it works

Each run is a Docker Compose project on the box:

- `main` is the task's environment. A supervisor keeps the agent working for the whole budget: if
  the agent's CLI exits early, it resumes the same session with a note of the time left.
- `proxy` is the only way out for tasks without internet access. It allows the model API, the
  judge and the task's listed hosts, and logs every request. `main` starts once the proxy accepts
  connections, so the agent's first call out is never refused.

Inside the run the agent has three commands:

```
submit --name <label> --notes "<notes>"   grade the current work
clock                                     time left
finish --note "<why>"                     end the run early
```

`submit` snapshots the task's artifact paths and sends them to the judge. The judge grades them the
way Harbor verifies a task: `tests/test.sh` runs in a fresh container of the task's grading image,
with no network, and writes the reward. The agent sees the public score and whatever parts of the
report the task chooses to show. The run's result is the submission picked by the task's rule
(usually the best public score), graded again on the same hardware; `arx regrade <run> --times N`
takes the median of several grades.

The judge rejects snapshots with links that leave the folder, hard links or devices, caps their
unpacked size, and reports a grade that runs out of memory, disk or processes as invalid, with the
reason.

## Agents

| Agent | CLI | Subscription | API key |
| --- | --- | --- | --- |
| `claude-code` | Claude Code | `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) | `ANTHROPIC_API_KEY` |
| `codex` | OpenAI Codex | `arx login codex` (ChatGPT plan) | `OPENAI_API_KEY` (or `CODEX_API_KEY`) |
| `grok` | Grok Build | `arx login grok` (SuperGrok) | `XAI_API_KEY` |
| `muse` | Muse Code | `arx login muse` (Meta account) | `META_API_KEY` |
| `antigravity` | Google Antigravity CLI (`agy`) | `arx login antigravity` (Google account) | `GEMINI_API_KEY` |
| `kimi` | Kimi Code | none | a Modal endpoint's proxy token (below) |

Each agent is an adapter folder in `src/arx/agents/<name>/`: a manifest and a few shell scripts,
the only place a CLI's flags appear. Adding an agent means adding a folder.

A run signs in with one credential. Put a token or an API key in a file of `KEY=VALUE` lines and
pass it with `--env-file`, or sign in once with `arx login`. `arx login <agent> [name]` runs the
vendor's device-code sign-in in a container and stores it under `~/.config/arx/accounts/`, never in
your usual home or keychain; a run uses the agent's only account, or the one `--account <name>`
names. A Codex run gets only a short-lived access token, its refresh token staying on your machine.
A Grok subscription run holds the account's whole sign-in, refresh token included, on the box for
the run, so Grok can keep itself signed in for a run of any length. An Antigravity subscription
run does the same: its access token lasts an hour and only agy may refresh it. Its sign-in asks
you to paste the code shown on the page you land on. With an API key in `--env-file` and no
`--account`, the run uses the key.

A subscription token or sign-in is kept on the box in a file only root can read. The run's
credential is read at the start of each session.

Kimi Code runs a Kimi model served by Modal's Model APIs, over the OpenAI API. Its `--env-file`
gives the endpoint and the proxy token Modal shows for it, and `--model` the model's name:

```
MODAL_MODEL_API_URL=https://<endpoint>.us-west.modal.direct/v1
MODAL_PROXY_TOKEN_ID=wk-...
MODAL_PROXY_TOKEN_SECRET=ws-...
ARX_EFFORT=xhigh
```

`arx run <task> --agent kimi --model moonshotai/Kimi-K3.1-Pro --env-file modal-kimi.env`. Kimi
sends the token's id and secret joined by a period as its bearer key, and `ARX_EFFORT` (default
`high`) as each request's `reasoning_effort`. The run's proxy allows `*.us-west.modal.direct`.

Claude Code can run a model behind another Anthropic-compatible endpoint. Its `--env-file` gives
the endpoint and its key, and the models Claude Code asks for in the background:

```
ANTHROPIC_BASE_URL=https://<endpoint host>/<path>
ANTHROPIC_API_KEY=...
ANTHROPIC_DEFAULT_HAIKU_MODEL=<model>
ANTHROPIC_DEFAULT_SONNET_MODEL=<model>
ANTHROPIC_DEFAULT_OPUS_MODEL=<model>
ARX_EFFORT=max
```

`arx run <task> --agent claude-code --model <model> --env-file endpoint.env`. The run may reach
the host of `ANTHROPIC_BASE_URL` (an https URL) as well as `api.anthropic.com`.

## Usage

```
arx run <task> [--agent A] [--model M] [--hours H] [--box auto|new|local|modal|NAME]
               [--instance TYPE] [--spot] [--env-file FILE] [--account NAME] [-f]
               [--host-class C] [--build-box NAME] [--dry-run]       (--box modal)
arx login <agent> [name]                sign in to an agent's vendor
arx ls                                  boxes, runs and judges
arx status <run>                        budget, submissions and result
arx logs <run> [-f] [--kind agent|stderr|oracle|proxy]
arx attach <run>                        shell in the agent's container
arx pause | resume | stop <run>
arx pull <run> [--to DIR] [--snapshots] [--no-artifacts] [--max-file-mb N]
arx archive <run> s3://BUCKET/PREFIX [--no-workdir]   a Modal run that is over, to S3
arx regrade <run> [--times N] [--wait]  regrade the final submission, take the median
arx box ls | ssh | stop | start | rm [NAME]
arx judge ls | down [APP]
arx tui
```

`--spot` uses an AWS spot instance: much cheaper, but AWS may stop it. The box restarts on its own
and the run continues with the budget it had left, since time only counts while the agent runs.

### Runs in Modal sandboxes

`--box modal` runs each rollout in a Modal sandbox of its own instead of on a box, with the same
supervisor, clock, tools and judge. So that every run of a task gets the same machine, whichever
model runs it, each task has a host class (CPU vendor, family and model, GPU, driver, CUDA
version, PCIe width and a short benchmark band): arx reads every new sandbox before the agent
starts and ends the ones that are not of the class, and records the accepted machine and every
refused one in the run's `run.json`. The task's memory and CPUs are hard limits (CPUs as cores
of the class), the region is pinned, and the network allows only the model API and the run's
judge. Tasks with and without a GPU run alike. A task without one gets AMD Milan with no
AVX-512, the CPU the timed CPU tasks' Modal judges grade on; Modal has that CPU without a GPU
only in ap-south, so those sandboxes are pinned there instead of `[modal] region`.

Modal builds the task image from the task's Dockerfile, once per version of its environment,
and every run starts from the built image by its id. The image's own environment, user and
working folder are computed from the Dockerfile as Docker sets them, and the supervisor is
started with exactly that environment, without the variables Modal adds. A CPU sandbox of the
image lists its files once, and each run's sandbox is checked against that list. With
`[modal] image_source = "registry"` the image is instead built with Docker on a box
(`--build-box`), pushed to a private ECR repository and started by digest, so it is the same
bytes an EC2 run gets. The run's files live in the sandbox, which ends when the run is over: its
exit snapshot keeps them for `arx status`, `logs` and `pull`. While it runs, its logs, state and
the agent's session transcripts are also copied every few minutes to a Modal volume, which those
commands read if a sandbox ever leaves no snapshot. `arx archive` writes the run directory, the
artifacts and the agent's work folder to S3, each as a tar with its size and sha256, and can be
run again on the same prefix. `arx pull --no-artifacts --max-file-mb N` fetches only the small
parts of a run whose checkpoints are large. Modal runs cannot be paused, and have no proxy log.
`--dry-run` gates and prepares each sandbox, shows it as the agent would see it, and ends it
before the agent starts.

Known differences from an EC2 run, recorded in each run's `run.json`: Modal ends a whole
sandbox at its memory limit and gVisor gives no cgroup of arx's own, so the sandbox gets 16 GiB
above the task's memory and a watchdog kills the agent's largest process when the run passes
the task's limit, as the kernel would in the run's container (the run goes on, and the kill is
in its transcript). `/dev/shm` is the host's size (about 2 TB on H100 hosts), not a quarter of
the run's memory as on EC2, and what is kept there counts against the memory. The kernel is
gVisor's, so `perf` and similar tools do not work.

### TPU tasks on Compute Engine

A task asks for a TPU slice instead of GPUs, as in Harbor, and is graded by a Modal judge:

```toml
[environment.tpu]
type = "v6e"
topology = "2x2"         # 1x1, 2x2 or 2x4: one, four or eight chips

[judge]
location = "modal"
```

`arx run` launches the Compute Engine slice (`ct6e-standard-4t` for 2x2) in the `[gce]` project
and zone, or reuses an idle one of the same slice, and gives `main` the chips, libtpu settings
and vBar socket it needs without privileged mode or host networking (see `src/arx/tpu.py` for why
each is needed). The task's image brings the rest:

```dockerfile
RUN pip install "jax[tpu]"    # or torch_tpu / torch_xla[tpu]
RUN apt-get update && apt-get install -y --no-install-recommends libtcmalloc-minimal4
ENV LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
ENV TPU_SKIP_MDS_QUERY=1
```

- **tcmalloc** keeps libtpu's compiler scratch memory from staying resident, as it does under
  glibc's allocator.
- **`TPU_SKIP_MDS_QUERY=1`** makes a TPU framework started without chips (such as during a build
  step) fail immediately instead of hanging on the metadata server; set `JAX_PLATFORMS=cpu` when
  a build step needs JAX.

A TPU box differs from other boxes:

- A run takes the whole slice, so a box holds one TPU run at a time (`--rollouts` is 1), and
  `--box modal` refuses TPU tasks.
- `[gce] provisioning` selects `on-demand`, `spot` (or `--spot`), `flex-start` or `reservation`:
  Google deletes a `flex-start` box (and any unpulled runs on it) at `max_run_hours`, while a
  preempted `spot` box keeps its disk until restarted. Pull what you need as you go.
- A stopped TPU box returns its chips to the zone, so `arx box start` asks Google for chips again
  and fails when the zone has none.

## Configuration

Optional, in `~/.config/arx/config.toml`:

```toml
region = "us-west-2"     # AWS region for boxes
disk_gb = 200            # box disk size in GB
modal_profile = "..."    # Modal profile for the judge

[gce]                    # Compute Engine boxes, for TPU tasks; needs project and zone
project = "my-project"
zone = "us-east5-b"
network = "default"
provisioning = "on-demand"         # or "spot", "flex-start", "reservation"
flex_wait_seconds = 210            # flex-start: how long the zone is given to deliver the machine
max_run_hours = 168                # flex-start: the machine's lifetime; 168 is Google's limit
reservation = "my-reservation"     # provisioning "reservation" only

[modal]                  # runs in Modal sandboxes (--box modal); every key is optional
app = "arx-runs"
region = "us-east"
image_source = "build"             # Modal builds task images; "registry" for the ECR path below
ecr_region = "us-east-1"           # image_source "registry" only, as are the next two
ecr_repository = "arx-task-images"
registry_secret = "arx-ecr-pull"   # Modal secret: AWS key that can pull from the repository
tools_volume = "arx-agent-tools"   # where the agent CLIs are installed
mirror_volume = "arx-run-mirror"   # each run's logs, state and transcripts, copied as it runs
archive_secret = "arx-archive-s3"  # Modal secret: AWS key that can write the archive bucket
build_box = "box-1234"             # default --build-box (image_source "registry")
gate_tries = 20
```

`disk_gb` is a floor: a new EC2 or Compute Engine box's root disk is sized up for the task's
`[environment] storage_mb` and models (not enforced as a per-container write cap; leave headroom
for image layers and checkpoints). `[environment] build_timeout_sec` in `task.toml` stops an image
build on a box that runs past it; without it a build has no limit.

## Security

Agents run their own code on boxes you pay for. arx runs each one in a container, as the user the
task names (`user` under `[agent]` in `task.toml`) or else the user of the task's image. Give every
task a user other than root: an agent that runs as root can read the run's credential and change
its own clock, which the supervisor otherwise keeps from it.

For tasks without internet access the agent sits behind a proxy that allows only the model API
and the judge. Web search that a vendor runs on its own servers, past the proxy, is turned off in
the agent's settings for those tasks. That is a setting, not a barrier: the agent holds its model
credential and reaches the model API, so it could ask that API for a server-side tool itself.

Graders on Modal run with outside network blocked. Modal's own services stay in a container's reach
(the judge returns its reports through a Modal queue), and Modal exposes a short-lived identity
token inside every container, which proves only that code runs in that container. Do not give
grading containers network access or configure cloud trust for that token.

## Citation

```bibtex
@software{arx2026,
  title  = {arx: A Harness for Long-Horizon Research Agents},
  author = {Peters, Ryan},
  year   = {2026},
  url    = {https://github.com/Emulated-Labs/arx}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
