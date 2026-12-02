# ConnectomeEnv

A visual-agent environment for 3D connectome proofreading. Agents inspect paired 2D electron microscopy (EM) slices and 3D neuron meshes, navigate across scales, click to identify or select segments, preview and commit merges or seeded min-cut splits, and are scored against frozen historical proofreading references.

## Quickstart

Requires Docker on Linux x86-64 (no GPU needed).

### 1. Build and run the offline smoke test

```bash
git clone https://github.com/jffbrwn2/ConnectomeEnv.git
cd ConnectomeEnv
docker build -f deploy/portable/Dockerfile -t connectome-eval:0.1.0rc2 .
docker run --rm --network none --entrypoint python \
  connectome-eval:0.1.0rc2 -m proofreading.smoke --out /tmp/smoke
```

### 2. Download the `cb2-1000` benchmark

The [v0.1.0rc2 release](https://github.com/jffbrwn2/ConnectomeEnv/releases/tag/v0.1.0rc2) provides **1,000 ConnectomeBench2 problems** (**500 split errors** and **500 merge errors**, ~2 GB compressed). Each case stores its starting location, historical source configuration, and frozen supervoxel scoring references; EM imagery, segmentation, and meshes stream on demand from `minnie65_public` and are cached locally.

```bash
mkdir -p downloads data results cache
curl -fL --retry 3 -o downloads/cb2-1000.tar.gz \
  https://github.com/jffbrwn2/ConnectomeEnv/releases/download/v0.1.0rc2/cb2-1000.tar.gz
curl -fL --retry 3 -o downloads/SHA256SUMS \
  https://github.com/jffbrwn2/ConnectomeEnv/releases/download/v0.1.0rc2/SHA256SUMS
(cd downloads && sha256sum -c SHA256SUMS)

docker run --rm --network none --user "$(id -u):$(id -g)" \
  --entrypoint python -v "$PWD:/work" connectome-eval:0.1.0rc2 \
  -m proofreading.bundle unpack /work/downloads/cb2-1000.tar.gz --out /work/data/cb2-1000
```

Create a two-case config (one split error, one merge error) and run a zero-model-call preflight using an authorized `minnie65_public` CAVE token:

```bash
python3 scripts/configure_benchmark.py data/cb2-1000 --out preflight.json

read -rsp 'CAVE token: ' CAVE_API_TOKEN; echo
export CAVE_API_TOKEN
export CONNECTOME_DATA="$PWD/data"
export CONNECTOME_OUTPUT="$PWD/results"
export CONNECTOME_CACHE="$PWD/cache"
export CONNECTOME_CONFIG="$PWD/preflight.json"
export CONNECTOME_IMAGE=connectome-eval:0.1.0rc2

bash deploy/portable/run-container.sh --out /results/preflight --preflight
```

### 3. Evaluate a model

Generate a config for your model provider (repeat `--case CASE_ID` to pick specific problems, and optionally pass `--max-actions` / `--max-turns`):

```bash
python3 scripts/configure_benchmark.py data/cb2-1000 \
  --out model-config.json \
  --provider responses \
  --model YOUR_MODEL_ID \
  --max-actions 75 --max-turns 75

export CONNECTOME_CONFIG="$PWD/model-config.json"
export OPENAI_API_KEY=...   # see provider table below
bash deploy/portable/run-container.sh --out /results/run-001
```

## Supported Providers

| `--provider` | API Key Env Var | Notes |
|---|---|---|
| `responses` | `OPENAI_API_KEY` | OpenAI Responses API |
| `anthropic` | `ANTHROPIC_API_KEY` | Anthropic Messages API (prompt caching on by default) |
| `gemini` | `GEMINI_API_KEY` | Google Gemini Interactions API |
| `openrouter` | `OPENROUTER_API_KEY` | OpenRouter Chat Completions |
| `chat` | `MODEL_API_KEY` | Any OpenAI-compatible `/v1/chat/completions` server (pass `--endpoint URL`) |

Readable reasoning summaries are requested by default across providers (explicit `model.options` overrides win) so recorded runs preserve full trajectories for analysis or distillation.

## Using ConnectomeEnv for Training (RL / RFT / Custom Agents)

You can drive `ConnectomeEnv` directly from Python without going through the provider harness:

```python
from pathlib import Path
from proofreading import Dataset, Session
from proofreading.release_scoring import evaluate_volume
from proofreading.runtime import configure
from proofreading.tools import schemas

configure()  # selects Mesa software EGL on Linux CPU hosts
case_dir = Path("data/cb2-1000/<case_id>")
dataset = Dataset.load(case_dir / "public/dataset.json")
try:
    with Session(dataset, Path("/tmp/episode")) as session:
        obs = session.execute("look")
        # ... pass schemas() and observations to your policy, call session.execute(name, args) ...
        score = evaluate_volume(session.output, case_dir / "evaluator/snapshot-frozen.json")
finally:
    dataset.close()
```

### Tips for parallel rollouts

- **Concurrent workers on the same case:** Set `CONNECTOME_ISOLATED_OWNERSHIP=1` so each `Session` gets an ephemeral SQLite ownership cache (cleaned up on `close()`), avoiding SQLite lock contention when running parallel rollouts on identical problems. On shared network filesystems, also point `CONNECTOME_LOCAL_OWNERSHIP` and `CONNECTOME_CACHE_DIRECTORY` to node-local storage (e.g., `/tmp`).
- **Memory & Mesa EGL:** Always call `session.close()` (or use `with Session(...)`) and `dataset.close()` after each episode to release cached meshes and GPU/llvmpipe buffers. For long-running rollout workers, spawning isolated worker processes (`max_tasks_per_child=1`) with ~8–16 GiB RAM per worker prevents Mesa memory creep on large neurons.
- **Fast seeded splits:** `igraph` is included in the Docker image and `pyproject.toml` (`[workbench]`) so `preview_split` uses compiled push-relabel max-flow on edge arrays (falling back to `networkx` if `igraph` is absent).

## CLI Entrypoints

The package also installs standalone commands (available inside the Docker image or via `pip install -e ".[workbench,workbench-streaming]"`):

- `connectome-eval` — run configured benchmark or open-world evaluations
- `connectome-resume` — supervise and resume interrupted runs from durable exchange journals
- `connectome-bundle` — pack, verify, and unpack portable CB2 bundles
- `connectome-score` — score completed episodes against frozen references
- `connectome-results` — read-only local web viewer for completed runs
- `connectome-workbench` — interactive local browser workbench and replay tool

## Evaluation Modes & Scoring Notes

- **ConnectomeBench2 (`mode: "cb2"`):** Restores a historical segmentation snapshot, runs the agent under a fixed action/turn budget, and scores final edits against frozen supervoxel references inside the local scoring region (wrong additions inside the region are penalized in volume error accounting).
- **Open-world (`mode: "open-world"`):** Explores and edits a starting segment in a local or streamed world with `frozen` or `transfer` scoring.
- Evaluator reference files are never passed to hosted model providers; if running untrusted local agent code, isolate it from the `evaluator/` directory.

## Development & Verification

Build the portable container and run the full offline smoke + regression suite (`--network none`):

```bash
bash deploy/portable/check-release.sh
```

## License

MIT License — see [LICENSE](LICENSE). Source microscopy data (`minnie65_public`) and external model APIs retain their own terms.
