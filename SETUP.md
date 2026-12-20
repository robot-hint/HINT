# Setup

Run these setup commands from the repository root. HINT and π₀.₅ share one conda
environment. Run the HINT service and the policy in separate processes.

## Install

The reference setup uses Linux, Python 3.11, an NVIDIA GPU, a compatible driver and CUDA 12.8 toolkit. Install Git, a C++ compiler, `ffmpeg` and `ffprobe`. GroundingDINO builds a CUDA extension. Set `CUDA_HOME` if your toolkit lives outside `/usr/local/cuda`.

```bash
conda create -n hint python=3.11 -y
conda activate hint
bash install.sh
```

[install.sh](install.sh) installs the editable `hint-framework` package, SAM 2, GroundingDINO and both OpenPI packages. It downloads dependencies and builds native code. It does not fetch model weights. The [agent dependencies](requirements.txt) and [policy dependencies](policy/pi/requirements.txt) share one environment.

| Component | Reference version |
| --- | --- |
| PyTorch / torchvision / TorchCodec | 2.9.1 + cu128 / 0.24.1 / 0.9.1 |
| Transformers / Hugging Face Hub | 4.57.1 / 0.34.4 |
| JAX / Flax | 0.5.3 / 0.10.2 |

SAM 2 and GroundingDINO are installed from upstream branches. Record their revisions when reproducing experiments. For a different CUDA stack, check the PyTorch wheel index, TorchCodec build and local compiler together.

Check both stacks after installation.

```bash
python -c "import hint, torch, groundingdino, sam2, transformers; print(torch.__version__, torch.cuda.is_available())"
python -c "import jax, openpi, openpi_client; print(jax.devices())"
ffmpeg -version
ffprobe -version
```

Check that PyTorch reports `True` and JAX lists the expected GPU devices. If you already installed the dependencies and only need to register this checkout, run `python -m pip install --no-deps -e .`. Keep the repository available because task definitions live outside the Python package.

## Checkpoints

Replace `/path/to/checkpoints` and `/path/to/datasets` in the selected configs with your local directories. Download only what your run uses. The commands below use a local checkpoint directory and the model IDs referenced by the presets. Use the corresponding upstream terms for each model.

```bash
export CKPT_ROOT="$HOME/checkpoints/hint"
mkdir -p "$CKPT_ROOT"

wget -O "$CKPT_ROOT/groundingdino_swint_ogc.pth" \
  https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
wget -O "$CKPT_ROOT/sam2.1_hiera_small.pt" \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt

hf download Qwen/Qwen3-VL-8B-Instruct --local-dir "$CKPT_ROOT/Qwen3-VL-8B-Instruct"
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir "$CKPT_ROOT/Qwen3-VL-2B-Instruct"
```

| Component | When needed | Where to set the path |
| --- | --- | --- |
| GroundingDINO | Local scene detection with `reset_detector: dino` | `grounding.dino.checkpoint` |
| Qwen3-VL-8B | Local Slow reasoning | `vlm.model_path` or `QWEN_MODEL_PATH` for the shared local backend |
| Qwen3-VL-2B | Fast VLM monitoring | `agents.fast.model.model_path` |
| SAM 2.1 | Object mask propagation | `tracker.sam2_checkpoint` and `tracker.sam2_model_cfg` |
| Trained router | Predicted stages | `stage_source.predict.checkpoint` from [router training](docs/agent.md#router-training) |
| π₀.₅ | Base parameters for training or a trained checkpoint for serving | [Policy configuration](docs/pi_policy.md) |

Some presets select SAM 2.1 Large. To use the Small weights above, also set `tracker.sam2_model_cfg: configs/sam2.1/sam2.1_hiera_s.yaml`. This path is relative to the SAM 2 package. Paste absolute checkpoint paths into a [child YAML](docs/agent.md#shared-agent-settings). Shell variables such as `$CKPT_ROOT` remain literal in YAML.

### Hosted models

Astra is a configuration of the `online_vlm` backend. Verify model access, endpoint, data permissions and billing before sending observations. Selected frames, the goal, action history and review context may leave the machine. Keep credentials in the process environment. Do not put keys in YAML, shell history, logs or shared run manifests.

| Example | Transport | Environment |
| --- | --- | --- |
| [Shared Astra](configs/agent/slow/astra.yaml) | Responses | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`. Check `agents.slow.model.model` against your deployment. |
| [Local classify preset](configs/inference/local/classify_slow_astra_fast_vlm_local.yaml) | Chat Completions | `HINT_SLOW_BASE_URL`, `HINT_SLOW_MODEL`, `HINT_SLOW_API_KEY` |

Use an API prefix ending in `/v1` when required by your provider. The backend appends the operation path. For the shared Responses preset, Bash can read the key without displaying it.

```bash
read -rsp "API key " OPENAI_API_KEY
echo
export OPENAI_API_KEY
```

The `local` and `remote` directory names describe deployment presets. Check the effective Slow backend to determine whether a run sends requests.
