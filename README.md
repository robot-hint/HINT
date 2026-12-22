<div align="center">
  <h1>HINT: Efficient Agent-Policy Coordination with Grounded Intent Steering for Robotic Manipulation</h1>

  <p>
    <a href="https://github.com/zming-Mei">Mingyu Mei</a><sup>1</sup>,
    <a href="https://github.com/xuhaojie026">Haojie Xu</a><sup>1</sup>,
    <a href="https://tonyfang.net/">Hongjie Fang</a><sup>2,†</sup>,
    <a href="https://github.com/orgs/ZJU-RVIL/people/kirchhoff114514">Shihao Jin</a><sup>1</sup>,
    <a href="https://github.com/SelfGala">Zibo Dai</a><sup>1</sup>,
    <a href="https://github.com/Clement1na">Qihao Cheng</a><sup>1</sup>,
    <a href="mailto:3240103193@zju.edu.cn">Zhengrui Lv</a><sup>1</sup>,
    <a href="https://www.linkedin.com/in/shiruntang/">Shirun Tang</a><sup>3</sup>,
    <a href="mailto:panding@zju.edu.cn">Ding Pan</a><sup>1</sup>,
    <a href="mailto:icomputing@126.com">Guang Chen</a><sup>1,4</sup>,
    <a href="mailto:zhaoxinyue@zju.edu.cn">Xinyue Zhao</a><sup>1</sup>,
    <a href="https://person.zju.edu.cn/en/shenhl">Huiliang Shen</a><sup>1</sup>,
    <a href="https://www.mvig.org/">Cewu Lu</a><sup>2</sup>,
    <a href="https://person.zju.edu.cn/en/zaixinghe">Zaixing He</a><sup>1,†</sup>
  </p>

  <p>
    <sup>1</sup>Zhejiang University &ensp;
    <sup>2</sup>Shanghai Jiao Tong University &ensp;
    <sup>3</sup>Noematrix &ensp;
    <sup>4</sup>EndlessAI
  </p>
  <p><sup>†</sup>Corresponding authors.</p>

  <p>
    <a href="https://arxiv.org/abs/2609.02653">
      <img src="https://img.shields.io/badge/Paper-arXiv%3A2609.02653-b31b1b.svg" alt="Earlier arXiv preprint">
    </a>
    <a href="https://robot-hint.github.io/">
      <img src="https://img.shields.io/badge/Project-Website-blue.svg" alt="Project Website">
    </a>
  </p>
</div>

HINT coordinates a reasoning agent, a monitoring agent and an action policy
for long-horizon robot manipulation. The slow agent decides *what* to do and
*where* to act. The fast agent selects *which* camera to use, tracks the target
and decides *when* to invoke reasoning. Between updates, the tracked mask
steers the policy through visual highlighting and token-level attention bias
without adding trainable parameters to the policy backbone.

<p align="center">
  <img src="assets/teaser.jpg" alt="HINT for fruit–vegetable sorting, peg insertion, word spelling and zero-shot kitchenware sorting" width="100%">
</p>

## 📁 1. Repository Structure

```text
HINT/
├── src/hint/
│   ├── agents/
│   │   ├── slow/          # task management, semantic grounding and joint reasoning
│   │   └── fast/          # router, VLM monitor, tracking and intent management
│   ├── tools/             # shared VLM and detector backends
│   ├── core/              # contracts, events, task state and configuration
│   ├── interface/         # visual highlighting and attention priors
│   ├── runtime/           # frame processing and session state
│   ├── tasks/             # task specifications and hooks
│   ├── serving/           # HINT FastAPI service
│   └── dataset_export/    # offline LeRobot data processing
├── policy/pi/             # π₀.₅ training and serving (OpenPI)
├── configs/
│   ├── agent/             # Slow and Fast model settings, router training
│   ├── data/              # offline dataset preparation
│   ├── inference/         # local and remote deployment presets
│   ├── robots/            # robot calibration
│   └── tasks/             # task definitions and prompts
├── docs/                  # usage guides
├── scripts/               # launchers
├── SETUP.md               # environment and checkpoints
└── install.sh             # installation script
```

---

## ⚙️ 2. Environment Setup

Run the following commands from the repository root.

```bash
conda create -n hint python=3.11 -y
conda activate hint
bash install.sh
```

HINT (PyTorch) and π₀.₅ (JAX) share one conda environment and run in
separate processes. See [SETUP.md](SETUP.md) for CUDA requirements and
[checkpoint downloads](SETUP.md#checkpoints).

Replace `/path/to/` placeholders with your local dataset and checkpoint paths.
Use absolute paths in YAML. HINT does not expand `$HOME` or `$CKPT_ROOT`.

---

## 🧩 3. Configuration

Copy a preset and update the paths for your machine. The `extends` field
resolves parent files relative to the child YAML. Nested maps merge and
lists replace inherited lists.

| What | YAML or configuration | Guide |
| --- | --- | --- |
| Task specification | `configs/tasks/` | [Add a task](docs/task_configuration.md) |
| Offline dataset preparation | `configs/data/` | [Data annotation](docs/data.md) |
| Online HINT service | `configs/inference/` | [Deployment](docs/deploy.md) |
| Slow agent | `configs/agent/slow/` | [Qwen and Astra](docs/agent.md#slow-agent) |
| Fast router | `configs/agent/fast/router/` | [Router training](docs/agent.md#router-training) |
| Fast VLM | [Inference](configs/agent/fast/vlm/inference.yaml) · [Monitor](configs/agent/fast/vlm/monitor.yaml) | [Action monitoring](docs/agent.md#fast-vlm) |
| Robot calibration | `configs/robots/piper.yaml` | [Observation format](docs/deploy.md#observation-format) |
| π₀.₅ | `policy/pi/src/openpi/training/config.py` | [Policy training and serving](docs/pi_policy.md) |

The main experiments use Qwen3-VL-8B with a trained router. To run without
router training, choose a [Fast VLM preset](docs/deploy.md#inference-presets).

Select the task with `task.name`. The [inference presets](docs/deploy.md#inference-presets)
use `<task>_slow_<astra|qwen>_fast_<router|vlm>_<local|remote>.yaml`.
The suffix selects a deployment environment. For Astra, check the
[hosted model settings](SETUP.md#hosted-models) before sending camera frames
and task context to the provider.

---

## 🚀 4. Training

### 4.1 Prepare π₀.₅ data

First, [annotate stages](docs/data.md#step-1-annotate-stages)
with Fast VLM or by hand. If your recordings already have `stage_id_gt`,
go directly to [Step 2. Annotate the Visual Grounded Intent Interface and Subtasks](docs/data.md#step-2-annotate-the-visual-grounded-intent-interface-and-subtasks).
Check the highlighted views, attention maps and per-frame instructions on
one episode before exporting the full dataset.

### 4.2 Train π₀.₅

For word spelling, set `PI05_BASE_PARAMS` and the `pi05_piper_spell_HINT`
dataset path in [config.py](policy/pi/src/openpi/training/config.py).
The [training script](policy/pi/train.sh) computes normalization statistics
and starts training.

```bash
cd policy/pi
bash train.sh
```

See the [π₀.₅ guide](docs/pi_policy.md#training) for GPU requirements and
checkpoint paths.

If you choose the Fast router for inference and need a checkpoint, follow
the [router training guide](docs/agent.md#router-training).

---

## 🤖 5. Inference

Start HINT and the policy in separate terminals from the repository root.
The example below runs word spelling with Qwen and the trained router.
HINT serves HTTP on port **8000** and the policy serves WebSocket requests
on port **8001**.

**HINT service.** Set the model and router checkpoint paths in the
[spelling preset](configs/inference/remote/letter_slow_qwen_fast_router_remote.yaml).

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_agent.sh \
  --config configs/inference/remote/letter_slow_qwen_fast_router_remote.yaml
```

**π₀.₅.** Set `CHECKPOINT_DIR` in [inference.sh](policy/pi/inference.sh)
to a saved step. Update `deploy.policy_url` in the HINT preset if you
change the policy host or port.

```bash
curl -fsS http://127.0.0.1:8000/health
cd policy/pi
bash inference.sh
```

Send the three raw camera views, episode prompt and state history to
[HINT `POST /infer`](docs/deploy.md#piper-deployment). HINT selects the
instruction, prepares the views and sends the current state and grounding to
[π₀.₅](docs/pi_policy.md#inference). The robot receives an action chunk and
the current task status from HINT.

---

## 🙏 Acknowledgement

We thank [OpenPI (π₀ / π₀.₅)](https://github.com/Physical-Intelligence/openpi),
[SAM 2](https://github.com/facebookresearch/sam2),
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL),
and [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) for their open-source contributions.

## 📄 License

This repository is released under the [Apache License 2.0](LICENSE).
Third-party components keep their original licenses (OpenPI, SAM 2, Grounding DINO, Qwen).

---

## 📚 Citation

If you find HINT useful, please cite:

```bibtex
@misc{mei2026hintefficientagentpolicycoordination,
      title={HINT: Efficient Agent-Policy Coordination with Grounded Intent Steering for Robotic Manipulation}, 
      author={Mingyu Mei and Haojie Xu and Hongjie Fang and Shihao Jin and Zibo Dai and Qihao Cheng and Zhengrui Lv and Shirun Tang and Ding Pan and Guang Chen and Xinyue Zhao and Huiliang Shen and Cewu Lu and Zaixing He},
      year={2026},
      eprint={2609.02653},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2609.02653}, 
}
```
