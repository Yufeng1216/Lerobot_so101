<div align="center">

<img src="assets/hero.webp" alt="SO-101 Robot Learning: ACT, Diffusion Policy, SmolVLA and π₀.₅ on a low-cost arm" width="100%" />

<br />

**English** · [简体中文](README.zh-CN.md)

![LeRobot](https://img.shields.io/badge/🤗_LeRobot-0.7.0-FFD21E?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_12.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Windows](https://img.shields.io/badge/Windows_11-native-0078D4?style=flat-square&logo=windows&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-Hub_%7C_Jobs-FF9D00?style=flat-square&logo=huggingface&logoColor=white)

</div>

Four robot-learning policies (52 M to 4.1 B parameters) trained on the same 50 teleoperated demos, plus a **training-free VLM agent**,
all evaluated the same way on a low-cost **SO-101** arm: 40 real-robot trials each.

**Task:** pick up a plush toy from one of 5 marked spots and put it in a box. **Data:** [`Yufeng1216/so101_pick_place`](https://huggingface.co/datasets/Yufeng1216/so101_pick_place) (50 demos).

| ACT · spot ⑤ | Diffusion Policy · spot ② | SmolVLA · spot ③ |
|---|---|---|
| ![ACT rollout](assets/act_success.gif) | ![Diffusion Policy rollout](assets/diffusion_success.gif) | ![SmolVLA rollout](assets/smolvla_success.gif) |

| π₀.₅ · spot ④ | VLM agent (Claude Haiku 5.5) · spot ⑤ |
|---|---|
| ![π₀.₅ rollout](assets/pi05_success.gif) | ![VLM agent rollout](assets/vlm_agent_success.gif) |

<sub>Evaluation rollouts at 2× (overhead | wrist camera). VLM agent: a separate demo at 3× with thinking pauses cut; the attempt took 122 s.</sub>

## Policies

| Policy | Params | Idea |
|---|---|---|
| **ACT** ([Zhao et al., 2023](https://arxiv.org/abs/2304.13705)) | 52 M | CVAE + Transformer, predicts 100-step action chunks |
| **Diffusion Policy** ([Chi et al., 2023](https://arxiv.org/abs/2303.04137)) | 278 M | 1D U-Net denoises an action sequence (DDIM sampling) |
| **SmolVLA** ([Shukor et al., 2025](https://arxiv.org/abs/2506.01844)) | 450 M | pretrained small VLM + flow-matching action expert |
| **π₀.₅** ([Physical Intelligence, 2025](https://arxiv.org/abs/2504.16054)) | 4.1 B | PaliGemma + flow-matching expert, full fine-tune |
| **VLM agent + IK** | Claude Haiku 5.5 | decides every step through `move_to` / `gripper` / `done` tools; no training, no demos |

Each policy uses its paper / LeRobot defaults, changed only where the hardware forces it. Same lighting, 5 spots × 8 trials, one policy at a time ([protocol](docs/08_evaluation.md)).

## Results

| Policy | Success | 95% CI | Per spot ①②③④⑤ | Time to success | Sheet · videos |
|---|---|---|---|---|---|
| ACT | **14/40** (35%) | 22–51% | 1 · 0 · 2 · 6 · 5 | 12 s | [act](results/act.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/rollout_eval_act) |
| Diffusion Policy | **25/40** (62.5%) | 47–76% | 6 · 6 · 4 · 7 · 2 | 15 s | [diffusion](results/diffusion.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/rollout_eval_diffusion) |
| SmolVLA | **26/40** (65%) | 50–78% | 2 · 3 · 7 · 7 · 7 | 14 s | [smolvla](results/smolvla.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/rollout_eval_smolvla) |
| π₀.₅ | **34/40** (85%) | 71–93% | 7 · 5 · 7 · 8 · 7 | 11 s | [pi05](results/pi05.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/rollout_eval_pi05) |
| VLM agent + IK | **29/40** (72.5%) | 57–84% | 7 · 6 · 7 · 4 · 5 | 92 s | [vlm_agent](results/vlm_agent.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/vlm_agent_eval_logs) |

<sub>Success = toy released in the box within 30 s (VLM agent: 25 model calls). CI: Wilson. Time: median over successes.
Fisher's exact test: all four are better than ACT (p ≤ 0.025); π₀.₅ beats Diffusion (p = 0.041); the others are not distinguishable.</sub>

![Per-spot success of all five policies](assets/results.svg)

| Policy | Training | Inference | Model |
|---|---|---|---|
| ACT | 50k steps, 4 h, RTX 3070 Laptop | ~47 ms, RTX 3070 Laptop | [🤗](https://huggingface.co/Yufeng1216/act_so101_pick_place) |
| Diffusion Policy | 100k steps, ≈4 h, V100 | ~200 ms, RTX 3070 Laptop | [🤗](https://huggingface.co/Yufeng1216/diffusion_so101_pick_place) |
| SmolVLA | 20k steps, ≈14 h, V100 | ~0.38 s, RTX 3070 Laptop | [🤗](https://huggingface.co/Yufeng1216/smolvla_so101_pick_place) |
| π₀.₅ | 3k steps, 7.1 h, A100 (≈ $18) | ~0.45 s, A10G (remote) | [🤗](https://huggingface.co/Yufeng1216/pi05_so101_pick_place) |
| VLM agent + IK | none | ~9 s per decision (API + arm motion) | Claude Haiku 5.5 |

**In short**

- **Pretraining pays off:** π₀.₅ was the most reliable (34/40), and neither VLA ever dropped a grasped toy; ACT from scratch managed 14/40.
- **A general model gets surprisingly far:** with only measured geometry and four tools, Claude Haiku placed the toy 29/40 times.
- **But it is slow:** 92 s per success against 11–15 s for the trained policies; weakest at spot ④, next to the box wall.

## Repository

```text
config/     robot config template and arm calibration
scripts/    hardware checks, recording, training, evaluation (Windows laptop)
cloud/      Slurm cluster and Hugging Face Jobs (training, π₀.₅ inference)
zero_shot/  the VLM agent: kinematics, camera calibration, agent loop
docs/       tutorial, one file per stage (English / Chinese)
results/    per-trial evaluation sheets
```

## Quick start

```powershell
python scripts/find_hardware.py                                       # ports and cameras (docs/01)
.\scripts\robot.ps1 record -Name so101_pick_place -Episodes 10        # record demos (docs/03)
.\scripts\train.ps1 act                                               # train on the laptop (docs/04–07)
.\scripts\robot.ps1 eval -Policy <model dir> -Name act -Episodes 5    # evaluate (docs/08)
```

Setup: [docs/00](docs/00_environment.md). π₀.₅ runs with `-Remote` and a cloud server ([docs/07](docs/07_pi05.md)); the agent with `python -m zero_shot.agent` ([docs/09](docs/09_zero_shot_vlm.md)).

## Tutorial

| # | Stage | # | Stage |
|---|---|---|---|
| 0 | [Environment (Windows)](docs/00_environment.md) | 5 | [Diffusion Policy](docs/05_diffusion_policy.md) |
| 1 | [Hardware](docs/01_hardware.md) | 6 | [SmolVLA](docs/06_smolvla.md) |
| 2 | [Calibration and teleoperation](docs/02_calibration_teleop.md) | 7 | [π₀.₅](docs/07_pi05.md) |
| 3 | [Recording a dataset](docs/03_data_collection.md) | 8 | [Evaluation protocol](docs/08_evaluation.md) |
| 4 | [ACT](docs/04_act.md) | 9 | [VLM agent + IK](docs/09_zero_shot_vlm.md) |

New to the tooling? Read [how this repo works](docs/how_this_repo_works.md); every script is explained in the [code walkthrough](docs/code_walkthrough.md).

**Hardware:** SO-101 follower + leader arm (Feetech STS3215), two USB cameras (overhead and wrist, 640×480 @ 30 fps), Windows 11 laptop with an RTX 3070 (8 GB).

**License:** MIT ([LICENSE](LICENSE)). Built on [LeRobot](https://github.com/huggingface/lerobot) and the [SO-ARM100/101](https://github.com/TheRobotStudio/SO-ARM100) arm.
