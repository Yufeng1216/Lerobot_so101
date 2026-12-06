<div align="center">

<img src="assets/hero.webp" alt="SO-101 机器人学习：在低成本机械臂上比较 ACT、Diffusion Policy、SmolVLA 和 π₀.₅" width="100%" />

<br />

[English](README.md) · **简体中文**

![LeRobot](https://img.shields.io/badge/🤗_LeRobot-0.7.0-FFD21E?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_12.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Windows](https://img.shields.io/badge/Windows_11-native-0078D4?style=flat-square&logo=windows&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-Hub_%7C_Jobs-FF9D00?style=flat-square&logo=huggingface&logoColor=white)

</div>

四个机器人学习策略（5200 万到 41 亿参数）用同一份 50 条遥操作示范训练，再加一个**免训练的 VLM 智能体**，
在低成本的 **SO-101** 机械臂上用同一套方法评估：每个 40 次真机试验。

**任务：** 从 5 个标记点之一抓起毛绒玩具，放进盒子。**数据：** [`Yufeng1216/so101_pick_place`](https://huggingface.co/datasets/Yufeng1216/so101_pick_place)（50 条示范）。

| ACT · 点位 ⑤ | Diffusion Policy · 点位 ② | SmolVLA · 点位 ③ |
|---|---|---|
| ![ACT 运行](assets/act_success.gif) | ![Diffusion Policy 运行](assets/diffusion_success.gif) | ![SmolVLA 运行](assets/smolvla_success.gif) |

| π₀.₅ · 点位 ④ | VLM 智能体（Claude Haiku 5.5）· 点位 ⑤ |
|---|---|
| ![π₀.₅ 运行](assets/pi05_success.gif) | ![VLM 智能体运行](assets/vlm_agent_success.gif) |

<sub>评估录像，2 倍速（左俯视、右腕部相机）。VLM 智能体是单独录的演示，3 倍速，剪掉了思考时的停顿；这次实际用了 122 秒。</sub>

## 策略

| 策略 | 参数量 | 思路 |
|---|---|---|
| **ACT**（[Zhao et al., 2023](https://arxiv.org/abs/2304.13705)） | 52 M | CVAE + Transformer，一次预测 100 步动作块 |
| **Diffusion Policy**（[Chi et al., 2023](https://arxiv.org/abs/2303.04137)） | 278 M | 1D U-Net 对动作序列去噪（DDIM 采样） |
| **SmolVLA**（[Shukor et al., 2025](https://arxiv.org/abs/2506.01844)） | 450 M | 预训练小 VLM + flow matching 动作专家 |
| **π₀.₅**（[Physical Intelligence, 2025](https://arxiv.org/abs/2504.16054)） | 4.1 B | PaliGemma + flow matching 动作专家，全量微调 |
| **VLM 智能体 + IK** | Claude Haiku 5.5 | 通过 `move_to` / `gripper` / `done` 工具决定每一步；不训练，不用示范 |

各策略都用论文 / LeRobot 的默认配置，只改硬件逼着改的地方。光照一致，5 个点 × 8 次，一个策略测完再测下一个（[评估协议](docs/08_evaluation.zh-CN.md)）。

## 结果

| 策略 | 成功 | 95% 区间 | 各点位 ①②③④⑤ | 成功用时 | 记录 · 录像 |
|---|---|---|---|---|---|
| ACT | **14/40**（35%） | 22–51% | 1 · 0 · 2 · 6 · 5 | 12 s | [act](results/act.zh-CN.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/rollout_eval_act) |
| Diffusion Policy | **25/40**（62.5%） | 47–76% | 6 · 6 · 4 · 7 · 2 | 15 s | [diffusion](results/diffusion.zh-CN.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/rollout_eval_diffusion) |
| SmolVLA | **26/40**（65%） | 50–78% | 2 · 3 · 7 · 7 · 7 | 14 s | [smolvla](results/smolvla.zh-CN.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/rollout_eval_smolvla) |
| π₀.₅ | **34/40**（85%） | 71–93% | 7 · 5 · 7 · 8 · 7 | 11 s | [pi05](results/pi05.zh-CN.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/rollout_eval_pi05) |
| VLM 智能体 + IK | **29/40**（72.5%） | 57–84% | 7 · 6 · 7 · 4 · 5 | 92 s | [vlm_agent](results/vlm_agent.zh-CN.md) · [🤗](https://huggingface.co/datasets/Yufeng1216/vlm_agent_eval_logs) |

<sub>成功 = 30 秒内把玩偶放进盒子（VLM 智能体：25 次模型调用之内）。区间：Wilson。用时：成功那几次的中位数。
Fisher 精确检验：其余四个都好于 ACT（p ≤ 0.025）；π₀.₅ 好于 Diffusion（p = 0.041）；其他之间分不出差别。</sub>

![五个策略各点位的成功率](assets/results.svg)

| 策略 | 训练 | 推理 | 模型 |
|---|---|---|---|
| ACT | 5 万步，4 h，RTX 3070 Laptop | ~47 ms，RTX 3070 Laptop | [🤗](https://huggingface.co/Yufeng1216/act_so101_pick_place) |
| Diffusion Policy | 10 万步，≈4 h，V100 | ~200 ms，RTX 3070 Laptop | [🤗](https://huggingface.co/Yufeng1216/diffusion_so101_pick_place) |
| SmolVLA | 2 万步，≈14 h，V100 | ~0.38 s，RTX 3070 Laptop | [🤗](https://huggingface.co/Yufeng1216/smolvla_so101_pick_place) |
| π₀.₅ | 3000 步，7.1 h，A100（≈ $18） | ~0.45 s，A10G（远程） | [🤗](https://huggingface.co/Yufeng1216/pi05_so101_pick_place) |
| VLM 智能体 + IK | 不训练 | 每次决策 ~9 秒（API + 机械臂运动） | Claude Haiku 5.5 |

**简单总结**

- **预训练很值：** π₀.₅ 最稳（34/40），两个 VLA 只要抓起来就没掉过；从零训练的 ACT 只有 14/40。
- **通用模型也能走得很远：** 只给量出来的几何信息和四个工具，Claude Haiku 放进去 29/40 次。
- **但它很慢：** 成功一次要 92 秒，训练出来的策略只要 11–15 秒；它在紧挨箱壁的 ④ 号点最弱。

## 仓库结构

```text
config/     机器人配置模板和机械臂标定
scripts/    硬件检查、录数据、训练、评估（Windows 笔记本）
cloud/      Slurm 集群和 Hugging Face Jobs（训练、π₀.₅ 推理）
zero_shot/  VLM 智能体：运动学、相机标定、智能体循环
docs/       教程，一个阶段一个文件（中英文）
results/    逐次的评估记录表
```

## 快速开始

```powershell
python scripts/find_hardware.py                                       # 查串口和相机（docs/01）
.\scripts\robot.ps1 record -Name so101_pick_place -Episodes 10        # 录示范（docs/03）
.\scripts\train.ps1 act                                               # 笔记本上训练（docs/04–07）
.\scripts\robot.ps1 eval -Policy <模型目录> -Name act -Episodes 5     # 评估（docs/08）
```

装环境见 [docs/00](docs/00_environment.zh-CN.md)。π₀.₅ 加 `-Remote`，服务端在云端（[docs/07](docs/07_pi05.zh-CN.md)）；智能体用 `python -m zero_shot.agent`（[docs/09](docs/09_zero_shot_vlm.zh-CN.md)）。

## 教程

| # | 阶段 | # | 阶段 |
|---|---|---|---|
| 0 | [Windows 环境搭建](docs/00_environment.zh-CN.md) | 5 | [Diffusion Policy](docs/05_diffusion_policy.zh-CN.md) |
| 1 | [硬件](docs/01_hardware.zh-CN.md) | 6 | [SmolVLA](docs/06_smolvla.zh-CN.md) |
| 2 | [标定与遥操作](docs/02_calibration_teleop.zh-CN.md) | 7 | [π₀.₅](docs/07_pi05.zh-CN.md) |
| 3 | [录制数据集](docs/03_data_collection.zh-CN.md) | 8 | [评估协议](docs/08_evaluation.zh-CN.md) |
| 4 | [ACT](docs/04_act.zh-CN.md) | 9 | [VLM 智能体 + IK](docs/09_zero_shot_vlm.zh-CN.md) |

工程工具不熟的话，先看[项目导读](docs/how_this_repo_works.zh-CN.md)；每个脚本在[代码讲解](docs/code_walkthrough.zh-CN.md)里逐段讲。

**硬件：** SO-101 从臂 + 主臂（飞特 STS3215 舵机），两个 USB 相机（俯视和腕部，640×480 @ 30 fps），Windows 11 笔记本，RTX 3070（8 GB）。

**许可证：** MIT（[LICENSE](LICENSE)）。基于 [LeRobot](https://github.com/huggingface/lerobot) 和开源机械臂 [SO-ARM100/101](https://github.com/TheRobotStudio/SO-ARM100)。
