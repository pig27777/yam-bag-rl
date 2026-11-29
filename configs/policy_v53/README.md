# Policy V5.3 Rim Sweep

本分支提供 V5.3 封边扫掠、四组 Selector 刷新、42 轮交替 RLOO 和 Teacher 导出。[实验配置](rim_sweep.json) · [热启动输入与校验值](inputs.json)

Press 限额为 2.245 Nm，Sweep 切向限额为 2.32 Nm。复验命令为 32.20 mm。策略输入为退化 Top 12D 几何与 62D 本体历史，在线 RGB CNN 关闭。训练输出写入 `runs/policy-v53-alt-train/`。

## 仿真模型和资产

- V5.3 使用四块负载、外袋膜、封边褶皱及接触求解。外袋由仿真中的膜状态与程序生成的网格构成。[外袋与接触模型](../../src/yam_bag_rl/envs/surrogate_v5_physics.py) · [硬芯与工况采样](../../src/yam_bag_rl/policy_v51/domain.py) · [冻结袋体方程](../../src/yam_bag_rl/bag/) · [袋体配置](../surrogate/)
- YAM 机械臂资产包含 MJCF、引用的 STL 网格与上游许可。工位配置包含相机、篮筐和名义控制参数。[机械臂 MJCF](../../assets/yam/yam_linear_4310.xml) · [网格资产](../../assets/yam/meshes/) · [上游许可](../../assets/yam/LICENSE) · [仿真工位配置](../workstation/abc.json)

## 环境

在有 NVIDIA CUDA 的 Linux 主机上，用 Python 3.11 在克隆目录创建独立环境。下面是这次训练使用的 MuJoCo、Warp 和 CUDA PyTorch 版本。

```bash
git clone --branch delivery/v53-rim-config --single-branch https://github.com/pig27777/yam-bag-rl.git yam-v53
cd yam-v53
python3.11 -m venv .venv
.venv/bin/python -m pip install mujoco==4.0.1 mujoco-warp==4.0.1 warp-lang==1.19.0 matplotlib imageio-ffmpeg pytest
.venv/bin/python -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
```

已有专用 CUDA PyTorch 安装时，可设置 `YAM_V4_TORCH_PATH` 指向其包目录。启动器保留 `CUDA_VISIBLE_DEVICES`，并对 CUDA 阶段使用 `flock /tmp/claude-gpu.lock`。

## 热启动和训练

四个 V5.2 Stage 1 checkpoint 是热启动输入。将此前的 `runs/policy-v52-wide-scratch/` 目录或从原机拷贝的热启动包放到新主机。准备命令要求该目录包含 `stage1/<角色>/best.pt`，并校验四个文件的 SHA-256。[输入清单](inputs.json)

```bash
scripts/run_policy_v53.sh prepare --v52-run /path/to/policy-v52-wide-scratch
CUDA_VISIBLE_DEVICES=0 scripts/run_policy_v53.sh tests
CUDA_VISIBLE_DEVICES=0 scripts/run_policy_v53.sh phase1
CUDA_VISIBLE_DEVICES=0 scripts/run_policy_v53.sh train-only
```

若使用原机的 `v53-v52-stage1-inputs.tar.gz`，先将其解包到一个空目录，再把该目录传给 `prepare --v52-run`。训练按角色及分段 checkpoint 保存进度。中断后运行同一条 `train-only` 命令即可续跑。

## 锁定评估与导出

`train-only` 完成四组训练和开发集选模。选定一台主机执行一次封存评估，程序会先锁定四组权重，再评估 600 态并导出 Teacher。

```bash
CUDA_VISIBLE_DEVICES=0 scripts/run_policy_v53.sh held-out
```

完整输出在 `runs/policy-v53-alt-train/`。Teacher 权重及 manifest 位于 `exported_teacher/`。加载时使用 manifest 中的架构，以及 checkpoint 内的 `config` 和 `policy` 字段。
