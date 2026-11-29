# V5.3 封边扫掠训练交接

## 本机续跑结果（2026-11-29）

四组各完成 42 轮 PPO，随后在锁定权重上完成一次 600 态留出评估。Full Best Teacher 为第 18 轮。权重 SHA-256 为 `3f2ff3ff21ab5ef29025924f017f4bca045856cc18c64c1a8c42e9ffe4c64a70`。[下载 Best Teacher checkpoint](https://github.com/pig27777/yam-bag-rl/blob/b3432541f10f98431df668263d29406c19312ac5/runs/policy-v53-alt-train/exported_teacher/best_teacher_checkpoint.pt)

Full 在 IID 留出集的入篮率为 60.50%，Top-1 Regret 为 18.00 个百分点。相比两个固定扫掠基线均高 2.00 个百分点，两个 95% 置信区间均包含零。接 View 准入为 **FAIL**。

## 暂停时的交接记录（17:21）

本机于 2026-11-29 17:21:13（上海时间）保存第四组 Selector checkpoint 后停止。四组各完成 8,192 条训练前缀与 32 个刷新 epoch。PPO 已完成 0/42 轮，600 个封存留出态尚未使用。

| 角色 | 保存 epoch | 256 态 Top-1 | 成对排序 | cross 收益 |
| --- | --- | --- | --- | --- |
| `full` | 28 | 57.42% | 86.44% | +3.52 pp |
| `independent_kin` | 24 | 57.42% | 86.33% | +4.69 pp |
| `fixed_absolute_matched_selector` | 26 | 54.30% | 86.41% | +0.78 pp |
| `fixed_scaled_matched_selector` | 24 | 54.69% | 86.31% | +1.56 pp |

Full 尚未达到 64% 的刷新 Top-1 目标。当前权重供后续 PPO 使用，Best Teacher 将在末轮选模和留出评估后导出。

封边扫掠安全复验通过。全仓 70 项测试通过，穿筐 0 次，Close 重叠 0 mm，无 Try 顶面假捕获 0/64，保护卸载 8.98%。

## 新机接续

将本机的 `v53-training-handoff.tar.gz` 拷到新机。恢复包内含四组 V5.2 热启动输入和四组 V5.3 刷新权重。在干净的发布分支 checkout 根目录执行下列命令。[CUDA Python 环境和仿真资产说明](README.md)

```bash
git pull --ff-only origin delivery/v53-rim-config
tar -xzf /path/to/v53-training-handoff.tar.gz
scripts/run_policy_v53.sh prepare
scripts/run_policy_v53.sh tests
scripts/run_policy_v53.sh phase1
scripts/run_policy_v53.sh train-only
```

训练入口会继续使用恢复的四组 Selector checkpoint，完成四组 PPO 各 42 轮。全部完成后，在选定主机执行一次 `scripts/run_policy_v53.sh held-out`，评估封存态并导出 Teacher。

恢复包 SHA-256 为 `bfaaf9f0918390c4b2c466de2f551b462aef4c4f9ba01ef5223f294374d7cc4a`。
