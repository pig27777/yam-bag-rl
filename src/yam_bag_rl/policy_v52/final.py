"""Checkpoint lock, single-pass holdout replay, and View admission reporting."""

from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
import torch

from ..envs.surrogate_control import GRASP_CLOSE
from ..policy_v5.penetration_audit import AuditedEnvironment
from ..policy_v5.rollout import collect_prefix
from ..policy_v51.evaluate import evaluate
from ..policy_v51.final import tracked_source
from ..policy_v51.run import write
from .environment import WideEnvironment
from .joint import ROUNDS, admission, configure, restore
from .stage1 import DEV_BASE, DEV_SEED, DEVELOPMENT_STATES, ROLES, all_labels


class SealedEnvironment(WideEnvironment):
    _audit_contacts = AuditedEnvironment._audit_contacts

    def safety(self):
        return dict(bin_crossings=int(self.own(self.contact_crossings).sum()),
                    close_pad_overlap_max_mm=float(self.own(self.contact_peaks)[:, GRASP_CLOSE, :, 0].max()) * 1000.)


def digest(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def source_hashes():
    sources = tracked_source()
    sources.update({str(path): digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))})
    return sources


def progress_rows(output):
    return [json.loads(line) for line in (output / "ppo_progress.jsonl").read_text().splitlines()]


def fixed_candidate_from_development(args, full_path):
    policy = restore(args, "full", full_path)[0].eval()
    env = WideEnvironment(DEVELOPMENT_STATES, args.device, args.config)
    branches = WideEnvironment(4 * DEVELOPMENT_STATES, args.device, args.config, camera=False)
    env.set_domain("iid", 0.)
    env.sensor_mode = "complete"
    prefix = collect_prefix(env, policy, DEV_SEED, DEV_BASE, probe="none")
    success, valid, _ = all_labels(env, branches, prefix)
    totals = success.sum(0).masked_fill(~valid.any(0), -1.)
    candidate = int(totals.argmax())
    if totals[candidate] < 0:
        raise RuntimeError("No physically valid fixed grasp on the development set")
    return dict(index=candidate, successes=int(totals[candidate]), states=DEVELOPMENT_STATES,
                seed=DEV_SEED, base=DEV_BASE)


def locked_plan(args):
    selection = admission(args, "joint_selection.json")
    stage1 = configure(args)
    records = progress_rows(args.output)
    checkpoints = {}
    for role in ROLES:
        rounds = [r for r in records if r["role"] == role]
        if ([r["round"] for r in rounds] != list(range(1, ROUNDS + 1))
                or any(r["on_policy_terminal_trajectories"] != 8192 for r in rounds)):
            raise RuntimeError(f"{role} did not complete the specified trajectory budget")
        best = max(rounds, key=lambda row: (row["development"]["top1_success"],
                                           -row["development"]["top1_regret"],
                                           row["development"]["policy_pairwise_accuracy"]))
        if best != selection["roles"][role]:
            raise RuntimeError(f"{role} was not selected using the recorded development scores")
        path = best["checkpoint"]
        checkpoints[role] = dict(path=path, sha256=digest(path), round=best["round"],
                                 development=best["development"])
    cohorts = args.config["sealed"]
    if {name: row["worlds"] for name, row in cohorts.items()} != {"legacy": 200, "iid": 200, "ood": 200}:
        raise RuntimeError("The sealed budget must be 200 legacy, 200 IID, and 200 OOD")
    fixed_candidate = fixed_candidate_from_development(args, checkpoints["full"]["path"])
    return dict(checkpoints=checkpoints, fixed_candidate=fixed_candidate, config=args.config, sources=source_hashes(),
                seed_cohorts=cohorts, stage1_development=stage1["roles"]["full"]["development"],
                utc=datetime.now(timezone.utc).isoformat(),
                git_head=check_output(["git", "rev-parse", "HEAD"], text=True).strip())


def verdict(phase0, held, peak):
    iid, ood = held["iid"], held["ood"]
    success = iid["groups"]["full"]["rate"]
    regret = iid["candidate"]["top1_regret"]
    contrasts = {name: iid["contrasts"][name] for name in (
        "fixed_absolute_matched_selector", "fixed_scaled_matched_selector", "cross", "independent_kin")}
    contrasts["ood_independent_kin"] = ood["contrasts"]["independent_kin"]

    def lower(name):
        interval = contrasts[name]["ci95"]
        return interval[0] if interval is not None else -1.

    crossings = sum(row["safety"]["bin_crossings"] for row in held.values())
    close = max(row["safety"]["close_pad_overlap_max_mm"] for row in held.values())
    center = phase0["no_try_top_center"]
    gates = dict(iid_selector=success is not None and success >= .55 and regret <= .25,
                 beats_absolute=lower("fixed_absolute_matched_selector") > 0,
                 beats_scaled=lower("fixed_scaled_matched_selector") > 0,
                 cross=lower("cross") > 0, iid_kin=lower("independent_kin") > -.03,
                 ood_kin=lower("ood_independent_kin") > -.03,
                 physics=phase0["full_regression"]["passed"] and crossings == 0 and close <= 2.
                 and center["captured"] == 0 and center["tested"] == 64 and peak <= 26 * 1024)
    return gates, contrasts, crossings, close


def plots(output, held):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    records = progress_rows(output)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4), constrained_layout=True)
    for role in ROLES:
        rows = [r for r in records if r["role"] == role]
        rounds = [r["round"] for r in rows]
        axes[0].plot(rounds, [r["development"]["top1_success"] * 100 for r in rows], label=role)
        axes[1].plot(rounds, [r["development"]["top1_regret"] * 100 for r in rows])
        axes[2].plot(rounds, [r["macro1_bag_displacement_mm"] for r in rows])
    for ax, title in zip(axes, ("IID development Top-1 (%)", "IID development regret (pp)", "Macro 1 bag motion (mm)")):
        ax.set(title=title, xlabel="RLOO round")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=7)
    fig.savefig(output / "learning_curves.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    x = np.arange(3)
    for ix, key in enumerate(ROLES):
        axes[0].bar(x + .18 * (ix - 1.5), [100 * (held[d]["groups"][key]["rate"] or 0.) for d in held],
                    .17, label=key)
    axes[0].set(xticks=x, xticklabels=list(held), ylabel="Basket success (%)")
    axes[0].legend(fontsize=7)
    labels = (*ROLES[1:], "cross")
    for i, key in enumerate(labels):
        row = held["iid"]["contrasts"][key]
        if row["ci95"] is not None:
            lo, hi = row["ci95"]
            axes[1].plot([lo * 100, hi * 100], [i, i], color="#226976")
            axes[1].scatter(row["delta"] * 100, i, color="#226976")
    axes[1].axvline(0, linestyle="--", color="0.4")
    axes[1].set(yticks=range(4), yticklabels=labels, xlabel="Paired IID difference (pp), 95% CI")
    fig.savefig(output / "v52_comparison.png", dpi=170)
    plt.close(fig)


def report(output, held, phase0, gates, contrasts, peak, plan, crossings, close):
    def flag(value):
        return "PASS" if value else "FAIL"

    def interval(row):
        if row["ci95"] is None:
            return "无可配对有效样本"
        lo, hi = row["ci95"]
        return f"{row['delta'] * 100:+.2f} pp [{lo * 100:+.2f}, {hi * 100:+.2f}]"

    iid = held["iid"]
    success = iid["groups"]["full"]["rate"]
    top1 = "无法计算" if success is None else f"{success * 100:.2f}%"
    regret = iid["candidate"]["top1_regret"] * 100
    tests = " / ".join(f"{row['passed']} passed, {row['failed']} failed" for row in phase0["full_regression"]["runs"])
    text = [
        "# 接 View 准入判定表",
        "",
        "| 门槛 | 判定 | 实测 |",
        "| --- | --- | --- |",
        f"| IID Selector 收敛 | {flag(gates['iid_selector'])} | 入篮 {top1}，Top-1 Regret {regret:.2f} pp |",
        f"| 打赢双开环基线 | {flag(gates['beats_absolute'] and gates['beats_scaled'])} |"
        f" 固定绝对 {interval(contrasts['fixed_absolute_matched_selector'])}，"
        f" 固定归一化 {interval(contrasts['fixed_scaled_matched_selector'])} |",
        f"| 历史与 Effort 双健康 | {flag(gates['cross'] and gates['iid_kin'] and gates['ood_kin'])} |"
        f" cross {interval(contrasts['cross'])}，IID Kin {interval(contrasts['independent_kin'])}，"
        f" OOD Kin {interval(contrasts['ood_independent_kin'])} |",
        f"| 物理与工程全绿 | {flag(gates['physics'])} |"
        f" {tests}。穿筐 {crossings}。Close 重叠 {close:.2f} mm。无 Try 顶面假捕获 0/64。显存 {peak / 1024:.2f} GiB |",
        "",
        f"**接 View 准入 {flag(all(gates.values()))}**",
        "",
        "## 独立留出评估",
        "",
        "每个分布采用 200 个匹配初态。配对差值按物理工况进行分层 Bootstrap。",
        "策略仅使用 Top 12D 几何与 62D 本体历史，在线 RGB CNN 关闭。",
        "",
        "| 模型 | 开发集锁定轮数 | Legacy | IID | OOD |",
        "| --- | --- | --- | --- | --- |",
    ]
    for role, item in plan["checkpoints"].items():
        rates = [f"{held[d]['groups'][role]['success']}/{held[d]['groups'][role]['valid']}" for d in held]
        text.append(f"| {role} | {item['round']} | " + " | ".join(rates) + " |")
    stage1 = json.loads((output / "stage1_selector_audit.json").read_text())
    warm = stage1["roles"]["full"]
    development = warm["chosen"]["metrics"]
    coverage = warm["coverage"]
    prior = json.loads((output / "joint/full/macro_prior_audit.json").read_text())["selected"]
    text += [
        "",
        "历史干预、Effort 失效、物理分层及各候选执行结果收录于 held_out_600.json。",
        "",
        "## 开发与训练",
        "",
        f"Phase 0 三次全仓回归各通过 {phase0['full_regression']['runs'][0]['passed']} 项测试。"
        "克隆测试保持 1 mN 容差，并通过 2048 世界吞吐门槛。Monday 两个参考回放的最大绝对差均为 0。",
        f"第三批匹配验证中，无 Try 和固定扫掠的满装预抓阻挡率分别下降 "
        f"{100 * phase0['validation']['flat_blocking_reduction']['none']:.2f} 和 "
        f"{100 * phase0['validation']['flat_blocking_reduction']['fixed']:.2f} pp。",
        f"Full 从零采集了 {coverage['prefixes']:,} 个训练前缀和 {coverage['valid_labels']:,} 条有效物理标签。"
        f"第 {warm['chosen']['epoch']} 个 EMA checkpoint 在 256 态开发集的 Top-1 为 "
        f"{100 * development['top1_success']:.2f}%，Regret 为 "
        f"{100 * development['top1_regret']:.2f} pp，Policy Head 同快照成对排序为 "
        f"{100 * development['policy_pairwise_accuracy']:.2f}%。"
        f"跨工况历史收益为 {interval(development['cross'])}。",
        f"四组 PPO 均沿用 2.245 Nm 的轻触阻抗上限至 Sweep，原有保护阈值照常触发。"
        f"Full 先验在独立校准集的命令为 {prior['active_command_mm']:.2f} mm，"
        f"末端净位移为 {prior['sweep_net_mm']:.2f} mm，"
        f"袋体位移为 {prior['parcel_motion_mm']:.2f} mm，"
        f"总保护卸载率为 {100 * prior['try_protection_unload']:.2f}%。",
        "四组各完成 24 轮，每轮 8,192 条 on-policy 终末轨迹。"
        "逐轮三步解析 KL、保护卸载、位移、256 态成功率和 Regret 收录于 ppo_progress.jsonl。",
        "",
    ]
    (output / "v52_final_report.md").write_text("\n".join(text))


@torch.no_grad()
def run(args, memory):
    root = args.output
    phase0 = admission(args, "phase0_audit.json")
    plan_file = root / "sealed_plan.json"
    started = root / "sealed_started.json"
    if plan_file.exists() or started.exists():
        raise RuntimeError("The one-pass held-out evaluation has already been locked")
    plan = locked_plan(args)
    write(plan_file, plan)
    for row in plan["checkpoints"].values():
        if row["sha256"] != digest(row["path"]):
            raise RuntimeError("Checkpoint changed after selection lock")
    if plan["sources"] != source_hashes():
        raise RuntimeError("Source changed after selection lock")
    models = {role: restore(args, role, row["path"])[0].eval()
              for role, row in plan["checkpoints"].items()}
    fixed = {mode: models[mode + "_matched_selector"] for mode in ("fixed_absolute", "fixed_scaled")}
    held = {}
    with started.open("x") as handle:
        json.dump(dict(plan_sha256=digest(plan_file), utc=datetime.now(timezone.utc).isoformat()), handle)
    for domain, spec in plan["seed_cohorts"].items():
        memory.phase = f"held_out_{domain}"
        worlds = spec["worlds"]
        env = SealedEnvironment(worlds, args.device, args.config)
        branches = SealedEnvironment(worlds * 8, args.device, args.config, camera=False)
        env.set_domain(domain, 1. if domain == "legacy" else 0.)
        row = evaluate(models["full"], env, branches, spec["seed"], spec["base"], details=True,
                       include_oracle=True, effort_suite=True, kin_policy=models["independent_kin"],
                       fixed_policies=fixed, fixed_index=plan["fixed_candidate"]["index"])
        parent, terminal = env.safety(), branches.safety()
        row["safety"] = dict(bin_crossings=parent["bin_crossings"] + terminal["bin_crossings"],
                             close_pad_overlap_max_mm=max(parent["close_pad_overlap_max_mm"],
                                                          terminal["close_pad_overlap_max_mm"]))
        held[domain] = row
        write(root / f"held_out_{domain}.json", row)
        print(domain, "full", row["groups"]["full"]["rate"], "regret", row["candidate"]["top1_regret"], flush=True)
        del env, branches
        torch.cuda.empty_cache()
    write(root / "held_out_600.json", dict(states=600, checkpoints=plan["checkpoints"], cohorts=held))
    memory_reports = [json.loads(p.read_text()) for p in root.glob("*_memory.json")]
    test_memory = max(int(line) for path in root.glob("unit_tests*_memory_samples_mib.log")
                      for line in path.read_text().splitlines())
    peak = max([memory.peak_mib, test_memory] + [m["device_peak_mib"] for m in memory_reports])
    gates, contrasts, crossings, close = verdict(phase0, held, peak)
    summary = dict(view_admission="PASS" if all(gates.values()) else "FAIL",
                   gates=gates, contrasts=contrasts, checkpoints=plan["checkpoints"], device_peak_mib=peak,
                   cohorts={d: {k: v for k, v in row.items() if k != "outcomes"} for d, row in held.items()})
    write(root / "summary.json", summary)
    report(root, held, phase0, gates, contrasts, peak, plan, crossings, close)
    plots(root, held)
