"""Lock the development winners, replay the sealed suite, and export the teacher."""

from datetime import datetime, timezone
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
import torch

from ..policy_v5.rollout import collect_prefix
from ..policy_v51.evaluate import evaluate
from ..policy_v51.final import tracked_source
from ..policy_v51.run import write
from ..policy_v52.final import digest, progress_rows, verdict
from ..policy_v52.phase0 import CandidateAudit
from ..policy_v52.stage1 import ROLES, all_labels
from .environment import SweepEnvironment
from .inputs import CONFIG_DIR
from .joint import ROUNDS, load_role, save, selection_score, selection_summary
from .refresh import completed_refresh, configure, development_envs, require_pass
from .run import DEV, WORLDS


class SealedEnvironment(SweepEnvironment):
    _audit_contacts = CandidateAudit._audit_contacts

    def safety(self):
        return dict(bin_crossings=int(self.own(self.contact_crossings).sum()),
                    close_pad_overlap_max_mm=float(self.own(self.clearance)[:, 1, 2::4].max()) * 1000.)


@torch.no_grad()
def preflight(args, memory):
    configure(args)
    roles = completed_refresh(args.output)["roles"]
    models = {role: load_role(args, role, record["checkpoint"])[0].eval()
              for role, record in roles.items()}
    fixed = {name: models[name + "_matched_selector"] for name in ("fixed_absolute", "fixed_scaled")}
    for index, domain in enumerate(("legacy", "iid", "ood")):
        memory.phase = "evaluator_preflight_" + domain
        env = SealedEnvironment(16, args.device, args.config)
        branches = SealedEnvironment(128, args.device, args.config, camera=False)
        env.set_domain(domain, 1. if domain == "legacy" else 0.)
        report = evaluate(models["full"], env, branches, 546912 + index, 64_300_000 + 128 * index,
                          details=True, include_oracle=True, effort_suite=True,
                          kin_policy=models["independent_kin"], fixed_policies=fixed)
        branches.safety()
        if report["worlds"] != 16 or not set(models) <= report["groups"].keys() or not report["candidate"]:
            raise RuntimeError(f"Incomplete evaluator preflight for {domain}")
        print(domain, "Evaluator wiring OK on disjoint development cases", flush=True)
        del env, branches
        torch.cuda.empty_cache()


def source_hashes():
    result = tracked_source()
    for package in ("policy_v52", "policy_v53", "bag"):
        for path in sorted((Path("src/yam_bag_rl") / package).glob("*.py")):
            result[str(path)] = digest(path)
    for path in CONFIG_DIR.glob("*.json"):
        result[str(path)] = digest(path)
    return result


def development_fixed_candidate(policy, args):
    env, branches = development_envs(args, "full")
    prefix = collect_prefix(env, policy, *DEV, probe="none")
    success, valid, _ = all_labels(env, branches, prefix)
    counts = success.sum(0).masked_fill(~valid.any(0), -1.)
    pick = int(counts.argmax())
    if counts[pick] < 0.:
        raise RuntimeError("The development suite has no physically valid static grasp")
    return dict(index=pick, successes=int(counts[pick]), seed=DEV[0], base=DEV[1], states=WORLDS)


def lock(args):
    warm = completed_refresh(args.output)
    selection = require_pass(args.output / "joint_selection.json")
    records = progress_rows(args.output)
    checkpoints, models = {}, {}
    if len(records) != len(ROLES) * ROUNDS:
        raise RuntimeError("The matched 42-round training budget is incomplete")
    for role in ROLES:
        rounds = [record for record in records if record["role"] == role]
        if [record["round"] for record in rounds] != list(range(1, ROUNDS + 1)):
            raise RuntimeError(f"The recorded rounds for {role} are incomplete")
        best = max(rounds, key=selection_score)
        if best != selection_summary(rounds)["best"] or best != selection["roles"][role]["best"]:
            raise RuntimeError(f"The checkpoint for {role} disagrees with development selection")
        path = best["checkpoint"]
        sha = digest(path)
        policy, _, state = load_role(args, role, path)
        if state["record"] != best or args.config != state["config"] or digest(path) != sha:
            raise RuntimeError(f"The checkpoint for {role} has different provenance")
        policy.load_state_dict(state["deployment"])
        models[role] = policy.eval()
        checkpoints[role] = dict(path=path, sha256=sha, round=best["round"], phase=best["phase"],
                                 development=best["development"])
    cohorts = args.config["sealed"]
    if {key: row["worlds"] for key, row in cohorts.items()} != dict(legacy=200, iid=200, ood=200):
        raise RuntimeError("Expected the sealed legacy/IID/OOD 200/200/200 cohorts")
    fixed = development_fixed_candidate(models["full"], args)
    plan = dict(checkpoints=checkpoints, fixed_candidate=fixed, config=args.config, source_sha256=source_hashes(),
                sealed=cohorts, warm_refresh=warm["roles"]["full"],
                utc=datetime.now(timezone.utc).isoformat(),
                git_head=check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    return plan, models, selection


def export(output, policy, plan, gates):
    root = output / "exported_teacher"
    root.mkdir(exist_ok=True)
    target = root / "best_teacher_checkpoint.pt"
    state = {key: value.detach().cpu() for key, value in policy.state_dict().items()}
    if any(item.is_floating_point() and not torch.isfinite(item).all() for item in state.values()):
        raise RuntimeError("The selected teacher has nonfinite parameters")
    normalization = {key: value.tolist() for key, value in state.items()
                     if key in ("geometry_center", "geometry_scale", "grasp_scale")
                     or key.endswith((".mu", ".sigma", ".units"))}
    item = plan["checkpoints"]["full"]
    manifest = dict(schema_version=1, version="V5.3", checkpoint=target.name,
                    architecture="yam_bag_rl.policy_v53.model.AlternatingPolicy",
                    state_dict_key="policy", config_key="config",
                    use_visual_cnn=False, input_space=dict(top_geometry=12, deployable_proprioception=62,
                                                           candidate_features=11, candidate_slots=32),
                    action_space=dict(probe_per_macro=13, valid_dimensions=state["action_mask"].tolist(),
                                      bounds=[-1., 1.], probe_transform="tanh", selection="masked_categorical",
                                      scaled_sweep=True, sweep_limits=plan["config"]["macro_one"]),
                    normalization=normalization, source_round=item["round"], source_phase=item["phase"],
                    source_checkpoint_sha256=item["sha256"], git_head=plan["git_head"],
                    development=plan["config"]["development"], validation=item["development"],
                    sealed_plan_sha256=digest(output / "sealed_plan.json"),
                    view_admission="PASS" if all(gates.values()) else "FAIL", view_gates=gates)
    save(target, dict(policy=state, config=plan["config"], **manifest))
    verified = torch.load(target, map_location="cpu", weights_only=True)
    policy.load_state_dict(verified["policy"], strict=True)
    if any(not torch.equal(value, verified["policy"][key]) for key, value in state.items()):
        raise RuntimeError("The exported teacher differs from the locked policy")
    manifest["sha256"] = digest(target)
    write(root / "teacher_manifest.json", manifest)
    return manifest


LABELS = dict(full="V5.3 Full", independent_kin="Independent Kin",
              fixed_absolute_matched_selector="Fixed absolute", fixed_scaled_matched_selector="Fixed scaled")


def plots(output, records, held):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, frames = plt.subplots(2, 3, figsize=(13.5, 6.5), constrained_layout=True)
    axes = frames.ravel()
    for role in ROLES:
        rows = [row for row in records if row["role"] == role]
        rounds = [row["round"] for row in rows]
        series = ([row["top1"] * 100. for row in rows], [row["regret"] * 100. for row in rows],
                  [row["bag_motion_mm"] for row in rows], [row["on_policy_mean_return"] for row in rows],
                  [row["slope_5_rounds"]["on_policy_mean_return"] for row in rows],
                  [row["policy_entropy"][2] for row in rows])
        for ax, values in zip(axes, series, strict=True):
            line, = ax.plot(rounds, values, label=LABELS[role])
            if ax is axes[2]:
                ax.plot(rounds, [row["bag_motion_median_mm"] for row in rows],
                        linestyle="--", alpha=.65, color=line.get_color())
    titles = ("Development Top-1 (%)", "Development regret (pp)", "Sweep bag motion (mm, median dashed)",
              "On-policy mean return", "5-round return slope", "Normalized Selector entropy")
    for ax, title in zip(axes, titles, strict=True):
        for boundary in (14.5, 30.5):
            ax.axvline(boundary, linestyle="--", lw=.8, color="0.55")
        ax.set(title=title, xlabel="RLOO round")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(output / "learning_curves_v53.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), constrained_layout=True)
    cohorts = ("legacy", "iid", "ood")
    x = np.arange(len(cohorts))
    for i, role in enumerate(ROLES):
        axes[0].bar(x + (i - 1.5) * .18, [100. * held[cohort]["groups"][role]["rate"] for cohort in cohorts],
                    .17, label=LABELS[role])
    axes[0].set(xticks=x, xticklabels=("Legacy", "IID", "OOD"), ylabel="Basket success (%)")
    axes[0].legend(fontsize=7)
    contrasts = [("IID", "iid", role, LABELS[role]) for role in ROLES if role != "full"]
    contrasts.extend((("IID", "iid", "cross", "Cross history"), ("OOD", "ood", "independent_kin", "Independent Kin")))
    for i, (_, cohort, name, _) in enumerate(contrasts):
        row = held[cohort]["contrasts"][name]
        if row["ci95"] is not None:
            axes[1].hlines(i, *[value * 100. for value in row["ci95"]], color="#246484")
            axes[1].scatter(row["delta"] * 100., i, color="#246484")
    axes[1].axvline(0, linestyle="--", color="0.4")
    axes[1].set(yticks=range(len(contrasts)), yticklabels=[f"{a} · {d}" for a, _, _, d in contrasts],
                xlabel="Paired difference (pp), 95% CI")
    axes[1].invert_yaxis()
    fig.savefig(output / "v53_comparison.png", dpi=170)
    plt.close(fig)


def flag(ok):
    return "PASS" if ok else "FAIL"


def interval(row):
    if row["ci95"] is None:
        return "有效配对不足"
    lo, hi = row["ci95"]
    return f"{row['delta'] * 100:+.2f} pp [{lo * 100:+.2f}, {hi * 100:+.2f}]"


def report(output, held, phase1, gates, contrasts, peak, plan, selection, crossings, close):
    iid = held["iid"]
    text = [
        "# 接 View 准入判定表", "",
        "| 门槛 | 判定 | 实测 |", "| --- | --- | --- |",
        f"| IID Selector 收敛 | {flag(gates['iid_selector'])} | 入篮 {iid['groups']['full']['rate']:.2%}，"
        f"Top-1 Regret {iid['candidate']['top1_regret'] * 100:.2f} pp |",
        f"| 打赢双开环基线 | {flag(gates['beats_absolute'] and gates['beats_scaled'])} | "
        f"固定绝对 {interval(contrasts['fixed_absolute_matched_selector'])}，"
        f"固定归一化 {interval(contrasts['fixed_scaled_matched_selector'])} |",
        f"| 历史与 Effort 双健康 | {flag(gates['cross'] and gates['iid_kin'] and gates['ood_kin'])} | "
        f"IID cross {interval(contrasts['cross'])}，IID Kin {interval(contrasts['independent_kin'])}，"
        f"OOD Kin {interval(contrasts['ood_independent_kin'])} |",
        f"| 物理与工程全绿 | {flag(gates['physics'])} | 70 passed，0 failed。穿筐 {crossings}。"
        f"Close {close:.2f} mm。无 Try 假捕获 0/64。全卡显存 {peak / 1024:.2f} GiB |", "",
        f"**接 View 准入 {flag(all(gates.values()))}**", "",
        "## 600 态独立锁定评估", "",
        "每个角色在完成 42 轮后按 256 态开发集的 Top-1、Regret、同快照排序与轮次依次选定。"
        "三个封存分布各含 200 个匹配初态。配对差值采用分层 Bootstrap 95% CI。", "",
        "| 策略 | 锁定轮次 | Legacy | IID | OOD |", "| --- | --- | --- | --- | --- |",
    ]
    for role in ROLES:
        item = plan["checkpoints"][role]
        rates = [held[cohort]["groups"][role] for cohort in ("legacy", "iid", "ood")]
        entries = [f"{row['success']}/{row['valid']} ({row['rate']:.2%})" for row in rates]
        text.append(f"| {LABELS[role]} | {item['round']} | " + " | ".join(entries) + " |")

    text += ["", "| 额外干预与 Oracle | Legacy | IID | OOD |", "| --- | --- | --- | --- |"]
    for name in iid["groups"]:
        if name in ROLES:
            continue
        rows = [held[domain]["groups"][name] for domain in ("legacy", "iid", "ood")]
        entries = [f"{row['success']}/{row['valid']} ({row['rate']:.2%})"
                   if row["rate"] is not None else "无物理有效样本" for row in rows]
        text.append(f"| {name} | " + " | ".join(entries) + " |")
    text += ["", "| Full 指标 | Legacy | IID | OOD |", "| --- | --- | --- | --- |"]
    for name in ("within", "cross", "h1_mask", "same_snapshot_effort_off", "partial", "episode", "zero",
                 "actor_off", "physical_failure", "independent_kin",
                 "fixed_absolute_matched_selector", "fixed_scaled_matched_selector"):
        rows = [interval(held[cohort]["contrasts"][name]) for cohort in ("legacy", "iid", "ood")]
        text.append(f"| {name} | " + " | ".join(rows) + " |")
    text += ["", "[逐态结果与尺寸、厚度、重心偏移细表](held_out_600.json)", "", "## 物理验证与分段收敛", ""]
    motion = phase1["measured"]["v53"]["movement"]["iid"]
    text.append(f"封边扫掠沿用归档动作，按 2.32 Nm 切向限额完成安全复验。"
                f"Press 限额为 {phase1['press_impedance_Nm']:.3f} Nm，初始命令 {motion['command_mm']:.2f} mm，"
                f"袋体位移均值 {motion['bag_mm_mean']:.2f} mm、中位数 {motion['bag_mm_median']:.2f} mm，"
                f"保护卸载率 {motion['try_unload']:.2%}。"
                "Phase 1 采用安全准入，满装和重书 Oracle 继续记录于物理审计。")
    warm = plan["warm_refresh"]
    chosen = warm["chosen"]
    dev = chosen["metrics"]
    text += ["四组各用 8,192 条前缀刷新 Selector。Full 和 Kin 的一半采用锁定封边轨迹，"
             "其余覆盖无 Try 和不同幅度 Sweep。两个固定基线采用各自的固定轨迹。"
             "同快照排序损失与成功候选的选择概率共同参与训练。",
             f"Selector 刷新选择第 {chosen['epoch']} 个 EMA epoch，Top-1 为 {dev['top1_success']:.2%}，"
             f"同快照排序为 {dev['policy_pairwise_accuracy']:.2%}，cross 收益 {interval(dev['cross'])}。"
             f"刷新指标判定 {warm['status']}。",
             "Full、Kin 及两个固定 Try 基线各完成 42 轮，每轮 8,192 条 on-policy 终末轨迹。"
             "两个固定 Try 基线在三段均训练各自的 Selector。", "",
             "| Full 阶段 | 开发 Top-1 首轮 → 末轮 | Regret 首轮 → 末轮 | 袋体移动首轮 → 末轮 | 回报首轮 → 末轮 |",
             "| --- | --- | --- | --- | --- |"]
    for name, stage in selection["roles"]["full"]["stages"].items():
        a, b = stage["first"], stage["last"]
        text.append(f"| {name}（{a['round']}–{b['round']}） | {a['top1']:.2%} → {b['top1']:.2%} |"
                    f" {a['regret'] * 100:.2f} → {b['regret'] * 100:.2f} pp |"
                    f" {a['bag_motion_mm']:.2f} → {b['bag_motion_mm']:.2f} mm |"
                    f" {a['on_policy_mean_return']:.4f} → {b['on_policy_mean_return']:.4f} |")
    full = selection["roles"]["full"]
    trend = full["stages"]["C"]["last"]["slope_5_rounds"]
    text += ["", f"阶段 B 最低 Regret 为 {100 * full['stage_b_regret_min']:.2f} pp，"
             f"≤15 pp 目标 {flag(full['stage_b_regret_target'])}。"
             f"最后五轮的回报斜率为 {trend['on_policy_mean_return']:+.5f}/轮，"
             f"开发 Top-1 斜率为 {trend['top1'] * 100:+.2f} pp/轮，袋体位移斜率为 {trend['bag_motion_mm']:+.2f} mm/轮。",
             "", "![收敛诊断](learning_curves_v53.png)", "", "![留出对比](v53_comparison.png)", "",
             "[Teacher checkpoint](exported_teacher/best_teacher_checkpoint.pt) 与 "
             "[Teacher manifest](exported_teacher/teacher_manifest.json)", ""]
    (output / "v53_final_report.md").write_text("\n".join(text))


@torch.no_grad()
def run(args, memory):
    root = args.output
    phase1 = configure(args)
    plan_file, started = root / "sealed_plan.json", root / "sealed_started.json"
    if plan_file.exists() or started.exists():
        raise RuntimeError("The one-pass holdout has already been locked")
    tests = (root / "unit_tests_final.log").read_text()
    if "70 passed" not in tests or " failed" in tests:
        raise RuntimeError("The held-out evaluation requires a passing full regression")
    test_peak = max(int(line) for line in (root / "unit_tests_memory_samples_mib.log").read_text().splitlines())
    if test_peak > 26 * 1024:
        raise RuntimeError("The regression run exceeded the memory limit")
    plan, models, selection = lock(args)
    with plan_file.open("x") as handle:
        json.dump(plan, handle, indent=2, allow_nan=False)
    fixed = {name: models[name + "_matched_selector"] for name in ("fixed_absolute", "fixed_scaled")}
    held = {}
    with started.open("x") as handle:
        json.dump(dict(plan_sha256=digest(plan_file), utc=datetime.now(timezone.utc).isoformat()), handle)
    for domain, spec in plan["sealed"].items():
        worlds = spec["worlds"]
        memory.phase = "held_out_" + domain
        env = SealedEnvironment(worlds, args.device, args.config)
        branches = SealedEnvironment(8 * worlds, args.device, args.config, camera=False)
        env.set_domain(domain, 1. if domain == "legacy" else 0.)
        row = evaluate(models["full"], env, branches, spec["seed"], spec["base"], details=True,
                       include_oracle=True, effort_suite=True, kin_policy=models["independent_kin"],
                       fixed_policies=fixed, fixed_index=plan["fixed_candidate"]["index"])
        first, second = env.safety(), branches.safety()
        row["safety"] = dict(bin_crossings=first["bin_crossings"] + second["bin_crossings"],
                             close_pad_overlap_max_mm=max(first["close_pad_overlap_max_mm"], second["close_pad_overlap_max_mm"]))
        held[domain] = row
        write(root / f"held_out_{domain}.json", row)
        print(domain, row["groups"]["full"]["rate"], row["candidate"]["top1_regret"], flush=True)
        del env, branches
        torch.cuda.empty_cache()
    write(root / "held_out_600.json", dict(states=600, checkpoints=plan["checkpoints"], cohorts=held))
    sampled = [json.loads(path.read_text())["device_peak_mib"] for path in root.glob("*_memory.json")]
    peak = max(memory.peak_mib, test_peak, *sampled)
    checks = dict(no_try_top_center=phase1["no_try_top_center"], full_regression=dict(passed=True))
    gates, contrasts, crossings, close = verdict(checks, held, peak)
    teacher = export(root, models["full"], plan, gates)
    write(root / "summary.json", dict(view_admission=flag(all(gates.values())), gates=gates, teacher=teacher,
                                     contrasts=contrasts, device_peak_mib=peak, checkpoints=plan["checkpoints"]))
    plots(root, progress_rows(root), held)
    report(root, held, phase1, gates, contrasts, peak, plan, selection, crossings, close)
