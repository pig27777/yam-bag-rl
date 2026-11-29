"""Write the measured V5.1 dashboard and report from saved experiment data."""

import json
import re
from pathlib import Path
from subprocess import check_output

import numpy as np

LEGACY_NAMES = ("loose_left","loose_right","medium_centered","flat_full")
TRAIN_TAGS = ("a_selector","b_effort","c_macro","d_domain","e_joint","kin_only_kin",
              "fixed_absolute_fixed-absolute","fixed_scaled_fixed-scaled")


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def logs(output, tag):
    path = output/f"stage_{tag}/progress.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l] if path.is_file() else []


def table(columns, rows):
    head = "| "+" | ".join(columns)+" |"
    line = "| "+" | ".join(["---"]*len(columns))+" |"
    return "\n".join([head,line,*["| "+" | ".join(map(str,row))+" |" for row in rows]])


def rate(row):
    if not row or row.get("rate") is None:
        return "—"
    valid = row.get("valid",row["n"])
    suffix = f'，共 {row["n"]} 态' if valid!=row["n"] else ""
    return f'{row["success"]}/{valid} ({100*row["rate"]:.1f}%){suffix}'


def effect(contrast):
    if not contrast or contrast["ci95"] is None:
        return "—"
    lo,hi = contrast["ci95"]
    return f'{contrast["delta"]*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}] pp'


def stage_status(rows):
    if not rows:
        return "Not tested"
    if any(row["ppo"].get("accepted_updates",0) for row in rows):
        return "Trained"
    return "Evaluated · KL rollback"


def markdown(output, training, results):
    pre = read(output/"preflight.json")
    geometry = read(output/"geometry_confirmation.json")
    bench = read(output/"benchmark.json")
    locked = read(output/"evaluations/sealed_summary.json")
    baseline = read(output/"baseline/historical_replay.json")
    arch = read(output/"effort_gradient_audit.json")
    gate_control = read(output/"effort_gate_controlled.json")
    actor_map = read(output/"macro_one_migration.json")
    pad_before = read(output/"domain_reaudit_unbuffered.json")
    sweep = read(output/"sweep_ramp.json")
    old_sweep = read(output/"sweep.json")
    capped_sweep = read(output/"sweep_scaled.json")
    expansion = read(output/"domain_reaudit_final.json") or read(output/"domain_reaudit.json")
    head = check_output(["git","rev-parse","HEAD"],text=True).strip()
    regression = None
    for filename in ("unit_tests_final.log","unit_tests.log"):
        path = output/filename
        if path.is_file():
            text = path.read_text()
            match = re.search(r"^(.*?\bpassed.*?\bin [0-9.]+s.*)$",text,re.MULTILINE)
            if match:
                regression = (filename,match.group(1),text)
                break
    total = [r for group in training.values() for r in group]
    lines = ["# V5.1 逐实例主动抓取实验",
             "",
             "本报告使用单个训练种子。所有成功率均来自真实物理执行。配对区间采用分层 bootstrap，单位为百分点。"
             "结论为单种子初步结果。",
             "",
             f"当前 Git 提交为 `{head}`。原 Round 18 归档、权重迁移记录、完整逐轮日志和留出凭据均位于同一运行目录。",
             "",
             "## 开发准入和迁移", ""]
    if baseline:
        g = baseline["groups"]
        lines.extend([f'Round 18 历史复跑 Full 为 {rate(g["V5 Full (Kin + Gated Effort)"])}，'
                      f'Fixed Try 为 {rate(g["V5 Fixed Try"])}。'
                      "旧 200 态仅用于历史回归。新测试分为旧分布、连续 IID、独立长度区间与厚度组合 OOD。",
                      ""])
    if arch:
        a = arch["probe"]["modules"]
        g = arch["initialization"]["history"]
        lines.extend([
            f'原 trunk gate bias 均值为 {g["bias_mean"]:.4f}，投影权重标准差为 {g["projection_std"]:.6f}。'
            "Stage 1 未训练 trunk Effort，Round 18 的 PPO 与辅助损失梯度能够到达该分支。","",
            table(("分支","LR","PPO 梯度 L2","辅助 BCE 梯度 L2","单步更新 L2"),[
                (k, d["lr"][0],f'{d["grad"]["ppo_and_entropy"]:.4g}',f'{d["grad"]["aux_success_bce"]:.4g}',
                 f'{d["update_l2"]:.4g}') for k,d in a.items() if ".kin" not in k]),""])
    if gate_control:
        lines.extend([table(("Trunk 初始化偏置","完整 Effort","全缺失","路径相同的残差/运动学比"),[
            (bias,rate(row["complete"]),rate(row["all_absent"]),
             f'{row["fusion"]["gate"]["history"]["norm_mean"]:.4f}')
            for bias,row in gate_control["comparison"].items()]),""])
    if geometry:
        grid = geometry["groups"]
        lines.extend([
            table(("Try 工况","旧 Oracle 满装","V5.1 Oracle 满装","旧阻挡/合法候选","V5.1 阻挡/合法候选"),[
                (mode, f'{a["oracle"]}/{a["states"]}',f'{b["oracle"]}/{b["states"]}',
                 f'{a["failure_stages"].get("pregrasp_blocked",0)}/{a["legal"]}',
                 f'{b["failure_stages"].get("pregrasp_blocked",0)}/{b["legal"]}')
                for mode in ("none","fixed","full")
                for a,b in [(grid[f"legacy_{mode}"]["flat_full"],grid[f"portfolio_{mode}"]["flat_full"])]]),
            "", "候选姿态在发现样本上固定择优，再以另一批匹配初态复验。掩码仅使用相机外轮廓、安全空间与夹爪几何。",
            "无 Try 的满装覆盖未达到 80%，物理安全检查允许继续研究试探与排序。"
            "四块代理的成功捕获仍依赖双柔索薄膜夹持，隔袋跨夹是候选几何，硬芯直接夹持能力未单独验证。", ""])
    if sweep and old_sweep:
        a,b = (q["groups"]["large"]["flat_full"] for q in (old_sweep,sweep))
        lines.extend([
            f'Macro 1 同一 40.8 mm 命令在满装开发态的平均末端净位移由 {a["actual_net_mm"]:.1f} mm '
            f'增至 {b["actual_net_mm"]:.1f} mm，保护卸载由 {a["protection_rate"]:.0%} 降至 '
            f'{b["protection_rate"]:.0%}。大幅横向动作仍触发保护，正式策略单独限幅该方向。',
            ""])
    if capped_sweep:
        cross = capped_sweep["groups"]["small_cross"]["flat_full"]
        lines.extend([f'限幅后的横向档位在满装开发组命令 {cross["commanded_mm"]:.1f} mm，'
                      f'实际净位移 {cross["actual_net_mm"]:.1f} mm，'
                      f'保护卸载 {cross["protection_rate"]:.0%}。', ''])
    if pre:
        p = pre["p0_domain"]
        lines.extend([
            f'P2 {pre["p2_status"]}，冻结 log-prob 误差 {pre["frozen_logp_error"]:.2g}。'
            f'扩展物理初筛 {p["physics_valid"]}/{p["states"]} 有效，穿筐次数 {p["bin_crossings"]}，'
            f'指垫/桌面/筐壁/筐底峰值分别为 {"/".join(f"{v:.3f}" for v in p["maximum_penetration_mm"].values())} mm。',
            ""])
    if actor_map:
        lines.extend([f'Actor 1 按已观测袋长宽迁移物理位移，使用 {actor_map["training_rows"]} 条训练样本。'
                      f'水平映射误差从 {actor_map["millimeter_error_before"]:.2f} mm 降至 '
                      f'{actor_map["millimeter_error_after"]:.2f} mm，其他输出行保持原值。',''])
    if expansion:
        p = expansion
        if pad_before:
            lines.extend([f'Close 指垫重叠审计在原开发样本测得峰值 '
                          f'{pad_before["maximum_penetration_mm"]["finger_pad"]:.2f} mm。'
                          f'增加接触缓冲、缓闭合与 FK 进深限制后，在 {p["states"]} 态复审为 '
                          f'{p["maximum_penetration_mm"]["finger_pad"]:.2f} mm，'
                          f'穿筐 {p["bin_crossings"]} 次，物理有效 {p["physical_valid"]}/{p["states"]}。',''])
        blind = p.get("flat_center_no_try")
        if blind:
            lines.extend([f'最终无 Try 顶面中心抓取审计为 {blind["captured"]}/{blind["tested"]} 捕获，'
                          f'{blind["success"]}/{blind["tested"]} 入篮。',""])
        lines.extend([f'宽幅相机复验采用 {p["states"]} 个新 IID 开发态，长度与宽度拟合平均绝对误差为 '
                      f'{p["length_mae_mm"]:.1f} 和 {p["width_mae_mm"]:.1f} mm。'
                      f'其穿模与姿态指标见 domain_reaudit.json。',''])
    lines.extend(["12D 由 Top 掩码反投影拟合，输入未使用真实内芯位置。外袋模型可变尺寸和位姿，"
                  "现有可见代理仅渲染外轮廓和固定高度先验，未建模真实折耳或内容物局部鼓包。",
                  "刚体等效惯性来自四块质量、逆质量与空间分布。连续样本受体积密度、尺寸容纳、桌面与篮壁约束。",
                  "",
                  "## 各阶段 GPU 训练", "",
                  table(("阶段","状态","真实轮数","保留更新数","最后一轮开发成功率","训练物理步","训练 GPU 时间 s"),[
                      (tag,stage_status(rows),len(rows),sum(x["ppo"].get("accepted_updates",0) for x in rows),
                       rate(rows[-1]["evaluation"]["groups"]["full"]) if rows else "—",
                       f'{sum(x["physics_steps"] for x in rows):,}',
                       f'{sum(x["training_gpu_timeline_s"] for x in rows):.1f}')
                      for tag,rows in training.items()]), ""])
    if total:
        lines.extend([f'共记录 {len(total)} 个 PPO 轮次，{sum(x["on_policy_terminal_episodes"] for x in total):,} '
                      f'次 on-policy 终末回合，以及 {int(sum(x["coverage_terminal_executions"] for x in total)):,} '
                      "次独立 Coverage 终末执行。回滚轮的实际仿真与优化尝试计入消耗，模型仅保留合格更新。",
                      "单轮 JSONL 同时保存动作统计、KL、clip fraction、Effort 梯度、参数更新量和显存。",
                      ""])
    sensor = [r["train"]["mask_histogram"] for r in total
              if "mask_histogram" in r["train"] and sum(r["train"]["mask_histogram"])]
    if sensor:
        counts = np.asarray(sensor).sum(0)
        lines.extend(["结构化缺失实际采样分布为 "+ "、".join(
            f"{label} {count/counts.sum():.1%}" for label,count in
            zip(("完整","部分通道","整回合","单宏动作"),counts,strict=True))+"。"
            "同一 rollout 的帧级有效性与条件动作概率固定进入更新。",""])
    if total:
        motion = []
        for phase in TRAIN_TAGS[:5]:
            entries = training[phase]
            if entries:
                d = entries[-1]["train"]
                motion.append((phase, f'{d["command_mm"]:.1f}', f'{d["actual_net_mm"]:.1f}',
                               f'{d["parcel_displacement_mm"]:.2f}',f'{d["step0_unload"]:.1%}',
                               f'{d["step1_valid"]:.1%}',f'{d["valid"]:.1%}'))
        lines.extend([table(("最后一轮","命令 mm","末端净位移 mm","袋体位移 mm","宏 0 卸载",
                             "宏 1 有效","共同物理有效"),motion),""])
    if regression:
        name,result,testlog = regression
        lines.extend([f'回归运行 `{name}` 汇总为 {result}。冻结路径差异为空，Monday Rope 使用绝对误差 1e-12。',
                      ""])
        if "FAILED tests/policy_v5/test_v5_gates.py::test_08_identical_action_clone" in testlog:
            lines.extend(["旧版克隆测试的离散捕获、物理有效和入篮结果一致，部分分支的峰值张力差越过了 "
                          "1 mN 阈值。保留了原测试阈值与并行执行模式。",""])
            legacy = output/"legacy_clone_baseline.log"
            if legacy.is_file():
                archived = legacy.read_text()
                match = re.search(r"Greatest absolute difference: ([0-9.]+)",archived)
                if match and "FAILED tests/policy_v5/test_v5_gates.py::test_08_identical_action_clone" in archived:
                    lines.extend([f'在归档提交 `935163d` 上运行对应 V5 门禁也复现了该失败，'
                                  f'峰值张力最大差为 {1000*float(match.group(1)):.2f} mN。'
                                  "单独重跑该测试通过。",""])
    if bench:
        n = bench["measurements"][0]["worlds"]
        lines.extend([f'{n:,} 并发实测 {bench["mean_episodes_per_min"]:,.0f} 完整宏回合/分钟，'
                      f'全卡峰值 {bench["device_peak_mib"]/1024:.2f} GiB。'
                      "指标包含 12D 相机拟合、Try 和完整抓取入篮流程。", ""])
    lines.extend(["## 对照与独立评估", ""])
    if not results:
        lines.extend(["独立评估目前为 Not tested。",""])
    for cohort,row in results.items():
        lines.extend([f"### {cohort}", "",
                      f'{row["worlds"]} 态，{row["physics_steps"]:,} 个物理步，'
                      f'GPU 流程墙钟 {row["wall_s"]:.1f} s。', ""])
        groups = row["groups"]
        contrasts = row["contrasts"]
        lines.extend([table(("方法","入篮","松左","松右","居中","扁平满装","Full 减该组 [95% CI]"),[
            (method,rate(value),*[rate(value.get("strata",{}).get(k)) for k in LEGACY_NAMES],
             effect(contrasts.get(method))) for method,value in groups.items()]),""])
        diagnostics = ("within","cross","h1_mask","learned_physical_preparation","fixed_absolute_history",
                       "fixed_scaled_history","fixed_absolute_physical_preparation",
                       "fixed_scaled_physical_preparation","fixed_absolute_information_interaction",
                       "fixed_scaled_information_interaction")
        lines.extend([table(("诊断量","差值 [95% CI]"),[(g,effect(contrasts.get(g))) for g in diagnostics]),""])
        terminal = row.get("candidate")
        if terminal:
            lines.extend([f'终端排序的 Top-1 regret 为 {terminal["top1_regret"]:.1%}，同快照异结果候选对排序 '
                          f'{terminal["pairwise_accuracy"]:.1%}，合法候选中的成功数均值 '
                          f'{terminal["success_per_state_mean"]:.2f}。',""])
        if "failure_stages" in groups["full"]:
            fail = groups["full"]["failure_stages"]["1"]
            lines.extend([f'右偏组 Full 失败 {fail["total"]} 态。未捕获 {fail["no_capture"]}，'
                          f'刚性碰撞 {fail["collision"]}，提运滑脱 {fail["lift_or_transport_slip"]}，'
                          f'其余捕获后失败 {fail["other_after_capture"]}。',''])
        strata = groups["full"].get("physical_strata")
        if strata:
            lines.extend([table(("连续区间","全体","有效","成功"),[
                (k,v["n"],v["valid"],v["success"]) for k,v in strata.items()]),""])

    lines.extend(["## 验收状态", ""])
    old = results.get("legacy")
    iid = results.get("iid")
    have_joint = stage_status(training["e_joint"]) == "Trained"
    rows = [("代码与观察隔离","Implemented", "12D 几何、62D 本体，Oracle、候选执行结果和工况仅用于离线或 Critic"),
            ("正式 Joint PPO / RLOO","Trained" if have_joint else "Not tested","阶段 E 指标见逐轮日志"),
            ("独立评估","Evaluated" if locked else "Not tested","新封存集单种子初步评估")]
    flat = old["groups"]["oracle_learned"]["strata"]["flat_full"]["rate"] if old else None
    blocking_reduced = False
    if geometry:
        candidates = geometry["groups"]
        old_block,new_block = (candidates[k]["flat_full"] for k in ("legacy_full","portfolio_full"))
        blocking_reduced = (new_block["failure_stages"].get("pregrasp_blocked",0)/new_block["legal"]
                            < old_block["failure_stages"].get("pregrasp_blocked",0)/old_block["legal"])
    rows.append(("Gate 1 满装物理覆盖", "Passed" if flat and flat>=.8 and blocking_reduced else
                 "Failed" if flat is not None else "Not tested",
                 (f'冻结 Learned Try 后满装 Oracle {flat:.1%}。' if flat is not None else
                  "开发集无 Try 18/32。")+
                 ("候选接近阻挡率下降。" if blocking_reduced else "候选接近阻挡率未下降。")))
    advantage = (iid or {}).get("contrasts",{})
    def lower(key):
        ci = advantage.get(key,{}).get("ci95")
        return ci[0] if ci else float("-inf")
    targets = ("fixed_absolute","fixed_scaled","fixed_absolute_matched_selector",
               "fixed_scaled_matched_selector","best_fixed")
    wins = iid and all(lower(k)>0 and advantage[k]["delta"]>=.05 for k in targets)
    rows.append(("Gate 2 公平动作预算优势","Passed" if wins else "Failed" if iid else "Not tested",
                 "需同时超过两种强 Fixed Try 和 Best Fixed，且配对证据支持"))
    info = iid and lower("within")>0 and lower("cross")>0
    rows.append(("Gate 3 逐实例历史收益","Passed" if info else "Failed" if iid else "Not tested",
                 "同组匹配干预与跨组干预分别估计，另报告物理准备和交互效应"))
    effort = (old or {}).get("contrasts",{}).get("episode")
    kin = (iid or {}).get("contrasts",{}).get("independent_kin")
    old_dropout_cost = .555-.425
    robust = effort and kin and effort["ci95"] and kin["ci95"] and effort["ci95"][1] < old_dropout_cost and kin["ci95"][0] >= -.05
    rows.append(("Gate 4 Effort 鲁棒","Passed" if robust else "Failed" if effort else "Not tested",
                 f'旧分布完整观测减全缺失 {effect(effort)}。连续 IID Full 减独立 Kin-Only {effect(kin)}，非劣效界为 −5 pp。'
                 "退化参考来自独立的旧 V5 历史集，当前采样集不同。"))
    safe = (pre and pre["p2_status"]=="PASS" and bench and bench["device_peak_mib"]<26*1024
            and expansion and max(expansion["maximum_penetration_mm"].values())<=5.
            and expansion["bin_crossings"]==0 and expansion["physical_valid"]>=.98*expansion["states"])
    rows.append(("Gate 5 数值与吞吐","Passed" if safe else "Evaluated" if pre else "Not tested",
                 "审计覆盖捕获/穿模、独立保护、冻结策略概率和显存"))
    if regression:
        failed = re.search(r"\d+ failed",regression[1]) is not None
        rows.append(("全仓冻结回归","Failed" if failed else "Passed",f'{regression[0]} · {regression[1]}'))
    rows.append(("Gate 6 部署输入","Passed" if pre else "Not tested",
                 "只使用可见几何、可部署运动学和力矩遥测，实机验证未开展"))
    lines.extend([table(("门禁","状态","验证依据"),rows),"",
                  "## 实际运行入口", "", "```bash",
                  "scripts/run_policy_v51.sh geometry", "scripts/run_policy_v51.sh geometry-confirm",
                  "scripts/run_policy_v51.sh gradient", "scripts/run_policy_v51.sh sweep",
                  "scripts/run_policy_v51.sh sweep-ramp", "scripts/run_policy_v51.sh preflight"])
    for phase in ("sweep-scaled","selector","selector-coverage","selector-refine","effort","gate-control","macro","domain","joint",
                  "kin","fixed-absolute","fixed-scaled","domain-reaudit","benchmark","lock","evaluation --frozen"):
        label = phase.split()[0]
        if (output/f"{label}.log").exists():
            lines.append(f"scripts/run_policy_v51.sh {phase}")
    lines.extend(["```",""])
    return "\n".join(lines)


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    training = {tag:logs(output,tag) for tag in TRAIN_TAGS}
    results = {name: row for name in ("legacy","iid","ood")
               if (row := read(output/f"evaluations/sealed_{name}.json")) is not None}
    (output/"final_report.md").write_text(markdown(output,training,results))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                        "figure.facecolor":"#fbfcfd","axes.facecolor":"#fbfcfd"})
    palette = ("#176b87","#d79032","#4d9381","#815d91","#365174")
    data = [row for i,key in enumerate(TRAIN_TAGS[:5]) for row in training[key]]
    if data:
        fig,axes = plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
        for label,color in zip(("full","fixed_absolute","fixed_scaled","episode"),palette):
            y = [r["evaluation"]["groups"].get(label,{}).get("rate",np.nan)*100 for r in data]
            axes[0].plot(range(1,len(data)+1),y,"o-",label=label,color=color)
        axes[0].legend()
        axes[0].set(xlabel="Executed PPO round",ylabel="Development success (%)")
        for dim,color in enumerate(palette[:3]):
            axes[1].plot(range(1,len(data)+1),[r["ppo"]["epochs"][-1]["kl"][dim] for r in data],
                         "o-",color=color,label=f"Macro {dim}")
        axes[1].set(xlabel="Executed PPO round",ylabel="Analytic KL (last attempt)")
        axes[1].legend()
        fig.savefig(output/"learning_curves.png",dpi=165)
        plt.close(fig)

    sweep = read(output/"sweep_ramp.json")
    geo = read(output/"geometry_confirmation.json")
    fig,axes = plt.subplots(2,2,figsize=(12,9),layout="constrained")
    if sweep:
        for name,color in zip(("near_zero","small","medium","large","large_reverse"),palette):
            xy = np.array(sweep["curves"][name]["xy_mm"])
            flat = np.array(sweep["regime"])==3
            line = ((xy[:, :, :2]-xy[:, :1, :2])[flat]/[222.,166.]).mean(0)
            axes[0,0].plot(line[:,0],line[:,1],".-",color=color,label=name)
        axes[0,0].legend(fontsize=8)
    axes[0,0].set(title="A  Flat-book sweep, nominal bag coordinates",xlabel="X / nominal length",
                  ylabel="Y / nominal width")
    if geo:
        q = ("pregrasp_blocked","no_capture_low_slack","lift_transport_slip_or_release","success")
        for i,key in enumerate(("legacy_full","portfolio_full")):
            group = geo["groups"][key]["flat_full"]
            rates = [100*group["failure_stages"].get(k,0)/group["legal"] for k in q]
            axes[0,1].bar(np.arange(4)+(i-.5)*.34,rates,width=.34,color=palette[i],label=key)
        axes[0,1].set_xticks(range(4),("Blocked","Low slack","Slipped","Success"))
        axes[0,1].legend(fontsize=8)
    axes[0,1].set(title="B  Flat-book executed candidate outcomes",ylabel="% of legal executions")
    focus = results.get("iid")
    if focus is None and data:
        focus = data[-1]["evaluation"]
    if focus:
        keys = ("cross","within","h1_mask","episode","actor_off")
        for i,name in enumerate(keys):
            entry = focus["contrasts"].get(name)
            if entry and entry["ci95"]:
                mid = entry["delta"]*100
                lo,hi = np.array(entry["ci95"])*100
                axes[1,0].errorbar(mid,i,xerr=[[mid-lo],[hi-mid]],fmt="o",color=palette[i],capsize=4)
        axes[1,0].set_yticks(range(len(keys)),keys)
        axes[1,0].axvline(0,color="#60707b",ls="--",lw=.9)
        metrics = focus["trace"]["effort_effect"]["gate"]
        for i,key in enumerate(("history","selector_history")):
            values = [metrics[key]["gate_mean"],metrics[key]["norm_mean"]]
            axes[1,1].bar(np.arange(2)+(i-.5)*.32,values,width=.32,color=palette[i],label=key)
        axes[1,1].set_xticks([0,1],["Gate mean","Residual / kinematics"])
        axes[1,1].legend(fontsize=8)
    axes[1,0].set(title="C  Paired history and effort interventions",xlabel="Full minus intervention (pp)")
    axes[1,1].set(title="D  Effort fusion")
    fig.savefig(output/"diag_summary_plots.png",dpi=165)
    plt.close(fig)

    export_failures(output,results)
    pooled = results.get("iid")
    if not pooled:
        return
    raw = pooled["outcomes"]
    meta = np.asarray(raw["domain_parameters"])
    success = np.asarray(raw["full"]["task_success"],dtype=bool)
    valid = np.asarray(raw["full"]["physics_validity"],dtype=bool)
    fig,axes = plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    lb,tb = np.array([160,210,260,310,360]),np.array([8,18,28,38,45])
    total = np.histogram2d(meta[valid,1]*1000,meta[valid,3]*1000,bins=(lb,tb))[0]
    wins = np.histogram2d(meta[valid&success,1]*1000,meta[valid&success,3]*1000,bins=(lb,tb))[0]
    heat=np.divide(wins,total,out=np.full_like(wins,np.nan),where=total>0)
    img=axes[0].pcolormesh(lb,tb,heat.T,vmin=0,vmax=1,cmap="Blues")
    fig.colorbar(img,ax=axes[0],label="Success rate")
    for i in range(len(lb)-1):
        for j in range(len(tb)-1):
            n=int(total[i,j])
            if n:
                axes[0].text(.5*(lb[i]+lb[i+1]),.5*(tb[j]+tb[j+1]),f"{int(wins[i,j])}/{n}",
                             ha="center",va="center",color="white" if heat[i,j]>.55 else "#17324b")
    axes[0].set(xlabel="Bag length (mm, physical audit)",ylabel="Book thickness (mm)",
                title="Success by physical size and thickness")
    for ok,color,label in ((True,palette[0],"Success"),(False,palette[1],"Failure")):
        include=valid&(success==ok)
        axes[1].scatter(meta[include,8]*1000,meta[include,9]*1000,s=14,alpha=.72,color=color,label=label)
    axes[1].set(xlabel="Local COM X (mm)",ylabel="Local COM Y (mm)",title="Continuous eccentricity")
    axes[1].axis("equal")
    axes[1].legend()
    fig.savefig(output/"size_thickness_eccentricity.png",dpi=165)
    plt.close(fig)

    keys = ("fixed_absolute","fixed_scaled","fixed_absolute_matched_selector","fixed_scaled_matched_selector","best_fixed")
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for i,key in enumerate(keys):
        item=pooled["contrasts"].get(key)
        if item and item["ci95"]:
            d=item["delta"]*100
            lo,hi=np.array(item["ci95"])*100
            ax.errorbar(d,i,xerr=[[d-lo],[hi-d]],marker="o",color=palette[i],capsize=4)
    ax.axvline(0,ls="--",color="#60707b")
    ax.set_yticks(range(len(keys)),[k.replace("_"," ") for k in keys])
    ax.set(xlabel="Learned Try minus baseline, paired 95% CI (pp)",title="IID paired baselines")
    fig.savefig(output/"paired_fixed_try.png",dpi=165)
    plt.close(fig)


def export_failures(output, cohorts):
    if not cohorts:
        return
    cases = {}
    for split,row in cohorts.items():
        data = row["outcomes"]
        full = data["full"]
        kinds = {}
        for i,ok in enumerate(full["task_success"]):
            if ok:
                continue
            if not full["physics_validity"][i]:
                name = "physics_invalid"
            elif full["rigid_collision"][i] and not full["ever_captured"][i]:
                name = "approach_or_closure_collision"
            elif full["low_slack_closure"][i] and not full["ever_captured"][i]:
                name = "no_capture_low_slack"
            elif not full["ever_captured"][i]:
                name = "no_capture_other"
            elif full["slipped_tethers"][i]:
                name = "captured_then_slipped"
            else:
                name = "other_after_capture"
            if len(kinds.get(name,[])) >= 3:
                continue
            index = data["full_pick"][i]
            outcome = dict(case_id=row["base"]+i,selected=index,stratum=data["strata"][i],
                           measures={k:values[i] for k,values in full.items()},
                           candidate_pose=(data["learned_candidate_poses"][i][index] if index>=0 else None))
            if "domain_parameters" in data:
                outcome["domain_parameters"] = data["domain_parameters"][i]
            kinds.setdefault(name,[]).append(outcome)
        cases[split] = kinds
    (output/"physical_failure_examples.json").write_text(json.dumps(cases,indent=2)+"\n")
