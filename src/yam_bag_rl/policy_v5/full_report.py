"""Build the final experiment report from measured V5 artifacts."""

import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def percent(x):
    return "—" if x is None else f"{100*x:.2f}%"


def ci(row):
    award = row.get("ci95")
    if not award:
        return "—"
    return f"{100*row['delta']:+.2f} pp [{100*award[0]:+.2f}, {100*award[1]:+.2f}]"


def text_table(columns, rows):
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(map(str,line)) + " |" for line in rows)
    return lines+[""]


def report(output):
    summary = load(output/"summary.json")
    a = load(output/"calibration_and_penetration.json")
    b = load(output/"visual_dr_audit.json")
    stage1 = load(output/"warm_start.json")
    prior_stage1 = load(output/"stage1-attempt-1"/"warm_start.json")
    prior_clock = load(output/"stage1-attempt-1"/"summary.json").get("stage1_wall_seconds",0.)
    held = load(output/"held_out.json")
    video = load(output/"video.json")
    prewarm = load(output/"prewarm_visual_exploration.json")
    postwarm = load(output/"exploration_calibration.json")
    ppo_path = output/"ppo_progress.jsonl"
    ppo = [json.loads(line) for line in ppo_path.read_text().splitlines()] if ppo_path.exists() else []
    checks = a.get("phase_a",{})
    out = ["# Yam_B Policy V5 校准与留出报告",""]
    out += text_table(("门禁","状态"),((name,state) for name,state in (
        ("Phase A 实体接触、演示蒙皮、Effort 与 Macro 0",checks.get("status","NOT TESTED")),
        ("Phase B 贴图、顶视拟合、双视角与 2,048 路",b.get("status","NOT TESTED")),
        ("Stage 1 温启动",summary.get("stage1","NOT TESTED")),
        ("Stage 2 RLOO PPO",summary.get("stage2","NOT TESTED")),
        ("200 态锁定留出",summary.get("held_out","NOT TESTED")),
        ("三视角学习策略演示",video.get("status","NOT TESTED")),
    )))
    out += ["主策略输入使用退化顶视分割拟合的 12D 几何和门控本体历史。Top 与 Wrist 的 CNN 仅参加了视觉验收。"
            "训练和评测由同一 Torch/Warp CUDA stream 驱动。","",
            f"## 实体穿模与 Wrist 几何 · {checks.get('physical_contact','NOT TESTED')} / "
            f"{checks.get('offline_skin_and_wrist','NOT TESTED')}",""]
    orig = a.get("penetration",{})
    new = a.get("penetration_calibrated",{})
    if orig and new:
        out += ["64 个开发初态使用固定 Try 和预先抽样的可见候选抓点，逐 2 ms 审计实体指垫、四块代理和工作台几何。",""]
        out += text_table(("接触对","修复前最大 mm","修复后最大 mm","修复后超过 5 mm 的初态"),
                          ((label,f"{orig['measurements'][key]['max_mm']:.3f}",
                            f"{new['measurements'][key]['max_mm']:.3f}",
                            new["measurements"][key]["worlds_over_5_mm"])
                           for key,label in (("finger_pad","指垫 / 内容物"),("table","内容物 / 桌面"),
                                             ("bin_wall","内容物 / 筐壁"),("bin_floor","内容物 / 筐底"))))
        out += [f"低于筐沿的实体穿墙事件由 {orig['under_rim_wall_crossings']} 次降至 "
                f"{new['under_rim_wall_crossings']} 次。校准后 {new['physics_valid']}/64 个初态有效，"
                f"{new['basket_deposits']} 个完成入篮。双柔索仍为单向受拉，并按有限摩擦滑脱。 "
                "[逐阶段审计](calibration_and_penetration.json)",""]
    skin = a.get("offline_skin",{})
    if skin:
        out += text_table(("开发初态","抓点","1 s 挂角","1 s 摆幅比","材料漂移 mm","指尖偏差 mm",
                           "网格伸长 %","翻转","采样残余相交 mm"),
                          ((name,row["candidate"],f"{row['keyframes']['Hold 1.0 s']['gravity_angle_deg']:.2f}°",
                            f"{row['summary']['swing_ratio']:.3f}",f"{row['summary'].get('material_drift_mm',0.):.3f}",
                            f"{row['summary'].get('model_pad_max_gap_mm',0.):.3f}",
                            f"{row['summary']['skin_max_edge_growth_percent']:.2f}",row["summary"]["skin_flips"],
                            f"{row['summary']['skin_sampled_pad_penetration_mm']:.3f}")
                           for name,row in skin.items()))
        out += ["状态 9120000 与 Flat full 保持同一初态，改用实体接触修复后能稳定悬挂的抓点。"
                "离线蒙皮投影避开桌面和指垫，表中单列了粗网格局部采样仍检测到的残余相交。"
                "Wrist 使用 6 mm 近平面参数并微调支架俯角，Flat full 和 Loose eccentric 的关键帧均有袋面可见。 "
                "[三视角接触复核](phase_a_skin_review.png)",""]

    out += [f"## Effort 消融与扣零 · {checks.get('effort','NOT TESTED')}",""]
    rows = []
    ablation = a.get("effort_ablation",{})
    names = (("clean","Clean"),("noise","仅噪声"),("deadband","仅死区"),("static_bias","仅回合偏置"),
             ("low_pass_and_sensor_delay","仅低通与观测延迟"),("dropout","仅 20% Effort 通道 dropout"),
             ("control_delay","仅命令延迟"),("gain_error","仅增益误差"),("degraded","旧退化"),
             ("degraded_tared","旧退化加扣零"))
    for key,name in names:
        if key in ablation:
            m = ablation[key]["metrics"]
            rows.append((name,*(percent(m[x]["accuracy"]) for x in ("kin_only","effort_only","full")),
                         f"{m['effort_only']['loss_from_clean_pp']:+.2f} pp"))
    if rows:
        out += text_table(("512 态同分割消融","运动学","Effort","完整历史","Effort 较 Clean 少"),rows)
    calibrated = a.get("effort_calibrated",{}).get("degraded_tared",{}).get("metrics",{})
    if calibrated:
        out += [f"校准后的 Effort 为 {percent(calibrated['effort_only']['accuracy'])}。门控完整历史为 "
                f"{percent(calibrated['gated_full']['accuracy'])}，同组纯运动学为 "
                f"{percent(calibrated['kin_only']['accuracy'])}。在 384/128 同分割上评估，混淆矩阵随 JSON 交付。"
                "扣零只用每次 Try 前空载静止帧的观测 Effort。仿真保持工程退化及 20% 通道 dropout。 "
                "[探针和混淆矩阵](calibration_and_penetration.json)","",
                "本次工程诊断使用 Effort 较旧版提高至少 10 个百分点、启用门控后较纯运动学下降至多 5 个百分点作为量化判据。"
                "强制关闭 Effort 的单测验证了运动学路径逐元素等价。","",
                "**NOT TESTED** · Yam_B 真机的噪声和延迟分布。本次使用官方 SDK 的力矩观测口径和仿真消融结果。 "
                "[I2RT 力矩观测说明](https://doc.i2rt.com/products/yam)",""]

    out += [f"## Macro 0 卸载 · {checks.get('macro0','NOT TESTED')}",""]
    safety = (("原物理未训练",a.get("exploration",{})),("校准后未训练",a.get("exploration_calibrated",{})),
              ("顶视几何训练前",prewarm),("温启动 checkpoint",postwarm))
    measures = [(name,percent(row.get("unload_rate")),percent(row.get("step1_rate")),
                 percent(row.get("valid_rate")),row.get("status","NOT TESTED")) for name,row in safety]
    if ppo:
        measures.append(("Stage 2 训练平均",percent(sum(x["step0_unload"] for x in ppo)/len(ppo)),
                         percent(sum(x["step1_valid"] for x in ppo)/len(ppo)),
                         percent(1.-sum(x["physics_invalid_fraction"] for x in ppo)/len(ppo)),
                         summary.get("stage2","NOT TESTED")))
    if held:
        safe = .05 <= held["step0_unload"] <= .15 and held["step1_valid"] >= .85
        measures.append(("200 态最终留出",percent(held["step0_unload"]),percent(held["step1_valid"]),
                         percent(min(x["valid"]/x["n"] for x in held["groups"].values())),
                         "PASS" if safe else "FAIL"))
    out += text_table(("队列","Step 0 保护卸载","Step 1 有效","物理有效","状态"),measures)
    out += ["正常轻触停止单列统计，独立保护仍按 2.2 N·m 残差上限触发。法向探索标准差初值为 0.07，"
            "水平为 0.15。",""]
    if ppo and held:
        training = sum(x["step0_unload"] for x in ppo)/len(ppo)
        tuning = "PASS" if .05 <= training <= .15 and .05 <= held["step0_unload"] <= .15 else "FAIL"
        out += [f"**{tuning}** · 训练期与留出期卸载率同处于目标区间的检查。留出比训练平均少 "
                f"{100*(training-held['step0_unload']):+.2f} 个百分点。",""]
    else:
        out += ["**NOT TESTED** · 训练期和留出期卸载率一致性。",""]

    out += [f"## 视觉域随机化 · {b.get('status','NOT TESTED')}",""]
    if b.get("independence"):
        diversity = b["independence"]
        chance = min(x["p"] for x in diversity["checks"].values())
        out += [f"程序化池含 {diversity['pool_size']} 张贴图，覆盖 PE、牛皮纸和珠光铝膜。"
                f"对 {diversity['trials']:,} 次采样检验材质、桌面、面单位置和面积、灯光等分布，"
                f"最小卡方 p 值为 {chance:.4f}。外观随机数由独立流和初态编号生成。 "
                "[材质样例](textured_parcel_samples.png) · [统计细表](visual_dr_audit.json)",""]
    if b.get("top_geometry"):
        top = b["top_geometry"]
        out += [f"退化 Top 的 3D 中心坐标平均绝对误差为 {top['center_mae_mm']:.3f} mm。"
                "该指标对三个世界坐标分量取平均。",""]
        out += text_table(("观测边界","坐标 MAE mm","平均欧氏距离 mm"),
                          ((name,f"{r['center_mae_mm']:.3f}",f"{r['mean_center_distance_mm']:.3f}")
                           for name,r in top["by_boundary"].items()))
    if b.get("throughput"):
        speed = b["throughput"]
        out += text_table(("2,048 路运行模式","百万物理子步/秒","整卡峰值 GiB"),
                          ((name,f"{row['substeps_per_second']/1e6:.3f}",
                            f"{speed['phase_peaks_mib'][name]/1024:.2f}")
                           for name,row in speed["data"].items()))
    out += ["## Stage 1 和 Stage 2",""]
    for index, attempt in enumerate((prior_stage1,stage1),1):
        if not attempt:
            continue
        evaluated = [row for row in attempt["curve"] if "validation" in row and row["validation"]["paired"]["ci95"]]
        if not evaluated:
            continue
        best = max(evaluated,key=lambda row:row["validation"]["paired"]["ci95"][0])
        val = best["validation"]
        cover = attempt["coverage"]
        out += [f"**{attempt['status']}** · 第 {index} 次 Stage 1 采集 {cover['prefixes']:,} 个前缀和 "
                f"{cover['labeled_executions']:,} 条有效执行标签。128 态验证中第 {best['epoch']} 个 epoch 的 "
                f"top-1 为 {percent(val['policy']['rate'])}，Best Fixed 为 {percent(val['fixed']['rate'])}，"
                f"配对差为 {ci(val['paired'])}，共同有效数为 {val['paired']['n']}/128。",""]
    out += [f"**{summary.get('stage2','NOT TESTED')}** · Stage 2。",""]
    if ppo:
        train = summary.get("stage2_training",{})
        out += [f"完成 {len(ppo)} 轮，每轮四批 512 前缀，每前缀四条 on-policy 终末轨迹与四条独立 Coverage 轨迹。"
                f"最优 128 态 checkpoint 来自第 {train.get('best_round','—')} 轮。 "
                "[逐轮 PPO 记录](ppo_progress.jsonl) · [学习曲线](learning_curves.png)",""]
        out += text_table(("轮数","验证入篮","Δ_create","Δ_select","Δ_history","H0 置换动作位移 mm"),
                          ((row["round"],percent(row["validation"]["policy"]["rate"]),
                            ci(row["validation"]["oracle_create_gap"]),ci(row["validation"]["oracle_select_gap"]),
                            ci(row["validation"]["history"]),f"{1000*row['validation']['h0_shift']['position_m']:.3f}")
                           for row in ppo if "validation" in row))
    out += [f"## 200 态锁定留出 · {summary.get('held_out','NOT TESTED')}",""]
    if held:
        labels = tuple(next(iter(held["groups"].values()))["strata"])
        out += text_table(("组别","入篮 / 力学有效","成功率",*labels),
                          ((name,f"{row['success']} / {row['valid']}",percent(row["rate"]),
                            *(f"{row['strata'][key]['success']}/{row['strata'][key]['valid']}" for key in labels))
                           for name,row in held["groups"].items()))
        out += text_table(("配对差","点估计和分层 95% CI","配对数"),
                          ((label,ci(held[key]),held[key]["n"]) for key,label in (
                              ("delta_create","Δ_create"),("delta_select","Δ_select"),
                              ("delta_history","Δ_history"),("delta_effort","Δ_effort"))))
        out += [f"锁定第 {held['checkpoint_round']} 轮权重。候选 Oracle 对同一物理快照的每个有效候选执行一次。"
                "H0 置换在同工况及 Step 1 可用性内配对，随后实际执行 Step 1。"
                f"最终留出共 {held['physics_steps']:,} 物理子步，GPU 墙钟 {held['gpu_wall_seconds']:.1f} s。 "
                "[完整结果](held_out.json) · [闭环对比](closed_loop_comparison.png)",""]
    out += [f"## 扁平满装策略 · {summary.get('held_out','NOT TESTED')}",""]
    if held:
        n = held["flat_full_successes"]
        out += text_table(("成功轨迹","次数","占比","实际扫掠路径 mm","撤回后松弛 mm"),
                          ((name,row["n"],percent(row["n"]/n if n else None),
                            "—" if row["mean_sweep_path_mm"] is None else f"{row['mean_sweep_path_mm']:.2f}",
                            "—" if row["mean_retained_slack_mm"] is None else f"{row['mean_retained_slack_mm']:.2f}")
                           for name,row in held["flat_trajectory_breakdown"].items()))
        out += ["拖顶类别要求有效 Step 1、实际扫掠路径及净位移均达到 10 mm。该阈值用于留出轨迹统计。",""]
    if video.get("status") == "PASS":
        out += ["开发初态由锁定策略控制并复现入篮，视频同步显示 Top、Wrist 和 Side。 "
                "[三视角视频](yam_v5_final_demo.mp4) · [复现信息](video.json)",""]
    wall = [summary.get("stage1_wall_seconds",0.),summary.get("stage2_training",{}).get("wall_seconds",0.),
            summary.get("held_out_wall_seconds",0.)]
    steps = [stage1.get("physics_steps",0),summary.get("stage2_training",{}).get("core_training_steps",0),
             summary.get("stage2_training",{}).get("validation_steps",0),held.get("physics_steps",0)]
    memory = [load(path).get("device_peak_mib",0) for path in output.glob("*memory.json")]
    peak = max(memory,default=0)/1024
    if ppo:
        health = dict(physical_valid_rounds=sum(r["physics_invalid_fraction"] <= .02 for r in ppo),
                      unload_in_band_rounds=sum(.05 <= r["step0_unload"] <= .15 for r in ppo),
                      step1_over_85_percent_rounds=sum(r["step1_valid"] > .85 for r in ppo),
                      rolled_back_epochs=sum(e["disposition"] == "rollback" for r in ppo
                                             for e in r.get("ppo",{}).get("epochs",[])))
        summary["stage2_health"] = health
        out += ["## Stage 2 健康度",""]
        out += text_table(("指标","实测"),(
            ("物理无效率 ≤ 2% 的轮数",f"{health['physical_valid_rounds']}/{len(ppo)}"),
            ("Step 0 卸载在 5%–15% 的轮数",f"{health['unload_in_band_rounds']}/{len(ppo)}"),
            ("Step 1 有效率 > 85% 的轮数",f"{health['step1_over_85_percent_rounds']}/{len(ppo)}"),
            ("解析 KL 超限回滚",health["rolled_back_epochs"]),
        ))
    out += ["## 运行账本","",
            f"本轮 Stage 1、Stage 2 与最终留出合计 {sum(steps):,} 物理子步，阶段墙钟累计 {sum(wall):.1f} s。"
            f"整卡采样峰值为 {peak:.2f} GiB。各阶段子步与显存记录随 JSON 交付。 "
            "[摘要](summary.json) · [V5 单测](unit_tests.log) · [冻结与全仓历史回归](regression-check.log)",""]
    if prior_stage1:
        retry_steps = prior_stage1.get("physics_steps",0)
        out += [f"计入首次 Stage 1 尝试后，合计 {sum(steps)+retry_steps:,} 个物理子步和 "
                f"{sum(wall)+prior_clock:.1f} s 阶段墙钟。 "
                "[首轮温启动记录](stage1-attempt-1/warm_start.json)",""]
        summary["training_and_holdout_steps_including_warm_retry"] = sum(steps)+retry_steps
        summary["training_and_holdout_wall_seconds_including_warm_retry"] = sum(wall)+prior_clock
    (output/"v5_full_report.md").write_text("\n".join(out),encoding="utf-8")
    summary.update(total_physics_steps=sum(steps),combined_stage_wall_seconds=sum(wall),
                   whole_device_peak_gib=peak,report="v5_full_report.md")
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("runs/policy-v5-full-calibrated"))
    report(parser.parse_args().output)
