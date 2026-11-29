"""V5.2 matched-budget joint RLOO PPO and development checkpoint selection."""

from collections import defaultdict
import json
from time import perf_counter

import torch

from ..policy_v5.models import Critic
from ..policy_v5.rollout import collect_prefix
from ..policy_v51.evaluate import gate_quantities, offline_groups, trace_stats
from ..policy_v51.experiment import round_stats
from ..policy_v51.run import write
from ..policy_v51.training import RecurrentPPO, Rollout
from .environment import WideEnvironment
from .stage1 import DEV_BASE, DEV_SEED, DEVELOPMENT_STATES, ROLES, WORLD_BATCH, WidePolicy, all_labels, measure

ROUNDS = 24
BATCHES = 4
PPO_EPOCHS = 3
TRAIN_SEED = 525703
TRAIN_BASE = 56_000_000


def admission(args, name):
    record = json.loads((args.output / name).read_text())
    if record["status"] != "PASS":
        raise RuntimeError(f"{name} did not pass")
    return record


def configure(args):
    phase0 = admission(args, "phase0_audit.json")
    args.config["candidate"]["approach"] = phase0["selected"]
    args.config["effort"].update(complete=.65, episode=.20, partial=.10, macro=.05)
    args.config["macro_one"]["sweep_impedance_limit_Nm"] = 2.245
    return admission(args, "stage1_selector_audit.json")


def restore(args, role, checkpoint):
    state = torch.load(checkpoint, map_location=args.device, weights_only=True)
    if state["role"] != role:
        raise RuntimeError("Checkpoint role differs from requested run")
    policy = WidePolicy(args.config, force_kin=role == "independent_kin").to(args.device)
    critic = Critic().to(args.device)
    policy.load_state_dict(state["policy"])
    critic.load_state_dict(state["critic"])
    return policy, critic, state


def make_envs(args, worlds, role):
    env = WideEnvironment(worlds, args.device, args.config)
    branches = WideEnvironment(worlds * 4, args.device, args.config, camera=False)
    env.scaled = role != "fixed_absolute_matched_selector"
    return env, branches


@torch.no_grad()
def validate(policy, env, branches, role):
    from ..policy_v51.evaluate import diagnostic_donors

    fixed = role.startswith("fixed")
    prefix = collect_prefix(env, policy, DEV_SEED, DEV_BASE,
                            probe="fixed" if fixed else "policy")
    group, params = offline_groups(env, env.own(env.scene.regime))
    y, mask, slips = all_labels(env, branches, prefix)
    actions = prefix.raw.tanh()
    if fixed:
        actions.zero_()
        actions[:, 1, 9], actions[:, 1, 11] = .68, -.42
    donor, matched, distance = diagnostic_donors(prefix.inputs, prefix.active, group, True, actual=actions)
    return measure(policy, (prefix.inputs, y, mask, group, params, donor, matched, distance, slips))


@torch.no_grad()
def calibrate_prior(args, policy, env):
    initial_press = tuple(policy.actor0[-1].bias[[0, 2, 8]].tolist())
    initial_drag = tuple(policy.actor1[-1].bias[[9, 11]].tolist())
    attempts = []
    env.sensor_mode = "complete"
    selected = None
    press_settings = ((-.42, -.55, -.55), initial_press, (.0, .0, .0), (.16, .20, .30), (-.20, .25, .30),
                      (.12, -.20, -.15), (0., -.35, -.35), (.30, -.25, -.30), (0., .40, .45))
    drag_settings = (initial_drag, (-.045, 0.), (-.065, .18), (.025, -.25), (.0, .25))
    for drag_x, drag_z in drag_settings:
        policy.actor1[-1].bias[9] = drag_x
        policy.actor1[-1].bias[11] = drag_z
        for x, height, follow in press_settings:
            policy.actor0[-1].bias[0] = x
            policy.actor0[-1].bias[2] = height
            policy.actor0[-1].bias[8] = follow
            p = collect_prefix(env, policy, TRAIN_SEED - 2, TRAIN_BASE - 4096)
            trace = trace_stats(policy, env, p)
            trace["active_command_mm"] = (float(env.commanded_xy[p.active].norm(dim=1).mean() * 1000.)
                                          if p.active.any() else 0.)
            trace["try_protection_unload"] = float(p.private[:, 2, 46].bool().float().mean())
            item = dict(actor0_start_x=x, actor0_start_height=height, actor0_followthrough=follow,
                        actor1_x_bias=drag_x, actor1_z_bias=drag_z, **trace)
            attempts.append(item)
            if (18. <= item["active_command_mm"] <= 28.
                    and .05 <= item["try_protection_unload"] <= .15
                    and item["parcel_motion_mm"] > .77 and item["step1_valid"] >= .85):
                selected = item
                break
        if selected is not None:
            break
    env.sensor_mode = "mixed"
    return dict(status="PASS" if selected is not None else "FAIL",
                calibration_seed=TRAIN_SEED - 2, calibration_base=TRAIN_BASE - 4096,
                sweep_impedance_limit_Nm=args.config["macro_one"]["sweep_impedance_limit_Nm"],
                selected=selected, attempts=attempts)


def checkpoint(path, policy, critic, trainer, role, round_number, validation, config):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(policy=policy.state_dict(), critic=critic.state_dict(),
                    optimizer=trainer.opt.state_dict(), ppo_rng=trainer.rng.get_state(),
                    coverage_rng=trainer.coverage_rng.get_state(), role=role,
                    round=round_number, validation=validation, config=config), temporary)
    temporary.replace(path)


def train_role(args, memory, role, stage1):
    policy, critic, _ = restore(args, role, stage1["roles"][role]["checkpoint"])
    trainer = RecurrentPPO(policy, critic, TRAIN_SEED, .15, "joint",
                           policy_ranking=True, safety_cost_only=True)
    train_env, train_branches = make_envs(args, WORLD_BATCH, role)
    dev_env, dev_branches = make_envs(args, DEVELOPMENT_STATES, role)
    train_env.set_domain("iid", .15)
    dev_env.set_domain("iid", 0.)
    train_env.sensor_mode = "mixed"
    dev_env.sensor_mode = "complete"
    fixed = role.startswith("fixed")
    root = args.output / "joint" / role
    root.mkdir(parents=True, exist_ok=True)
    progress = args.output / "ppo_progress.jsonl"
    completed = sorted(root.glob("round_[0-9][0-9][0-9].pt"))
    past = []
    if progress.exists():
        past = [r for line in progress.read_text().splitlines()
                if (r := json.loads(line))["role"] == role]
    if len(completed) != len(past):
        raise RuntimeError(f"{role} round checkpoints and progress disagree")
    if completed:
        _, _, state = restore(args, role, completed[-1])
        policy.load_state_dict(state["policy"])
        critic.load_state_dict(state["critic"])
        trainer.opt.load_state_dict(state["optimizer"])
        trainer.rng.set_state(state["ppo_rng"].cpu())
        trainer.coverage_rng.set_state(state["coverage_rng"].cpu())
    elif not fixed:
        initial = calibrate_prior(args, policy, train_env)
        write(root / "macro_prior_audit.json", initial)
        if initial["status"] != "PASS":
            raise RuntimeError(f"{role} sweep prior failed independent calibration")
    for round_number in range(len(past) + 1, ROUNDS + 1):
        memory.phase = f"{role}_round_{round_number}"
        start = perf_counter()
        batches, metrics = [], defaultdict(list)
        for batch in range(BATCHES):
            i = (round_number - 1) * BATCHES + batch
            data, _, measured = trainer.collect(train_env, train_branches, TRAIN_SEED + i,
                                                TRAIN_BASE + WORLD_BATCH * i,
                                                probe="fixed" if fixed else "policy",
                                                alternate=i, selector_only=fixed)
            batches.append(data)
            for key, value in measured.items():
                metrics[key].append(value)
        train = round_stats(metrics)
        update = trainer.update(Rollout.join(batches), minibatch=WORLD_BATCH, epochs=PPO_EPOCHS)
        if train["valid"] < .98:
            raise RuntimeError(f"{role} physical validity dropped below 98%")
        development = validate(policy, dev_env, dev_branches, role)
        path = root / f"round_{round_number:03}.pt"
        row = dict(role=role, round=round_number, prefix_worlds=WORLD_BATCH,
                   unique_prefixes=WORLD_BATCH * BATCHES,
                   on_policy_terminal_trajectories=WORLD_BATCH * BATCHES * 4,
                   independent_coverage_executions=train["coverage_executed"],
                   macro1_command_mm=train["command_mm"], macro1_terminal_net_mm=train["actual_net_mm"],
                   macro1_bag_displacement_mm=train["parcel_displacement_mm"],
                   macro0_unload_rate=train["step0_unload"], macro1_valid_rate=train["step1_valid"],
                   macro1_effective_rate=train["step1_effective"], train=train,
                   development=development, ppo=update, peak_device_mib=memory.peak_mib,
                   checkpoint=str(path), wall_seconds=perf_counter() - start)
        checkpoint(path, policy, critic, trainer, role, round_number, development, args.config)
        with progress.open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        past.append(row)
        print(role, round_number, "dev top-1", development["top1_success"],
              "regret", development["top1_regret"], "bag movement", row["macro1_bag_displacement_mm"],
              "Kl epochs", [e["kl"] for e in update["epochs"]], flush=True)
    if any(row["on_policy_terminal_trajectories"] != 8192 for row in past):
        raise RuntimeError("Joint training trajectory budget mismatch")
    if not sum(row["ppo"]["accepted_updates"] for row in past):
        raise RuntimeError(f"{role} recorded no accepted PPO update")
    return max(past, key=lambda row: (row["development"]["top1_success"],
                                     -row["development"]["top1_regret"],
                                     row["development"]["policy_pairwise_accuracy"]))


def run(args, memory):
    stage1 = configure(args)
    from .phase0 import regression_status

    if not regression_status(args.output)["passed"]:
        raise RuntimeError("The joint controller requires three passing full regressions")
    results = {}
    for role in ROLES:
        results[role] = train_role(args, memory, role, stage1)
        write(args.output / "joint_selection.json", dict(status="PASS" if len(results) == len(ROLES) else "RUNNING",
                                                        roles=results))
