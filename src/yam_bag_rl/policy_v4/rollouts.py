"""On-policy collection and grouped post-Try grasp labels."""

from dataclasses import replace

import torch

from .environment import PHASE_MASK
from .models import Sequence, log_prob
from .training import Rollout, Rows, reward_terms


def draw_action(mean, scale, mask, generator, deterministic):
    raw = mean if deterministic else mean + scale.exp() * torch.randn(
        mean.shape, device=mean.device, generator=generator)
    return raw, raw.tanh() * mask, log_prob(mean, scale, raw, mask)


def fixed_commands(n, device):
    first, second = (torch.zeros(n, 13, device=device) for _ in range(2))
    first[:, 8] = -.5
    second[:, 9] = .20
    return first, second


@torch.no_grad()
def policy_try(env, seed, base_id, actor, *, training, deterministic, generator=None, kind=None, v3=None):
    first = env.reset_policy(seed, base_id, training=training, no_try=kind == "no_try")
    dev = env.torch_device
    masks = torch.tensor(PHASE_MASK, device=dev, dtype=torch.bool)
    p0, p1 = fixed_commands(env.worlds, dev)
    if kind == "random":
        p0 = .64 * (2 * torch.rand(p0.shape, device=dev, generator=generator) - 1)
        p1 = 2 * torch.rand(p1.shape, device=dev, generator=generator) - 1
    elif kind == "v3":
        v3_commands = v3.sample(env.geometry0.cpu().numpy(), deterministic=True)[1]
        p0 = torch.as_tensor(v3_commands, device=dev)
        p1 = p0.clone()
        p1[:, 12] = .3 * p0[:, 12]
    elif kind == "no_try":
        p0.zero_()
        p1.zero_()

    if actor is not None:
        private0 = env.privileged()
        with env.time("actor_inference"):
            m0, sd0, h0, v0 = actor(first, torch.zeros_like(p0), 0)
            mask0 = masks[0].expand_as(m0)
            u0, p0, lp0 = draw_action(m0, sd0, mask0, generator, deterministic)
    p0 = p0 * masks[0]
    second = env.first(p0)
    mask1 = masks[1] & env.stage2_enabled[:, None]
    if actor is not None:
        private1 = env.privileged()
        with env.time("actor_inference"):
            m1, sd1, h1, _ = actor(second, p0, 1, h0, v0)
            u1, p1, lp1 = draw_action(m1, sd1, mask1, generator, deterministic)
    p1 = p1 * mask1
    grasp, candidates = env.finish_try(p1)
    seq = Sequence.from_try(first, second, grasp, (p0, p1))
    if actor is None:
        return seq, candidates, None
    paired = tuple(torch.stack(pair, dim=1) for pair in
                   ((private0, private1), (h0, h1), (mask0, mask1), (p0, p1), (u0, u1),
                    (m0, m1), (sd0, sd1), (lp0, lp1)))
    return seq, candidates, paired


@torch.no_grad()
def on_policy(env, ppo, scorer, seed, base_id, unsafe_cost, *, training=True, counterfactual=False):
    seq, candidates, details = policy_try(env, seed, base_id, ppo.actor, training=training,
                                          deterministic=False, generator=ppo.rng)
    with env.time("scorer_inference"):
        picks = scorer(seq, candidates).argmax(1)
        values = ppo.critic(details[0], details[1])
    snapshot = env.snapshot_try() if counterfactual else None
    audit = env._execute(picks)
    reward, valid, unsafe, time_cost = reward_terms(audit, unsafe_cost)
    done = torch.zeros_like(reward, dtype=torch.bool)
    done[:, 1] = True
    rollout = Rollout(seq, *details, values, reward, done, valid)
    choices = [picks]
    labels = [audit["task_success"].bool()]
    validity = [valid]
    if counterfactual:
        reference = torch.full_like(picks, env.best_fixed)
        reference = torch.where(picks == reference, (reference+1) % env.count, reference)
        rng = torch.Generator(device=picks.device).manual_seed(seed + 61483)
        priority = torch.rand((env.worlds, env.count), device=picks.device, generator=rng)
        priority.scatter_(1, torch.stack((picks, reference), 1), -1.)
        for index in (reference, priority.argmax(1)):
            env.restore_try(snapshot)
            alternate = env._execute(index)
            choices.append(index)
            labels.append(alternate["task_success"].bool())
            validity.append(alternate["physics_validity"].bool())
    rows = Rows(seq, candidates, torch.stack(choices, 1), torch.stack(labels, 1), torch.stack(validity, 1),
                torch.arange(base_id, base_id+env.worlds, device=picks.device))
    return rollout, rows, audit, unsafe, time_cost


@torch.no_grad()
def collect_grasps(env, seed, base_id, *, kind, v3, generator, branches=3, training=True):
    seq, candidates, _ = policy_try(env, seed, base_id, None, training=training,
                                   deterministic=True, generator=generator, kind=kind, v3=v3)
    snap = env.snapshot_try()
    dev = env.torch_device
    priority = torch.rand((env.worlds, env.count), generator=generator, device=dev)
    if branches >= 3:
        guided = (env.best_fixed + torch.randint(-1, 2, (env.worlds, 1), generator=generator,
                                                 device=dev)).remainder(env.count)
        priority.scatter_(1, guided, 2.)
    choices = priority.argsort(descending=True)[:, :branches]
    outcomes = []
    for pick in choices.unbind(1):
        env.restore_try(snap)
        outcomes.append(env._execute(pick))
    y = torch.stack([a["task_success"].bool() for a in outcomes], 1)
    valid = torch.stack([a["physics_validity"].bool() for a in outcomes], 1)
    rows = Rows(seq, candidates, choices, y, valid, torch.arange(base_id, base_id+env.worlds, device=dev))
    return rows, outcomes


def statistics(audit, reward=None, unsafe=None):
    valid = audit["physics_validity"].bool()
    def avg(value):
        return float(value[valid].float().mean()) if bool(valid.any()) else None

    history_contact = audit["contact_acquired"]
    physical_contact = audit["probe_contact"].bool()
    displacement = audit["second_displacement"].norm(dim=1)
    cut = audit["probe_cutoff"]
    result = dict(n=len(valid), valid=int(valid.sum()), successes=int(audit["task_success"].sum()),
                  bin_success=avg(audit["task_success"]), contact_acquisition=avg(history_contact),
                  diagnostic_contact=avg(physical_contact), contact_agreement=avg(history_contact == physical_contact),
                  informative_interaction=avg(history_contact & physical_contact & audit["stage2_enabled"]),
                  safe_stop=avg(audit["probe_unloaded"] != 0), grasp_stop=avg(cut == 2),
                  invalid_rate=float((~valid).float().mean()),
                  invalid_reasons={str(i): int((audit["invalid_reason"] == i).sum()) for i in range(1, 6)},
                  mean_peak_effort_residual_nm=avg(audit["peak_tau_res_Nm"]),
                  search_seconds=avg(audit["search_seconds"]), mean_first_displacement_m=avg(
                      audit["first_displacement"].norm(dim=1)), mean_second_displacement_m=avg(displacement),
                  stage2_enabled=avg(audit["stage2_enabled"]), initial_mask_usable=avg(audit["mask_usable"]),
                  grasp_mask_usable=avg(audit["grasp_mask_usable"]))
    if reward is not None:
        result.update(mean_reward=avg(reward.sum(1)), genuine_unsafe_rate=avg(unsafe))
    return result


@torch.no_grad()
def intervention(actor, seq):
    first, second = seq.at(0), seq.at(1)
    previous = seq.actions[:, 0]
    _, _, h0, v0 = actor(first, torch.zeros_like(previous), 0)
    base = actor(second, previous, 1, h0, v0)[0].tanh()
    visual = actor(replace(second, image=first.image), previous, 1, h0, v0)[0].tanh()
    history = actor(replace(second, history=second.history.roll(1, 0),
                            valid=second.valid.roll(1, 0), phase=second.phase.roll(1, 0),
                            timestamps=second.timestamps.roll(1, 0)), previous, 1, h0, v0)[0].tanh()
    future = replace(seq, images=torch.cat((seq.images[:, :2], seq.images[:, 2:3].roll(1, 0)), 1),
                     history=torch.cat((seq.history[:, :second.history.shape[1]],
                                        seq.history[:, second.history.shape[1]:].roll(1, 0)), 1))
    changed_past = actor.sequence(future)[0]
    actual = actor.sequence(seq)[0]
    move_scale = base.new_tensor([.030, .030, .011])
    return dict(replace_v1_with_v0_mean_stage2_target_delta_m=float(
                    ((base[:, 9:12]-visual[:, 9:12])*move_scale).norm(dim=1).mean()),
                permute_h0_mean_stage2_target_delta_m=float(
                    ((base[:, 9:12]-history[:, 9:12])*move_scale).norm(dim=1).mean()),
                future_input_effect_max=float((actual-changed_past).abs().max()),
                observed_stage2_command_std=seq.actions[:, 1, 9:12].std(0, unbiased=False).tolist())
