"""Measure the real V5 optimizer and the two losses before changing fusion."""

from time import perf_counter

import torch

from ..envs.surrogate_v5 import V5Environment
from ..policy_v5.models import Critic
from ..policy_v5.ppo import MixedPPO, masked_bce
from .geometry import locked_policy
from .run import write


def l2(tensors):
    terms = [t.detach().square().sum() for t in tensors if t is not None]
    return float(torch.stack(terms).sum().sqrt()) if terms else 0.


def named_effort(policy):
    for name in ("history", "selector_history"):
        branch = policy.get_submodule(name)
        for part in ("kin", "effort", "effort_proj", "gate"):
            yield f"{name}.{part}", dict(branch.get_submodule(part).named_parameters())


def measure(trainer, batch):
    policy = trainer.policy
    heads = policy(batch.inputs)
    loss, _ = trainer.loss(batch)
    bce = masked_bce(heads.success, batch.labels, batch.label_mask)
    # The critic detaches the policy features. Its value term therefore
    # contributes zero gradient to every parameter inspected here.
    policy_loss = loss - .075*bce
    m0, _, hidden = policy.step0(batch.inputs.start)
    m1, _, _ = policy.step1(batch.inputs.h0, hidden)
    params = dict(policy.named_parameters())
    inspected = {f"{path}.{key}": p for path, group in named_effort(policy) for key, p in group.items()}
    by_input = batch.inputs.h0.history.detach().clone().requires_grad_(True)
    from dataclasses import replace
    m1_input = policy.step1(replace(batch.inputs.h0, history=by_input), hidden)[0]
    g_input, = torch.autograd.grad(m1_input[:, 9:11].square().mean(), by_input)
    values = {}
    for key, objective in (("ppo_and_entropy", policy_loss), ("aux_success_bce", bce),
                           ("actor_one_xy", m1[:, 9:11].square().mean())):
        values[key] = dict(zip(inspected, torch.autograd.grad(
            objective, list(inspected.values()), retain_graph=True, allow_unused=True), strict=True))
    before = {k: p.detach().clone() for k, p in inspected.items()}
    trainer.opt.zero_grad(set_to_none=True)
    loss.backward()
    actual = torch.nn.utils.clip_grad_norm_((*policy.parameters(), *trainer.critic.parameters()), .5)
    trainer.opt.step()
    groups = {id(p): group["lr"] for group in trainer.opt.param_groups for p in group["params"]}
    metrics = {}
    for path, group in named_effort(policy):
        keys = [f"{path}.{k}" for k in group]
        metrics[path] = dict(requires_grad=all(params[k].requires_grad for k in keys),
                             lr=sorted({groups[id(params[k])] for k in keys}),
                             weight_l2=l2(params[k] for k in keys),
                             update_l2=l2(inspected[k]-before[k] for k in keys),
                             grad={name: l2(grad[k] for k in keys) for name, grad in values.items()})
    return dict(modules=metrics, global_preclip_grad_l2=float(actual), h0_input_grad={
        "kinematics_fk_l2": l2((g_input[..., 40:49],)),
        "measured_effort_l2": l2((g_input[..., 24:36], g_input[..., 38])),
    })


def run(args, memory):
    started = perf_counter()
    seed = args.config["train"]["seed"]
    worlds = args.worlds or 128
    device = args.device
    policy = locked_policy(args.output, device)
    locked_path = args.output / "baseline/round_018.pt"
    locked = torch.load(locked_path, map_location=device, weights_only=True)
    warm = torch.load(args.output / "baseline/warm_start.pt", map_location=device, weights_only=True)
    critic = Critic().to(device)
    critic.load_state_dict(locked["critic"])
    trainer = MixedPPO(policy, critic, seed)
    # This audit alone uses the historical optimizer to measure its real update.
    trainer.opt.load_state_dict(locked["optimizer"])
    names = dict(policy.named_parameters())
    stage1 = set(id(p) for unit in policy.warm_heads() for p in unit.parameters())
    migration = {key: dict(initialized_in_stage1=all(id(names[f"{key}.{k}"]) in stage1 for k in group),
                           warm_to_round18_l2=l2(p-warm["policy"][f"{key}.{k}"] for k, p in group.items()))
                 for key, group in named_effort(policy)}
    gate = {name: dict(bias_mean=float(getattr(policy, name).gate.bias.detach().mean()),
                       projection_std=float(getattr(policy, name).effort_proj.weight.detach().std()))
            for name in ("history", "selector_history")}
    env = V5Environment(worlds, device, visual_dr=True)
    branches = V5Environment(4*worlds, device)
    batch, _, _ = trainer.collect(env, branches, seed, args.config["train"]["base"]-4096)
    kl, error = trainer.check(batch, worlds)
    write(args.output / "effort_gradient_audit.json", dict(
        historical_checkpoint_round=locked["round"], frozen_kl=kl, frozen_logp_error=error,
        initialization=gate, training_history=migration, probe=measure(trainer, batch),
        physics_steps=env.macro_steps+branches.macro_steps, elapsed_s=perf_counter()-started))


def controlled_gate(args, memory):
    """Evaluate the two gate biases with exactly the same projection weights."""
    from copy import deepcopy

    from .environment import AdaptationEnv
    from .evaluate import evaluate
    from .experiment import checkpoint, fixed_dev_index, load_weights

    device = args.device
    cfg = args.config
    dev = cfg["development"]
    n = args.worlds or dev["worlds"]
    env = AdaptationEnv(n,device,cfg)
    branches = AdaptationEnv(4*n,device,cfg,camera=False)
    model,_,_ = load_weights(checkpoint(args.output,"selector"),device)
    model.initialize_gate(-3.5,cfg["effort"]["projection_std_floor"])
    same = deepcopy(model.history.state_dict())
    results = {}
    for bias in (-3.5,cfg["effort"]["gate_bias"]):
        model.history.load_state_dict(same)
        model.initialize_gate(bias,0.)
        row = evaluate(model,env,branches,dev["seed"],dev["base"],effort_suite=True,
                       fixed_index=fixed_dev_index(args.output))
        results[str(bias)] = dict(complete=row["groups"]["full"], all_absent=row["groups"]["episode"],
                                  falloff=row["contrasts"]["episode"], fusion=row["trace"]["effort_effect"],
                                  seconds=row["wall_s"], physics_steps=row["physics_steps"])
    write(args.output/"effort_gate_controlled.json",dict(comparison=results,seed=dev["seed"],base=dev["base"]))
