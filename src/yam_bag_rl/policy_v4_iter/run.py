"""Run the new skin/H0 protocol against the unchanged archived V4."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import warp as wp

from ..policy_v4.audit_v3 import load_v3
from ..policy_v4.dataset import write_json
from ..policy_v4.evaluation import TEST_BASE, TEST_SEED
from ..policy_v4.models import Critic
from ..policy_v4.rollouts import on_policy
from ..policy_v4.run import DEFAULT_OUTPUT, DEFAULT_V3, load_checkpoint
from ..policy_v4.training import PPO
from .evaluation import NEW, evaluate
from .experiment import benchmark, load, train
from .history import InteractionActor, RankedScorer
from .memory import MemoryGuard
from .ranking import MARGIN, RANK_WEIGHT, losses
from .skin import IterEnvironment
from .validation import adaptations, render_demo

OUTPUT = Path("runs/policy-v4-iter-skin-and-history")


def smoke(args, guard, best):
    guard.phase = "smoke"
    torch.manual_seed(6421)
    env = IterEnvironment(16, device=args.device, learner=args.learner, best_fixed=best)
    actor = InteractionActor().to(args.learner)
    scorer = RankedScorer(True).to(args.learner)
    policy = PPO(actor, Critic().to(args.learner), seed=6421)
    r, rows, _, _, _ = on_policy(env, policy, scorer, 93371, 610_000, .1, counterfactual=True)
    changes = adaptations(actor, r.seq, r.action_mask[:, 1].any(1), 6472)
    candidates = rows.candidates[torch.arange(16, device=args.learner)[:, None], rows.choices]
    bce, rank = losses(scorer(rows.seq, candidates), rows.success, rows.valid)
    (bce + RANK_WEIGHT*rank).backward()
    grad = float(scorer.history_context[-1].weight.grad.norm())
    update = policy.update(r, batch_size=16)
    if not (grad > 0 and changes["future_input_effect_max"] == 0 and
            changes["active_only_ci95_mm"][0] > .0219 and bool(r.valid.all())):
        raise RuntimeError("The 16-world CUDA smoke failed")
    write_json(args.output / "smoke.json", dict(worlds=16, actor=changes, scorer_rank_gradient=grad,
                                               ppo=update, valid=int(r.valid.sum())))
    demo = render_demo(IterEnvironment(4, device=args.device, learner=args.learner, best_fixed=best),
                       actor, args.output)
    write_json(args.output / "skin_smoke.json", demo)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--archived", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--v3", type=Path, default=DEFAULT_V3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stage", choices=("smoke", "train", "evaluate", "benchmark", "benchmark-dual",
                                      "visual", "all"), default="all")
    p.add_argument("--seed", type=int, default=87139)
    p.add_argument("--worlds", type=int, choices=(128, 256, 512), default=512)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--scorer-epochs", type=int, default=12)
    args = p.parse_args()
    args.learner = torch.device(args.device)
    if args.learner.type != "cuda" or args.rounds <= 0 or args.scorer_epochs <= 0:
        p.error("Use one visible CUDA device and positive epoch counts")
    if args.output.resolve() == args.archived.resolve() or args.archived.resolve() in args.output.resolve().parents:
        p.error("Keep experiment output outside the archived run")
    return args


def run(args, guard):
    args.output.mkdir(parents=True, exist_ok=True)
    archived = json.loads((args.archived / "summary.json").read_text())
    best = archived["best_fixed"]
    if args.stage in ("smoke", "all"):
        smoke(args, guard, best)
    if args.stage == "smoke":
        return

    old_policies, old_critics, old_scorers, _ = load_checkpoint(args.archived / "policy_last.pt", args)
    v3_actor, v3_scorers = load_v3(args.v3)
    if args.stage in ("train", "all"):
        write_json(args.output / "protocol.json", dict(
            training_seed=args.seed, ppo_rounds=args.rounds, ppo_worlds=args.worlds,
            scorer_epochs=args.scorer_epochs, ranked_margin=MARGIN, rank_weight=RANK_WEIGHT,
            archived=str(args.archived), bootstrap="stratified, paired by original initial-state identity",
            final_test_seed=TEST_SEED, final_test_base=TEST_BASE, final_test_states=200,
            h0_success_rule="active point estimate >= 0.25mm and CI lower bound > archived 0.0219mm",
            skin_observation_route="diagnostic geometry only",
            engineering_priors="retains all original V4 sensor corruption parameters"))
        actor, critic, scorers, versions = train(args, guard, old_policies, old_critics,
                                                old_scorers, v3_actor, best)
    else:
        actor, critic, scorers, versions = load(args.output / "policy_last.pt", args)

    if args.stage == "visual":
        guard.phase = "oblique_visual"
        env = IterEnvironment(4, device=args.device, learner=args.learner, best_fixed=best)
        write_json(args.output / "skin_oblique_comparison.json",
                   render_demo(env, actor, args.output, scorer=scorers["informed"], oblique=True))
    if args.stage in ("benchmark", "all"):
        benchmark(args, guard, actor, critic, scorers["informed"], best, fixed_work=args.stage == "benchmark")
    if args.stage == "benchmark-dual":
        benchmark(args, guard, actor, critic, scorers["informed"], best, diagnostic_rgb=True, fixed_work=True)
    if args.stage in ("evaluate", "all"):
        guard.phase = "held_out"
        env = IterEnvironment(200, device=args.device, learner=args.learner, best_fixed=best)
        held, arrays = evaluate(env, actor, scorers, old_policies["informed"].actor,
                                old_scorers["informed"], v3_actor, v3_scorers)
        write_json(args.output / "held_out.json", held)
        np.savez_compressed(args.output / "held_out_cases.npz", **arrays)
        print("Held out", {name: row["bin_success"] for name, row in held["results"].items()}, flush=True)
        print("H0, new:", held["new_h0"], flush=True)
        write_json(args.output / "summary.json", dict(
            held_out="held_out.json", new_top1=held["results"][NEW]["bin_success"],
            checkpoint="policy_last.pt", scorer_versions=versions,
            memory_report="memory.json", skin_report="skin_smoke.json",
            original_policy_replayed=True, test_group_size=200))


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with wp.ScopedDevice(args.device), torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))):
        report = "memory.json" if args.stage == "all" else f"memory_{args.stage}.json"
        with MemoryGuard(args.learner, args.output, report=report) as guard:
            run(args, guard)


if __name__ == "__main__":
    main()
