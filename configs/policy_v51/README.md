# V5.1 training and evaluation

Use the calibrated V5 source and the archived Round 18 artifacts. The default run directory is
`runs/policy-v5.1`. Place the original `round_018.pt`, `policy_best.pt` and `warm_start.pt`
in its `baseline` directory. `baseline/round18_contract.json` records the original
normalization, optimizer groups, action mask, physical timestep and candidate budget.

`development.json` gives the train, development and sealed seeds. The training process
uses the train and development splits. The sealed launcher verifies source, config and
checkpoint hashes before consuming any test cohort. A local `flock` serializes GPU jobs.
The launcher preserves CUDA device visibility. All recorded whole-device peaks include
other processes on the selected GPU.

## Measured progression

```bash
scripts/run_policy_v51.sh geometry
scripts/run_policy_v51.sh geometry-confirm
scripts/run_policy_v51.sh gradient
scripts/run_policy_v51.sh sweep
scripts/run_policy_v51.sh sweep-ramp
scripts/run_policy_v51.sh sweep-scaled
scripts/run_policy_v51.sh preflight
scripts/run_policy_v51.sh selector
scripts/run_policy_v51.sh selector-coverage
scripts/run_policy_v51.sh selector-refine
scripts/run_policy_v51.sh effort
scripts/run_policy_v51.sh gate-control
scripts/run_policy_v51.sh macro
scripts/run_policy_v51.sh domain-reaudit
scripts/run_policy_v51.sh domain
scripts/run_policy_v51.sh joint
scripts/run_policy_v51.sh kin
scripts/run_policy_v51.sh fixed-absolute
scripts/run_policy_v51.sh fixed-scaled
scripts/run_policy_v51.sh domain-reaudit
scripts/run_policy_v51.sh benchmark
scripts/run_policy_v51.sh lock
scripts/run_policy_v51.sh evaluation --frozen
scripts/run_policy_v51.sh plots
```

The production candidate portfolio in the configuration is fixed before selector training.
The geometry confirmation step saves the independently measured discovery and validation
artifacts used to nominate it. The coverage calibration uses additional same-snapshot
physical branches and initializes the independent policy head once from the success head.
Subsequent PPO updates use on-policy behavior probabilities and only train the success
auxiliaries on independent Coverage trials.

Each full round uses four batches of 512 prefixes and four terminal rollout branches
per prefix, with four separately executed Coverage branches. Stage A freezes the upstream
trunk. Stage B keeps per-frame Effort availability fixed in the rollout. Stage C maps
old horizontal commands into the observed-scale action space and retains native safety
protection. Stage D expands the parcel distribution in three mixing steps. Stage E uses
the joint policy. The preconfigured selector-refresh decision uses the Stage D
development Oracle gap. Any refresh uses new physical trajectories before PPO.
Independent Kin-Only begins at Round 18 with Effort disabled throughout its
V5.1 calibration and PPO. Both matched Fixed Try selectors start from the
Stage A checkpoint and train with their own physical prefixes.

The continuous sampler keeps a synthetic book model with four articulated rectangular
blocks and joint mass/volume bounds. It models an outer silhouette, a separate physical
envelope, and a calibrated pad contact buffer. Close uses a slew-limited jaw trajectory and
limits downward follow-through from measured forward kinematics. The policy camera receives only an
outer perimeter with a fixed height prior. The final tests include one reserved bag
length interval paired with thicknesses above 32 mm. Each final method shares the same
candidate budget, timing, collision physics, task success and low-level guard.

For live results, read the per-stage `progress.jsonl` and the rendered
`final_report.md` under the run directory.
