# Working on MinecraftRL

Read `plan.md` for the experimental design and `README.md` for the runnable commands. All eight rewards are formal comparisons. The first milestone is a dense categorical PPO baseline in a real, restored End world.

## Research invariants

- Begin every episode in the End with a full-health dragon, the ten initial crystals, the fixed inventory, and zero Endermen. Preserve vanilla healing and combat. A surviving kill with crystals standing is a valid win.
- Keep R3 as a branch from R2. Compare R2 with R4 to isolate repeat damage credit. R6 and R7 differ only on eligible deaths below 20% current dragon HP. Never infer the death-tick HP from the episode minimum.
- BedStrat is an optional strategy intervention with R5 as its paired control. Use `manifests/bed_runs.tsv` and the separate report in `bed_study.py`. Credit only player-attributed bed damage that establishes a new episode HP minimum. Check the real-event fixture when changing this rule.
- Use player-visible observations for both actor and critic. Keep server telemetry in reward calculation and diagnostics. Training and evaluation share the action and observation contracts.
- Use independent PPO runs with the paired seeds and disjoint world splits in `manifests/`. Hold architecture, initialization, action budget, encounter, and evaluation starts fixed across arms. Record any change to the frozen protocol in a new experiment directory.
- Evaluate a surviving kill, objective milestones and opportunity use. Report denominators for conditional outcomes. A scripted probe verifies instrumentation. A learned policy and held-out episodes supply evidence about its behavior.

## Code and verification

- `mod/endfight-events/` emits ordered server events. `src/endfight/envs/` maps actions, restores worlds, collects RGB and aligns events with decisions. Every valid decision advances up to four game ticks. A terminal event ends the decision on its own tick.
- `src/endfight/rewards.py` scores both live and replayed events. Extend the replay tests when changing attribution, HP accounting, or terminal rules. Keep duplicate event delivery idempotent.
- `src/endfight/train.py` and `evaluate.py` own the PPO and evaluation lifecycles. `analysis.py` computes outcome and behavior tables. Preserve invalid episodes as technical interruptions. Resume only from an atomic, completed update with matching log offsets.
- From an installed checkout, run `python -m pytest -q`. For changes to the game protocol, run the real `smoke` and `probe` commands in the README against a disposable copy of a verified template. Label synthetic tests, real game observations, and cluster runs separately when reporting evidence.

## Running on the cluster

Use Slurm for compute. Stage software, the game build and templates before starting jobs. Set site-specific paths and account at submission. Use job-local scratch for writable worlds and persistent project storage for checkpoints, manifests, traces and evaluation results. Verify resume and held-out evaluation on the short PPO smoke run before using the full matrix.

Keep credentials, third-party game files, caches, generated worlds and run artifacts outside Git. Use repository-relative paths in checked-in code and examples. Write code comments and project documentation in English.
