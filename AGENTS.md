# Working on MinecraftRL

Read `plan.md` for the experimental design and `README.md` for the runnable commands.

## Required work

1. **Stage 1. General reward designs.** Verify the real R2 PPO baseline, checkpoint recovery and evaluation. Train all eight dense-PPO arms R0–R7 with seeds 0, 1 and 2. Evaluate each final checkpoint on all 16 frozen test starts. Deliver the main report with surviving wins and behavior, linked traces, and one final presentation video per run.
2. **Stage 2. Bed-strategy exploration.** After the Stage 1 report succeeds, train BedStrat and BurstDPS on the same three seeds and evaluate on the same starts. Reuse Stage 1 R5. Deliver the three-way paired report, six additional final checkpoints and videos, and evidence of how often each bonus occurred during training. Report a measured zero win rate or zero damaging beds when observed.

A stage is complete when its final checkpoints, evaluation files, videos and report are present for all scheduled runs. A real-client probe or a short PPO smoke verifies the software and belongs in the verification record.

Treat 65,536 valid decisions per seed as the initial comparison budget. Calibrate it using R2/R5 training exposure and validation curves before the formal matrix. Freeze the same budget across rewards, and report underexposed behaviors as unresolved.

## If time remains

**Stage 3. Running MoE and distillation is optional. Maintain and test both implementations.** Use `bash slurm/submit_study.sh --with-stage3` to queue this stage after the two required reports, or `--stage3-only` to extend an already completed experiment. The default submission ends with Stage 2.

- Freeze one Stage 1 reward using the final validation episodes across all three seeds. Reuse its dense controls, then train one four-expert categorical mixture per seed with the matched PPO budget. The router and experts see the common player observation. Record the full mixture probability for PPO and the gate weights during evaluation.
- Choose a MoE teacher checkpoint separately for each seed using its scheduled validation episodes. Train both compact students on the same training-only observation pool, frozen 49-action targets, initial weights and offline update budget. Uniform and phase-balanced sampling are the experimental contrast. Keep stratum labels outside the actor input.
- Deliver `stage3/selection.json`, checkpoints, pool shards, sampler counts, per-start evaluations and `stage3/report/{by_seed,paired}.csv`. Each final MoE and student has one presentation video per seed. A separate evaluation measures the actual teacher if validation selected an earlier checkpoint. Report surviving wins, bed use, parameter counts and measured inference time. A zero-win teacher supports claims about observed behaviors.

## Research invariants

- Begin every episode in the End with a full-health dragon, the ten initial crystals, the fixed inventory, and zero Endermen. Preserve vanilla healing and combat. A surviving kill with crystals standing is a valid win.
- Keep R3 as a branch from R2. Compare R2 with R4 to isolate repeat damage credit. R6 and R7 differ only on eligible deaths below 20% current dragon HP. Never infer the death-tick HP from the episode minimum.
- BedStrat credits player-attributed bed damage below the previous all-cause HP minimum. BurstDPS credits improvement in the episode's largest 40-tick sum of player-attributed new-low HP, with a 0.50 coefficient and a 200-HP denominator. Use server ticks for its clock. Weapon labels serve the behavior analysis. Both treatments inherit R5 and its terminal rule. Verify the inclusive window, healing, duplicate events and within-decision peaks with the tests and the two real replay fixtures.
- Use the Stage 1 R5 runs once. The Stage 2 report pairs all three contrasts across seeds 0–2 and the identical 16 held-out starts. Report surviving wins, damaging-bed episodes, peak effective DPS, kill time among wins and timeouts. Use event-aligned videos to verify the sequence for a fountain tactic.
- Use player-visible observations for both actor and critic. Keep server telemetry in reward calculation and diagnostics. Training and evaluation share the action and observation contracts.
- Use independent PPO runs with the paired seeds and disjoint world splits in `manifests/`. In Stages 1 and 2, hold architecture, initialization, action budget, encounter, and evaluation starts fixed across rewards. In Stage 3, match the dense and MoE PPO budgets and separately match the two offline student budgets.
- Evaluate a surviving kill, objective milestones and opportunity use. Report denominators for conditional outcomes. A scripted probe verifies instrumentation. A learned policy and held-out episodes supply evidence about its behavior.
- Record one 1920x1080, 16:9 H.264 MP4 from the final checkpoint per reward and training seed. All policies use the first scheduled held-out start, `test-00/east`, for the presentation. Keep metrics and traces for all 16 starts. The policy input stays at 192x192. [Recording protocol](docs/video.md)

## Code and verification

- `mod/endfight-events/` emits ordered server events. `src/endfight/envs/` maps actions, restores worlds, collects RGB and aligns events with decisions. Every valid decision advances up to four game ticks. A terminal event ends the decision on its own tick.
- `src/endfight/rewards.py` scores both live and replayed events. Extend the replay tests when changing attribution, HP accounting, or terminal rules. Keep duplicate event delivery idempotent.
- `src/endfight/train.py` and `evaluate.py` own the PPO and evaluation lifecycles. `analysis.py` computes outcome and behavior tables. Preserve invalid episodes as technical interruptions. Resume only from an atomic, completed update with matching log offsets.
- From an installed checkout, run `python -m pytest -q`. For changes to the game protocol, run the real `smoke` and `probe` commands in the README against a disposable copy of a verified template. Label synthetic tests, real game observations, and cluster runs separately when reporting evidence.

## Running on the cluster

Use Slurm for compute. Stage software, the game build and templates before starting jobs. Set site-specific paths and account at submission. Use job-local scratch for writable worlds and persistent project storage for checkpoints, manifests, traces and evaluation results. Verify resume and held-out evaluation on the short PPO smoke run before using the full matrix.

### Assigning independent runs to GPUs

Schedule one PPO process and its Minecraft client per `(reward, training seed)`. Each task requests one GPU and writes its own checkpoint and logs. Slurm can distribute these tasks across cards on one node or across nodes. Leave GPU selection to the allocation's `CUDA_VISIBLE_DEVICES`. All three seeds start independently from their paired initialization. Their ordering in the manifest creates no training dependency.

| Main reward | Array tasks for seeds 0, 1, 2 |
| --- | --- |
| R0 | 0, 1, 2 |
| R1 | 3, 4, 5 |
| R2 | 6, 7, 8 |
| R3 | 9, 10, 11 |
| R4 | 12, 13, 14 |
| R5 | 15, 16, 17 |
| R6 | 18, 19, 20 |
| R7 | 21, 22, 23 |

Run `bash slurm/submit_study.sh` for the default study. The main training array releases up to 24 independent one-GPU runs after smoke. Each matching evaluation follows its own training task via `aftercorr`. The main report waits for the whole evaluation array. Only a successful main report releases the six `ENDFIGHT_SERIES=bed` training jobs. The Stage 2 report waits for all six matching evaluations. When enabled, Stage 3 uses task IDs 0–2 for seeds 0–2 in each of the `moe`, `uniform` and `balanced` arrays. Both students can start when their own seed's teacher finishes. The architecture report waits for all three evaluation arrays.

| Stage 2 reward | Array tasks for seeds 0, 1, 2 | Persistent run directory |
| --- | --- | --- |
| BedStrat | 0, 1, 2 | `extensions/BedStrat/<seed>/` |
| BurstDPS | 3, 4, 5 | `extensions/BurstDPS/<seed>/` |

Keep all tasks within a stage eligible together. Actual concurrency depends on allocated GPUs, CPUs, RAM and account limits. For manual submission a suffix such as `%4` caps that array at four simultaneous tasks.

Allow 48 hours per PPO task including validation and a separate 48 hours per held-out evaluation. The batch scripts use the full published `gpu-common` limit for both. Use the pilot's elapsed time and episode lengths when budgeting for another partition or a larger training run. PPO and distillation request a checkpoint stop 30 minutes before their deadline. [Walltime by job](README.md#slurm-walltime)

For a manual retry, use the same task IDs for training and evaluation. For example, set `smoke` to the successful smoke job ID to run R5 by itself.

```bash
export ENDFIGHT_SERIES=main
submit=(sbatch --parsable -A "$DCC_ACCOUNT" -p "$GPU_PARTITION" -o "$ENDFIGHT_DATA/logs/%x-%j.out")
r5=$("${submit[@]}" --array=15-17 --dependency="afterok:${smoke%%;*}" slurm/train_array.sbatch)
"${submit[@]}" --array=15-17 --dependency="aftercorr:${r5%%;*}" slurm/evaluate_array.sbatch
```

Choose either the default workflow or disjoint manual task ranges for the same experiment. Resubmit an interrupted ID with the same manifest, series and experiment root, then attach its evaluation and downstream dependencies to the successful replacement. When recovering Stage 2, export `ENDFIGHT_SERIES=bed` for both array commands. Keep the Stage 1 report as the dependency for Stage 2 training. [Slurm array dependencies](https://slurm.schedmd.com/job_array.html#dependencies)

Keep credentials, third-party game files, caches, generated worlds and run artifacts outside Git. Use repository-relative paths in checked-in code and examples. Write code comments and project documentation in English.
