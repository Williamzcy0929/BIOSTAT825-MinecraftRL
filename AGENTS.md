# Working on MinecraftRL

Read `plan.md` for the experimental design and `README.md` for the runnable commands.

## Required work

1. **Stage 1. General reward designs.** Verify the real R2 PPO baseline, checkpoint recovery and evaluation. Train all eight dense-PPO arms R0–R7 with seeds 0, 1 and 2. Evaluate each final checkpoint on all 16 frozen test starts. Deliver the main report with surviving wins and behavior, linked traces, and one final presentation video per run.
2. **Stage 2. Bed-strategy exploration.** After the Stage 1 report succeeds, train BedStrat and BurstDPS on the same three seeds and evaluate on the same starts. Reuse Stage 1 R5. Deliver the three-way paired report, six additional final checkpoints and videos, and evidence of how often each bonus occurred during training. Report a measured zero win rate or zero damaging beds when observed.

A stage is complete when its final checkpoints, evaluation files, videos and report are present for all scheduled runs. A real-client probe or a short PPO smoke verifies the software and belongs in the verification record.

## If time remains

**Stage 3. MoE and policy distillation are optional.** Consider an MoE versus dense-PPO comparison or a smaller student distilled from a frozen policy only after both required reports are complete. Select the reward and teacher using validation worlds. Use a separate experiment directory and compute budget. The default Slurm submission ends with Stage 2.

## Research invariants

- Begin every episode in the End with a full-health dragon, the ten initial crystals, the fixed inventory, and zero Endermen. Preserve vanilla healing and combat. A surviving kill with crystals standing is a valid win.
- Keep R3 as a branch from R2. Compare R2 with R4 to isolate repeat damage credit. R6 and R7 differ only on eligible deaths below 20% current dragon HP. Never infer the death-tick HP from the episode minimum.
- BedStrat credits player-attributed bed damage below the previous all-cause HP minimum. BurstDPS credits improvement in the episode's largest 40-tick sum of player-attributed new-low HP, with a 0.50 coefficient and a 200-HP denominator. Use server ticks for its clock. Weapon labels serve the behavior analysis. Both treatments inherit R5 and its terminal rule. Verify the inclusive window, healing, duplicate events and within-decision peaks with the tests and the two real replay fixtures.
- Use the Stage 1 R5 runs once. The Stage 2 report pairs all three contrasts across seeds 0–2 and the identical 16 held-out starts. Report surviving wins, damaging-bed episodes, peak effective DPS, kill time among wins and timeouts. Use event-aligned videos to verify the sequence for a fountain tactic.
- Use player-visible observations for both actor and critic. Keep server telemetry in reward calculation and diagnostics. Training and evaluation share the action and observation contracts.
- Use independent PPO runs with the paired seeds and disjoint world splits in `manifests/`. Hold architecture, initialization, action budget, encounter, and evaluation starts fixed across arms. Record any change to the frozen protocol in a new experiment directory.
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

Run `bash slurm/submit_study.sh` for the default study. The main training array releases up to 24 independent one-GPU runs after smoke. Each matching evaluation follows its own training task via `aftercorr`. The main report waits for the whole evaluation array. Only a successful main report releases the six `ENDFIGHT_SERIES=bed` training jobs. The final report waits for all six matching evaluations. Stage 3 has no automatic submission.

| Stage 2 reward | Array tasks for seeds 0, 1, 2 | Persistent run directory |
| --- | --- | --- |
| BedStrat | 0, 1, 2 | `extensions/BedStrat/<seed>/` |
| BurstDPS | 3, 4, 5 | `extensions/BurstDPS/<seed>/` |

Keep all tasks within a stage eligible together. Actual concurrency depends on allocated GPUs, CPUs, RAM and account limits. For manual submission a suffix such as `%4` caps that array at four simultaneous tasks.

For a manual retry, use the same task IDs for training and evaluation. For example, set `smoke` to the successful smoke job ID to run R5 by itself.

```bash
export ENDFIGHT_SERIES=main
submit=(sbatch --parsable -A "$DCC_ACCOUNT" -p "$GPU_PARTITION" -o "$ENDFIGHT_DATA/logs/%x-%j.out")
r5=$("${submit[@]}" --array=15-17 --dependency="afterok:${smoke%%;*}" slurm/train_array.sbatch)
"${submit[@]}" --array=15-17 --dependency="aftercorr:${r5%%;*}" slurm/evaluate_array.sbatch
```

Choose either the default workflow or disjoint manual task ranges for the same experiment. Resubmit an interrupted ID with the same manifest, series and experiment root, then attach its evaluation and downstream dependencies to the successful replacement. When recovering Stage 2, export `ENDFIGHT_SERIES=bed` for both array commands. Keep the Stage 1 report as the dependency for Stage 2 training. [Slurm array dependencies](https://slurm.schedmd.com/job_array.html#dependencies)

Keep credentials, third-party game files, caches, generated worlds and run artifacts outside Git. Use repository-relative paths in checked-in code and examples. Write code comments and project documentation in English.
