# Working on MinecraftRL

Read `plan.md` for the experimental design and `README.md` for the runnable commands. All eight rewards are formal comparisons. The first milestone is a dense categorical PPO baseline in a real, restored End world.

## Research invariants

- Begin every episode in the End with a full-health dragon, the ten initial crystals, the fixed inventory, and zero Endermen. Preserve vanilla healing and combat. A surviving kill with crystals standing is a valid win.
- Keep R3 as a branch from R2. Compare R2 with R4 to isolate repeat damage credit. R6 and R7 differ only on eligible deaths below 20% current dragon HP. Never infer the death-tick HP from the episode minimum.
- BedStrat is an optional strategy intervention with R5 as its paired control. Use `manifests/bed_runs.tsv` and the separate report in `bed_study.py`. Credit only player-attributed bed damage that establishes a new episode HP minimum. Check the real-event fixture when changing this rule.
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

For maximum parallelism, submit the main train array once with `--array=0-23` after the successful smoke job. With the optional BedStrat study enabled, submit its separate `ENDFIGHT_SERIES=bed` array with `--array=0-2` after the same smoke. Up to 24 main and 3 optional training tasks can be eligible together. Actual concurrency depends on available GPUs, CPUs, RAM and account limits. A suffix such as `%4` caps that array at four simultaneous tasks when a cap is desired.

To run a single design, use its row range for both training and evaluation. For example, with the account, partition, log path and smoke job ID from the README:

```bash
submit=(sbatch --parsable -A "$DCC_ACCOUNT" -p "$GPU_PARTITION" -o "$logs")
r5=$("${submit[@]}" --array=15-17 --dependency="afterok:${smoke%%;*}" slurm/train_array.sbatch)
"${submit[@]}" --array=15-17 --dependency="aftercorr:${r5%%;*}" slurm/evaluate_array.sbatch
```

Choose either the full main array or disjoint reward ranges for the same experiment. Submitting both would duplicate writers. Use `aftercorr` with matching task IDs so each evaluation can start as soon as its own training run finishes. Resubmit an interrupted ID with the same manifest and experiment root, then attach that ID's evaluation to the replacement job. Aggregate after the required evaluations finish. [Slurm array dependencies](https://slurm.schedmd.com/job_array.html#dependencies)

Keep credentials, third-party game files, caches, generated worlds and run artifacts outside Git. Use repository-relative paths in checked-in code and examples. Write code comments and project documentation in English.
