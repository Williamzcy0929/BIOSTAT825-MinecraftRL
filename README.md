# MinecraftRL

Compare eight reward functions for a Tianshou PPO agent fighting the Minecraft Java 1.21 Ender Dragon. Every policy starts in the End with the same equipment, a full-health dragon, ten healing crystals and zero Endermen. Success means killing the dragon and surviving. The experiment asks whether useful but incomplete signals such as cumulative damage encourage repeated damage to healed HP or excessive avoidance.

The default study completes the eight-reward comparison first, then compares R5, weapon-neutral BurstDPS and bed-specific BedStrat on paired seeds and starts. An optional third stage runs four-expert PPO and distills a validation-selected teacher into two compact policies. The [research plan](plan.md) defines the hypotheses. [AGENTS.md](AGENTS.md) lists required deliverables and collaborator conventions.

Windows users can run the real encounter in x86-64 WSL 2 and replay reward fixtures in native PowerShell. [Windows setup and verification](docs/windows.md)

## Start with the code and replay tests

Use Python 3.11. Run commands from the checkout. The CPU-only reward and metric tests use PyYAML and pytest. The full suite also exercises real Tianshou PPO on small synthetic transitions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q tests/test_reward_traces.py
```

For an Apple Silicon Mac, install the platform lock and run the full suite. The Linux x86-64 lock includes the CUDA libraries for the pinned PyTorch wheel.

```bash
python -m pip install -r requirements/macos-arm64.txt
python -m pytest -q
```

## Launch a real encounter on macOS

Use a JDK 21, Xcode Command Line Tools, Git, and the CMake executable from the Python environment. The account running the game should have a valid Java Edition license. CraftGround runs a local single-player development client. The first setup downloads game assets and dependencies. No Minecraft credentials enter the project or Slurm jobs. [CraftGround runtime](https://pypi.org/project/craftground-runtime-mc121/0.1.0/) · [Installation and licensing](https://docs.pytorch.org/rl/0.15/reference/generated/knowledge_base/MINECRAFT.html)

```bash
export ENDFIGHT_DATA="$PWD/artifacts/macos"
export ENDFIGHT_RUNTIME="$ENDFIGHT_DATA/runtime"
export ENDFIGHT_TEMPLATES="$ENDFIGHT_DATA/templates"
export GRADLE_USER_HOME="$ENDFIGHT_DATA/gradle"
export JAVA_HOME="$(/usr/libexec/java_home -v 21)"
export PATH="$JAVA_HOME/bin:$PATH"
python scripts/stage_runtime.py "$ENDFIGHT_RUNTIME"
bash scripts/build_runtime.sh
python -m endfight.envs prepare --split train --limit 1
export ENDFIGHT_GRADLE_OFFLINE=1
python -m endfight.envs smoke --split train --limit 1 --output "$ENDFIGHT_DATA/smoke.jsonl"
python -m endfight.envs probe --split train --limit 1 --output "$ENDFIGHT_DATA/probe.jsonl"
```

`prepare` creates a private template, saves and hashes the entire world, then cold-loads it before publishing it. `smoke` checks real actions and changing pixels. `probe` uses a disposable clone for reference combat events. Supply fresh output filenames for additional probes. The [runtime notes](docs/runtime.md) cover camera controls, telemetry, and platform prerequisites. Formal runs prepare **all** starts by omitting the split and limit flags during online preparation.

Run a short real PPO baseline, deliberately stop after one completed update and resume the second. The smoke scope uses the prepared training start.

```bash
run="$PWD/runs/local-smoke/R2/0"
python -m endfight.train --arm R2 --seed 0 --run-dir "$run" --device cpu \
    --smoke-start train-00/east --steps 16 --rollout 8 --stop-after-updates 1
python -m endfight.train --arm R2 --seed 0 --run-dir "$run" --device cpu --resume
python -m endfight.evaluate --run-dir "$run" --device cpu --split train \
    --demo-start train-00/east --demo-output "$PWD/runs/demos"
```

For a Mac demo of a **formal Linux checkpoint**, transfer its run metadata, checkpoint manifest, selected checkpoint and the corresponding original world template including its manifest. Stage the matching bridge and game runtime for macOS. Use the evaluation command above with the formal run directory, `--split test --demo-start test-00/east`. Each demo writes a separate video and event log.

## Train on Duke Compute Cluster

Select a writable persistent project directory and an account and partitions available to you. The batch scripts use job-local scratch for writable worlds and project storage for software, pristine templates and outputs. The default headless renderer runs Xvfb with Mesa software OpenGL. PPO uses the requested GPU. An existing compatible display can be selected with `ENDFIGHT_RENDERER=display`. Confirm graphics and throughput in a compute allocation before budgeting the matrix. [Duke Slurm guide](https://oit-rc.pages.oit.duke.edu/rcsupportdocs/dcc/) · [Duke storage](https://oit-rc.pages.oit.duke.edu/rcsupportdocs/storage/)

Two Linux runtime options are supported. Use site packages/modules providing Python 3.11 with venv, JDK 21, Git, make, a C/C++ compiler, OpenGL and GLEW development libraries, and Xvfb with Mesa drivers. Alternatively, build `containers/EndFight.def` with Apptainer on a Linux builder supporting container builds, then set `ENDFIGHT_IMAGE` to the resulting SIF. The image contains the native toolchain. Game downloads occur in the project owner's preparation job. `prepare.sbatch` installs the Linux Python lock in a persistent venv, builds the bridge, warms caches and verifies the world templates. [Duke container guide](https://oit-rc.pages.oit.duke.edu/rcsupportdocs/software/containers/)

```bash
export ENDFIGHT_ROOT="$PWD"
export ENDFIGHT_DATA=/path/to/persistent/project/endfight-v1
export ENDFIGHT_EXPERIMENT="$ENDFIGHT_DATA/runs/dragon-burst-v1"
export DCC_ACCOUNT=your_slurm_account
export CPU_PARTITION=common
export GPU_PARTITION=gpu-common
# Set ENDFIGHT_IMAGE here when using Apptainer.
bash slurm/submit_study.sh
```

The launcher prints each job ID. Preparation stages the dependencies and worlds. Smoke performs a game probe, a short R2 PPO update, a restart and validation. The two research stages then run in order.

1. **General rewards.** The 24 one-GPU tasks in `manifests/runs.tsv` train R0–R7. Each evaluation follows its matching training task via `aftercorr`. Once all 24 evaluations succeed, the main summary writes `report/`.
2. **Bed-strategy exploration.** Successful completion of the main summary releases the six rows in `manifests/bed_runs.tsv`. Tasks 0–2 train BedStrat, and 3–5 train BurstDPS. Their evaluations follow the matching indices. The three-way report reuses the three Stage 1 R5 evaluations. [GPU assignment and manual retries](AGENTS.md#assigning-independent-runs-to-gpus)

### Slurm walltime

| Job | Time limit per job or array task |
| --- | ---: |
| Install dependencies, build the game and verify all 36 starts | 24 hours |
| Run the GPU smoke test, checkpoint recovery and validation | 12 hours |
| Train one PPO policy, including its scheduled validation | 48 hours |
| Evaluate one policy on 16 test starts and record its presentation video | 48 hours |
| Distill one student in optional Stage 3 | 48 hours |
| Generate a report or select the Stage 3 reward | 4 hours |

Training and held-out evaluation receive separate allocations for each seed. If all 16 test episodes reach 4,500 decisions, evaluation takes 20 hours at an assumed end-to-end rate of one decision per second. The optional MoE evaluation may run a second pass for an earlier teacher checkpoint. Each job releases its resources when it finishes. The default GPU requests fit the published two-day limit on `gpu-common`. For a different allocation, check the partition with `scontrol show partition "$GPU_PARTITION"` and the account with `sacctmgr show assoc user="$USER" format=Account,QOS,MaxWall`. [DCC partition and account limits](https://dcc.duke.edu/dcc/partitions/)

Each arm gets seeds 0, 1, 2 and 65,536 valid training decisions per seed. At a fixed update boundary the learner atomically publishes a checkpoint and its log offsets. Slurm signals PPO and distillation 30 minutes before the job limit so the learner can finish its current update and save. Resubmit interrupted training indices with the same series and experiment directory to resume. Reattach downstream dependencies to the successful replacement job. A resumed partial episode is logged as an interruption and restarts from a scheduled snapshot. Use a fresh experiment directory for this revision. All three compared arms must share the same code, configuration and staged game fingerprints.

## Results and interpretation

Stage 1 runs live under `$ENDFIGHT_EXPERIMENT/<arm>/<seed>/` and Stage 2 runs under `$ENDFIGHT_EXPERIMENT/extensions/<arm>/<seed>/`. A run contains the following files.

- `run.json` with resolved settings, Git revision, staged bridge, dependency locks and world-template fingerprints.
- `checkpoints/latest.json` and atomic per-update PyTorch checkpoints containing the model, optimizer, RNGs, counters and log offsets.
- `train/{traces,episodes,updates}.jsonl` with ordered combat events, physical outcomes, reward components, all eight scores, resource use and losses. Invalid attempts, if any, are recorded separately.
- `eval/{validation,test}/update-*/` with one row per valid start and matching trajectories. Each reward and training seed produces one final test video at `eval/test/update-*/episode-0000.mp4`. It always shows `test-00/east`, the first of the 16 scheduled starts. The two stages yield 24 and 6 videos respectively.

Presentation videos use the live Minecraft camera, rendered at **1920 × 1080 (16:9)** and encoded as H.264 MP4 at 20 frames/s. Frame zero shows reset, followed by one frame per game tick through the actual terminal tick. The actor continues to see its 192 × 192 observations. Training and validation save metrics and traces without generating presentation videos. [Recording details](docs/video.md)

The report tables show held-out wins/episodes for each seed, paired differences on the same starts, damage to healed HP, attack windows, low-HP deaths, and wins conditional on reaching low HP. A blank conditional rate has a zero denominator. Contiguous attack windows are heuristic annotations to check against video. A successful direct kill with crystals standing counts as a win.

```bash
experiment="$ENDFIGHT_EXPERIMENT"
python -m endfight.analysis summarize "$experiment" "$experiment/report"
python -m endfight.analysis plot "$experiment/report"
python -m endfight.analysis rescore "$experiment/R2/0/train/traces.jsonl" rescored.jsonl
python -m endfight.analysis blind-review "$experiment" "$experiment/review"
```

For a blinded review, give the annotator `clips/` and `review.csv`. Keep `researcher_key.csv` for matching labels back to game events. All eight general rewards belong in the main results.

## Stage 2 bed-strategy comparison

R5 rewards survival outcomes, new-low dragon HP and crystal progress. BedStrat adds `0.50 × new-low HP removed by player-triggered bed blasts / 200`. BurstDPS adds `0.50 × increase in the best 40-tick new-low HP sum / 200`. Every weapon contributes to that rolling record on the same terms. The window uses exact server ticks from reset. Healing and a later return to the previous HP minimum earn zero extra credit. Both bonuses have a 0.50 per-episode cap. [Study design](plan.md#stage-2-bed-strategy-exploration)

Replay the real client fixtures to check all three scores at every decision. This check needs Python and PyYAML. In the 35-decision recording, 38.83733 HP from a bed set a new low after crystal healing. BedStrat earns an extra 0.097093325. The bed and earlier TNT hit fell in one 40-tick window, giving 35.77302 peak effective HP/s and a BurstDPS bonus of 0.1788651. This controlled diagnostic used a preplaced bed, a stationary dragon and a protected player.

```bash
python -m endfight.bed_study check tests/fixtures/real_bed_tnt.jsonl
python -m endfight.bed_study check tests/fixtures/real_inventory_bed.jsonl
```

The second recording includes the full action sequence under BedStrat. The bed count went from four to three at placement with zero reward. A second use triggered a damaging explosion. Both fixtures retain the original ordered events. The second also retains the live scalar reward used for each decision.

To repeat the full action sequence, use the prepared real client and a fresh output filename. The player selects a bed from the fixed inventory, places it and activates it using ordinary policy actions. The diagnostic sets up the support, player protection and dragon positioning.

```bash
python mod/endfight-events/probe_explosives.py --arm BurstDPS --place-bed \
    --output "$ENDFIGHT_DATA/bed-probe.jsonl"
python -m endfight.bed_study check "$ENDFIGHT_DATA/bed-probe.jsonl"
```

The default launcher generates the report under `$ENDFIGHT_EXPERIMENT/bed-report/`. Run the same comparison locally against completed runs with this command.

```bash
python -m endfight.bed_study compare "$ENDFIGHT_EXPERIMENT" "$ENDFIGHT_EXPERIMENT/bed-report"
```

`bed_by_seed.csv` contains one row per seed and policy. Both bonus-exposure counts describe what that trajectory would earn under each reward. PPO trains only on the selected reward. `strategy_paired.csv` reports all three treatment-minus-control contrasts on identical starts, including surviving wins, damaging-bed episodes, timeouts, peak effective DPS and elapsed ticks on jointly won starts. `bed_vs_R5_paired.csv` retains the direct BedStrat–R5 comparison. Use the event-aligned videos to check whether a policy placed and detonated a bed during a dragon approach.

## Stage 3 mixture PPO and policy distillation

With the DCC environment variables above, queue all three stages in order with this command.

```bash
bash slurm/submit_study.sh --with-stage3
```

To add only Stage 3 to an experiment with both required reports already complete, keep `ENDFIGHT_EXPERIMENT` pointed at that experiment and use the following command.

```bash
bash slurm/submit_study.sh --stage3-only
```

Each MoE seed trains with the chosen dense reward, PPO budget and start schedule. Selection reads final validation episodes and verifies the dense checkpoints. Completed dense controls from revision `a14d45a` are supported with their matching game inputs. Continue interrupted PPO jobs using the checkout recorded in their run metadata.

For each teacher, both offline jobs read the same compressed training-only RGB/state shards and train a smaller CNN. Uniform sampling follows the stored observations. Balanced sampling reserves half the minibatch for represented combat strata. By default each pool contains at most 4,096 observations and each student runs 20,000 Adam updates. The offline jobs use a GPU without starting Minecraft. Evaluation uses the ordinary client on all 16 held-out starts. [Selection, sampling and metrics](plan.md#stage-3-optional-moe-and-policy-distillation)

All Stage 3 outputs are under `$ENDFIGHT_EXPERIMENT/stage3/`.

- `selection.json` records the validation scores, chosen reward, paired dense checkpoint hashes and budgets.
- `moe/<seed>/` contains PPO checkpoints and traces, per-update observation shards in `pool/` and evaluation gate weights. Each student directory, `uniform/<seed>/` or `balanced/<seed>/`, contains its frozen teacher and pool hashes, stratum counts, teacher gate summaries, KL losses, agreement, optimizer checkpoints and final evaluation. A signal checkpoints a student at a completed optimizer step. Retry the same method/seed with `--resume`.
- `report/by_seed.csv` compares the dense control, final MoE, actual teacher and both students. `report/paired.csv` contains four paired contrasts per seed. Kill-time differences use starts where both policies won. Actor size and CPU batch-one latency are measured for deployment under the same input and thread count. The final MoE and each final student record one 1080p video per seed.

For a small local integration check, use an already staged training template. The MoE collects observations on one real training start. Both students read those observations offline. Their checkpoints can be replayed with the ordinary train-split demo command.

```bash
smoke="$ENDFIGHT_DATA/smoke/architecture-check"
python -m endfight.train --arm R5 --architecture moe --seed 0 --run-dir "$smoke/moe" \
    --smoke-start train-00/east --steps 16 --rollout 8
for sampling in uniform balanced; do
    python -m endfight.distill --teacher-run "$smoke/moe" --sampling "$sampling" \
        --run-dir "$smoke/$sampling" --updates 32 --batch-size 8
done
```
