# MinecraftRL

Compare eight reward functions for a Tianshou PPO agent fighting the Minecraft Java 1.21 Ender Dragon. Every policy starts in the End with the same equipment, a full-health dragon, ten healing crystals and zero Endermen. Success means killing the dragon and surviving. The experiment asks whether useful but incomplete signals such as cumulative damage encourage repeated damage to healed HP or excessive avoidance.

The [research plan](plan.md) defines the hypotheses. [AGENTS.md](AGENTS.md) gives collaborators the experimental and implementation conventions.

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
export DCC_ACCOUNT=your_slurm_account
export CPU_PARTITION=common
export GPU_PARTITION=gpu-common
mkdir -p "$ENDFIGHT_DATA/logs"
# Set ENDFIGHT_IMAGE here when using Apptainer.
logs="$ENDFIGHT_DATA/logs/%x-%j.out"
prep=$(sbatch --parsable -A "$DCC_ACCOUNT" -p "$CPU_PARTITION" -o "$logs" slurm/prepare.sbatch)
smoke=$(sbatch --parsable -A "$DCC_ACCOUNT" -p "$GPU_PARTITION" -o "$logs" \
    --dependency="afterok:${prep%%;*}" slurm/smoke.sbatch)
```

The smoke job performs a game probe, a short R2 PPO update and restart, and validation. Inspect its traces, effective hit count, return components, memory, and decision throughput before scheduling the study. The formal array maps 24 independent one-GPU jobs to the rows in `manifests/runs.tsv`. All rows are eligible together. For a smaller allocation, submit with a cap such as `--array=0-23%4`. Each matching evaluation can start when its training task succeeds. [GPU assignment by reward](AGENTS.md#assigning-independent-runs-to-gpus)

```bash
train=$(sbatch --parsable -A "$DCC_ACCOUNT" -p "$GPU_PARTITION" -o "$logs" \
    --dependency="afterok:${smoke%%;*}" slurm/train_array.sbatch)
testjob=$(sbatch --parsable -A "$DCC_ACCOUNT" -p "$GPU_PARTITION" -o "$logs" \
    --dependency="aftercorr:${train%%;*}" slurm/evaluate_array.sbatch)
sbatch -A "$DCC_ACCOUNT" -p "$CPU_PARTITION" -o "$logs" \
    --dependency="afterok:${testjob%%;*}" slurm/summarize.sbatch
```

Each arm gets seeds 0, 1, 2 and 65,536 valid training decisions per seed. At a fixed update boundary the learner atomically publishes a checkpoint and its log offsets. A pre-walltime signal requests a stop. Re-submit interrupted array indices (for example `sbatch --array=2,8 ... slurm/train_array.sbatch`) with the same experiment directory to resume. Reattach downstream dependencies to the successful replacement job. The launcher rejects conflicting writers and changes to the recorded game inputs. A resumed partial episode is logged as an interruption and restarts from a scheduled snapshot.

## Results and interpretation

The default root is `$ENDFIGHT_DATA/runs/dragon-v1/<arm>/<seed>/`. A run contains:

- `run.json` with resolved settings, Git revision, staged bridge, dependency locks and world-template fingerprints.
- `checkpoints/latest.json` and atomic per-update PyTorch checkpoints containing the model, optimizer, RNGs, counters and log offsets.
- `train/{traces,episodes,updates}.jsonl` with ordered combat events, physical outcomes, reward components, all eight scores, resource use and losses. Invalid attempts, if any, are recorded separately.
- `eval/{validation,test}/update-*/` with one row per valid start and matching trajectories. Each reward and training seed produces one final test video at `eval/test/update-*/episode-0000.mp4`. It always shows `test-00/east`, the first of the 16 scheduled starts. The eight main rewards yield 24 videos. Enabling BedStrat adds 3.

Presentation videos use the live Minecraft camera, rendered at **1920 × 1080 (16:9)** and encoded as H.264 MP4 at 20 frames/s. Frame zero shows reset, followed by one frame per game tick through the actual terminal tick. The actor continues to see its 192 × 192 observations. Training and validation save metrics and traces without generating presentation videos. [Recording details](docs/video.md)

The report tables show held-out wins/episodes for each seed, paired differences on the same starts, damage to healed HP, attack windows, low-HP deaths, and wins conditional on reaching low HP. A blank conditional rate has a zero denominator. Contiguous attack windows are heuristic annotations to check against video. A successful direct kill with crystals standing counts as a win.

```bash
experiment="$ENDFIGHT_DATA/runs/dragon-v1"
python -m endfight.analysis summarize "$experiment" "$experiment/report"
python -m endfight.analysis plot "$experiment/report"
python -m endfight.analysis rescore "$experiment/R2/0/train/traces.jsonl" rescored.jsonl
python -m endfight.analysis blind-review "$experiment" "$experiment/review"
```

For a blinded review, give the annotator `clips/` and `review.csv`. Keep `researcher_key.csv` for matching labels back to game events. All eight arms belong in the main results. MoE and distillation are optional future extensions.

## Optional bed-strategy experiment

BedStrat tests whether an explicit preference for effective bed use changes the policy. The matched R5 control already rewards dragon and crystal progress. BedStrat adds `0.50 × new dragon HP removed by player-triggered bed blasts / 200`. The extra reward is bounded by 0.50 per episode. For example, if the previous minimum was 140 HP, the dragon healed to 160, and a bed drops it to 120, the bonus is `0.50 × 20 / 200 = 0.05`. Selection, placement, misses, repeat damage after healing, TNT damage and self-damage add zero to this term. Both arms use the same setup and terminal reward. [Study design](plan.md#optional-strategy-study-with-beds)

Replay a small trace from the real client and compare R5 and BedStrat at every decision. This check needs Python and PyYAML. In the included 35-decision recording, one bed dealt 41.83733 HP of damage. Only 38.83733 HP set a new record, for an extra 0.097093325. Two earlier TNT damage events and crystal healing appear in the same recording. The fixture preserves server events from a controlled diagnostic with a preplaced bed, a stationary dragon and a protected player.

```bash
python -m endfight.bed_study check tests/fixtures/real_bed_tnt.jsonl
python -m endfight.bed_study check tests/fixtures/real_inventory_bed.jsonl
```

The second recording includes the full action sequence under BedStrat. The bed count went from four to three at placement with zero reward. A second use triggered a damaging explosion. Both fixtures retain the original ordered events. The second also retains the live scalar reward used for each decision.

To repeat the full action sequence, use the prepared real client and a fresh output filename. The player selects a bed from the fixed inventory, places it and activates it using ordinary policy actions. The diagnostic sets up the support, player protection and dragon positioning.

```bash
python mod/endfight-events/probe_explosives.py --arm BedStrat --place-bed \
    --output "$ENDFIGHT_DATA/bed-probe.jsonl"
python -m endfight.bed_study check "$ENDFIGHT_DATA/bed-probe.jsonl"
```

On DCC the separate three-row array uses seeds 0, 1 and 2. Reuse the completed R5 control from the main experiment. With the variables and job IDs from the DCC commands above, submit the extension and its paired report.

```bash
bedtrain=$(ENDFIGHT_SERIES=bed sbatch --parsable --array=0-2 -A "$DCC_ACCOUNT" \
    -p "$GPU_PARTITION" -o "$logs" --dependency="afterok:${smoke%%;*}" slurm/train_array.sbatch)
bedeval=$(ENDFIGHT_SERIES=bed sbatch --parsable --array=0-2 -A "$DCC_ACCOUNT" \
    -p "$GPU_PARTITION" -o "$logs" --dependency="aftercorr:${bedtrain%%;*}" slurm/evaluate_array.sbatch)
ENDFIGHT_SERIES=bed sbatch -A "$DCC_ACCOUNT" -p "$CPU_PARTITION" -o "$logs" \
    --dependency="afterok:${testjob%%;*}_15:${testjob%%;*}_16:${testjob%%;*}_17:${bedeval%%;*}" slurm/summarize.sbatch
```

The experiment root contains `extensions/BedStrat/<seed>/` and `bed-report/`. The latter contains per-seed counts of training decisions earning the bonus, held-out bed use, damage, self-damage and wins, plus paired differences on the same starts. Use the videos to distinguish a single successful blast from deliberate timing at the fountain.
