# Encounter runtime

Stage the pinned CraftGround 2.7.4 Python package and an extracted, patched mc121 0.1.0 Gradle project. The Python adapter passes that project to CraftGround's env_path and selects its V2 human keyboard interface. Set ENDFIGHT_RUNTIME to the patched project, ENDFIGHT_TEMPLATES to persistent snapshot storage and ENDFIGHT_SCRATCH to job-local storage. A prepared native library in the project's root is reused on the same OS and architecture. Set ENDFIGHT_GRADLE_OFFLINE=1 after staging all game assets, libraries, Gradle dependencies and the native renderer. An offline launch in a fresh allocation verifies the bundle.

The client uses 192 × 192 RAW RGB. CraftGround flips the framebuffer's vertical axis, and EndFight transposes HWC to CHW, stacking the last four decision frames. Reset repeats the initial frame four times. The 83 state entries in observation.py cover the player's health, food and absorption, ten resource counts, eight durability fractions, hotbar bed availability, selected slot, elapsed use and flint attempt clocks, remaining time and previous action. Each policy action drives up to four synchronized server ticks. A terminal event can end the action early. Advancing PPO requires a packet from each accepted tick.

## Prepare and verify a start

Run these commands in the repository after installing the Python package and staging the runtime.

```shell
python -m endfight.envs prepare --split train --limit 1
python -m endfight.envs smoke --split train --limit 1 --output first-smoke.jsonl
python -m endfight.envs probe --split train --limit 1 --output first-probe.jsonl
```

With no selection flags, prepare visits every row of manifests/starts.tsv. Each world and starting pose has its own complete snapshot. Preparation flushes the live save, checks the initial resources, hashes all files and performs a cold load into a private copy before publishing the template. An interrupted preparation can be restarted. Completed templates are checked on reuse. Each reset reclones the complete save and checks file hashes, a new live fingerprint and the first synchronized pre-action packet. ENDFIGHT_BOOT_TIMEOUT and ENDFIGHT_READY_TIMEOUT control maximum startup and readiness times in seconds. Failed game startups print the retained log location.

The smoke command takes policy actions and checks for nonblank, changing RGB. The probe command adds privileged Minecraft commands on a private disposable clone. It places the player within sword reach of a stationary dragon, requires an accepted hit from the ordinary attack action, and then requires separate player-attributed dragon damage, server healing, a player-attributed original crystal destruction, a dragon-attributed death and another successful cold reset. Its JSONL stage labels distinguish injected game events from policy actions. Probe damage is suitable for checking reward plumbing. Learned attack performance comes from separate held-out policy evaluation.

For a fresh macOS build where CMake finds an incompatible libpng, configure the pinned runtime's src/main/cpp with `-DCMAKE_DISABLE_FIND_PACKAGE_PNG=ON`, build it, and copy libnative-lib.dylib to the staged runtime root. RAW capture does not require the optional PNG encoder. For Linux, stage the matching libnative-lib.so and its shared-library dependencies.

The private Python client disables CraftGround's upstream scan for other workers' Java processes. It owns its game group and communication socket and runs in a separate Python process so a blocked game can be interrupted and retried. Reward telemetry and server positions stay outside policy observations.
