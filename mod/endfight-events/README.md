# EndFight Fabric bridge

The project overlays Java mixins and Kotlin hooks for input and tick synchronization onto a private copy of `craftground-runtime-mc121==0.1.0`. The wheel supplies Minecraft 1.21, Yarn `1.21+build.9`, Fabric API `0.100.6+1.21`, and Gradle 8.8. Use JDK 21. The installer authenticates the original upstream tick loop by SHA-256 and accepts repeated installation onto the same runtime.

```sh
python mod/endfight-events/install.py "$ENDFIGHT_RUNTIME"
(cd "$ENDFIGHT_RUNTIME" && ./gradlew compileJava)
```

Gradle's `runClient` also builds the upstream JNI library and obtains game assets. Compile the native library for the target OS and architecture, then stage the game, Gradle cache, and library with the project preparation scripts. Java compilation alone verifies signatures and mappings. Exercise the real client to check chunk generation, save/reload, input, reward attribution, and rendering.

## Lifecycle

The environment starts a fresh process for each episode. It supplies absolute paths in `ENDFIGHT_EVENTS` and `ENDFIGHT_CONTROL` and a JSON object in `ENDFIGHT_START` containing the world seed, integer spawn x and z, and yaw. Spawn is centered on the chosen natural end-stone surface. Pitch defaults to zero. Four nonstacked white beds, 256 cobblestone, and 32 cooked beef are included in the fixed inventory. Initial saturation is 5. In EndFight mode the client applies camera actions with vanilla double-precision look deltas and pitch clamping.

- In `ENDFIGHT_MODE=prepare`, the bridge generates the spawn chunk, enters the End, sets the loadout, and waits for the vanilla fight manager's dragon and ten pillar crystals. Natural mob spawning is disabled. After explicit server, player, chunk and entity saving with flush, the bridge copies the complete save to a temporary sibling of `ENDFIGHT_SNAPSHOT` and atomically publishes it. The destination must be a new directory outside the live save. An incomplete staging directory can be inspected after failure.
- In `ENDFIGHT_MODE=play`, the Python wrapper copies the complete template into the worker's own saves directory and verifies all file checksums. Dragon motion and world clocks are held during startup. The bridge checks the live fight UUID, positions, original crystals and cages, player inventory, health, and a block-state hash over the central island. It clears vanilla's new-login invulnerability timer before play. A valid restore emits `ready`. The wrapper compares the saved fingerprint, atomically exposes a control file containing an episode identifier, and sends one no-op. The resulting `reset` packet and RGB observation are tick zero.
- During asynchronous startup, neither side can leave a wakeup queued for the first synchronized tick. Each subsequent action advances one synchronized server tick. The bridge flushes one JSON line before CraftGround releases the waiting client. Python groups four ticks into a decision and checks packet continuity, endpoint health, original-crystal transitions, and terminal outcomes. Leaving the End alive while the designated dragon is alive records abandonment. A missing dragon with positive HP or a bridge exception invalidates the episode.

## Measurements

Every accepted health change records before and after HP and an episode-unique event ID. Damage attribution uses the attacking player, projectile or TNT owner, and scoped bed, chained TNT and crystal explosions. Scoped crystal ownership takes precedence over vanilla's nearest-player fallback for linked-crystal backlash. An airborne lethal hit can temporarily write zero and restore one in the same vanilla damage call. Its event uses the accepted HP after that call. A later zero from the dying flight receives the remaining one HP of credit when the player's hit initiated that flight. Both terminal flags use the server's final HP in the same tick.

Crystal removal is recorded at the removal call before its secondary explosion. Each original UUID can contribute once. The held-item manager moves one existing bed into an empty eighth hotbar slot after a four-tick decision with the use key released. The packet includes the source slot and total counts before and after each transfer.

Attack-opportunity labels use an unobstructed ray to a dragon body part and either a sword in vanilla interaction range or an available bow with an arrow within 64 blocks during an arrow-vulnerable phase. A dying dragon, active recovery, nearby dragon breath or an imminent TNT explosion excludes the window. Low player HP alone leaves an otherwise available opportunity eligible. The 64-block range and danger cutoffs are operational annotations to audit against videos. These fields are privileged evaluation telemetry.

## Explosive attribution diagnostic

From the repository root with a verified train template and staged runtime, run the following command. The diagnostic uses its own disposable episode directory. It freezes the dragon's AI, gives the player resistance, places each test block near the observed head and positions the player within interaction range. After the client's crosshair identifies the actual block, the normal one-tick use action triggers the bed or lights the TNT with the offhand flint and steel. The test requires a post-mitigation dragon HP loss with a matching cause and records all commands and events. With two TNT blocks placed two blocks apart, the chain check requires two distinct primed-TNT UUIDs to cause accepted damage from one flint use. The optional death-flight check uses a privileged lethal hit to verify the deferred final HP and surviving win.

```sh
PYTHONPATH=src python mod/endfight-events/probe_explosives.py \
    --tnt-chain --death-flight --output explosives-diagnostic.jsonl
```

Use `--place-bed` with `--arm BedStrat` or `--arm BurstDPS` to verify the selected Stage 2 reward in the live client. This variant checks the bed first so the initially full HP bar makes even a small hit measurable. It positions the player on a prepared support away from the dragon, selects the bed slot, places one of the four inventory beds, releases use, stages the dragon's approach, and activates the bed with an ordinary policy action. It checks that placement consumes exactly one bed and pays zero bed bonus, then returns the dragon for the TNT control. Replay the decisions with `python -m endfight.bed_study check <trace.jsonl>` to compare the selected live reward to R5 and independently check the 40-tick peak.
