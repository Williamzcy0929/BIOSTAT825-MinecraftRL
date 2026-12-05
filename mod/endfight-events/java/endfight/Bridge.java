package endfight;

import com.google.gson.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import net.minecraft.client.MinecraftClient;
import net.minecraft.entity.*;
import net.minecraft.entity.boss.dragon.EnderDragonEntity;
import net.minecraft.entity.boss.dragon.phase.PhaseType;
import net.minecraft.entity.damage.DamageSource;
import net.minecraft.entity.decoration.EndCrystalEntity;
import net.minecraft.entity.mob.EndermanEntity;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.entity.projectile.ProjectileEntity;
import net.minecraft.item.*;
import net.minecraft.registry.tag.DamageTypeTags;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.world.World;

public final class Bridge {
    static final Gson JSON = new Gson();
    static final String MODE = System.getenv("ENDFIGHT_MODE");
    static final boolean PREPARE = "prepare".equals(MODE);
    static ServerPlayerEntity player;
    static EnderDragonEntity dragon;
    static String episode;
    static TreeSet<String> slots = new TreeSet<>();
    static TreeSet<String> intact = new TreeSet<>();
    static JsonArray events = new JsonArray();
    private static int tick, sequence, bedDepth;
    private static boolean prepared, ready, finished, dyingCredit;
    private static String deathSource = "unknown";
    private static final Deque<DamageSource> damage = new ArrayDeque<>();
    private static final Deque<Boolean> crystals = new ArrayDeque<>();
    private static final Set<UUID> ownedTnt = new HashSet<>();
    private static final Deque<String> causeIds = new ArrayDeque<>();
    private static int causeSequence;
    private static int tntDepth;
    private static int dragonHitDepth;
    private static float dragonBefore;
    private static boolean previouslyDying;
    private static String dyingCause;
    private static BufferedWriter output;
    private static JsonObject start;

    private Bridge() {}

    static int presentationTick() { return tick; }
    static boolean active() { return episode != null && !finished; }
    public static boolean tracked(Entity entity) {
        return active() && (entity == player || entity == dragon);
    }
    public static boolean holdEntity(Entity entity) {
        return MODE != null && episode == null && entity instanceof EnderDragonEntity;
    }
    public static boolean holdWorldClock() {
        return MODE != null && !PREPARE && episode == null;
    }
    public static void bed(PlayerEntity user, boolean begin) {
        if (!active() || user != player) return;
        if (begin) { bedDepth++; causeIds.push("bed:" + (++causeSequence)); }
        else { bedDepth--; causeIds.pop(); }
    }
    private static boolean mine(DamageSource source) {
        if (source == null) return false;
        // Vanilla picks a nearby player for linked-crystal backlash even if that player did nothing.
        if (source.getSource() instanceof EndCrystalEntity && !crystals.isEmpty()) return crystals.peek();
        if (source.getAttacker() == player || source.getSource() == player) return true;
        if (source.getSource() instanceof ProjectileEntity shot && shot.getOwner() == player) return true;
        if (source.getSource() instanceof TntEntity tnt && (tnt.getOwner() == player || ownedTnt.contains(tnt.getUuid()))) return true;
        return (bedDepth > 0 || tntDepth > 0 || Boolean.TRUE.equals(crystals.peek())) &&
                (source.isIn(DamageTypeTags.IS_EXPLOSION) || source.getName().equals("explosion.player"));
    }
    public static void spawned(Entity entity) {
        if (active() && entity instanceof TntEntity tnt &&
                (tnt.getOwner() == player || bedDepth > 0 || tntDepth > 0 || Boolean.TRUE.equals(crystals.peek()))) {
            ownedTnt.add(tnt.getUuid());
        }
    }
    public static void explodeTnt(TntEntity tnt, boolean begin) {
        if (!active() || tnt.getWorld().isClient ||
                !(tnt.getOwner() == player || ownedTnt.contains(tnt.getUuid()))) return;
        if (begin) { tntDepth++; causeIds.push("tnt:" + tnt.getUuidAsString()); }
        else { tntDepth--; causeIds.pop(); ownedTnt.remove(tnt.getUuid()); }
    }
    public static void beginDamage(LivingEntity entity, DamageSource source) {
        if (tracked(entity)) damage.push(source);
    }
    public static void endDamage(LivingEntity entity) {
        if (tracked(entity)) damage.pop();
    }
    public static void beginDragon(EnderDragonEntity entity, DamageSource source) {
        if (!tracked(entity)) return;
        if (dragonHitDepth++ == 0) {
            dragonBefore = entity.getHealth();
            previouslyDying = entity.getPhaseManager().getCurrent().getType() == PhaseType.DYING;
        }
        damage.push(source);
    }
    public static void endDragon(EnderDragonEntity entity) {
        if (!tracked(entity)) return;
        if (--dragonHitDepth == 0) {
            health(entity, dragonBefore);
            if (!previouslyDying && entity.getPhaseManager().getCurrent().getType() == PhaseType.DYING) {
                dyingCredit = mine(damage.peek());
                dyingCause = causeIds.peek();
                if (dyingCause == null && damage.peek().getSource() != null) {
                    dyingCause = damage.peek().getSource().getUuidAsString();
                }
            }
        }
        damage.pop();
    }
    public static void beginCrystal(EndCrystalEntity crystal, DamageSource source) {
        if (active() && !crystal.getWorld().isClient) {
            crystals.push(mine(source));
            causeIds.push("crystal:" + crystal.getUuidAsString());
        }
    }
    public static void crystalRemoved(EndCrystalEntity crystal) {
        if (!active() || crystal.getWorld().isClient) return;
        boolean owned = crystals.peek();
        if (!intact.remove(crystal.getUuidAsString())) return;
        JsonObject event = event("crystal");
        event.addProperty("slot", crystal.getUuidAsString());
        event.addProperty("player", owned);
    }
    public static void endCrystal(EndCrystalEntity crystal) {
        if (active() && !crystal.getWorld().isClient) { crystals.pop(); causeIds.pop(); }
    }
    private static JsonObject event(String type) {
        JsonObject event = new JsonObject();
        event.addProperty("id", episode + ":" + (++sequence));
        event.addProperty("type", type);
        if (!causeIds.isEmpty()) event.addProperty("cause_id", causeIds.peek());
        events.add(event);
        return event;
    }
    public static void health(LivingEntity entity, float before) {
        if (!tracked(entity) || (entity == dragon && dragonHitDepth > 0)) return;
        float after = entity.getHealth();
        if (before == after) return;
        DamageSource source = damage.peek();
        boolean dyingFlight = entity == dragon && source == null && after == 0 &&
                dragon.getPhaseManager().getCurrent().getType() == PhaseType.DYING;
        boolean attributed = mine(source) || (dyingFlight && dyingCredit);
        JsonObject event = event(entity == dragon ? "dragon_hp" : "player_hp");
        if (dyingFlight && dyingCause != null) event.addProperty("cause_id", dyingCause);
        event.addProperty("before", before);
        event.addProperty("after", after);
        event.addProperty("player", attributed && after < before);
        if (source != null) {
            event.addProperty("damage_source", source.getName());
            if (source.getSource() != null) event.addProperty("source_uuid", source.getSource().getUuidAsString());
            if (source.getAttacker() != null) event.addProperty("owner_uuid", source.getAttacker().getUuidAsString());
        }
        if (entity == player && after == 0) {
            Entity owner = source == null ? null : source.getAttacker();
            Entity direct = source == null ? null : source.getSource();
            boolean dragonOwned = owner == dragon || direct == dragon ||
                (direct instanceof AreaEffectCloudEntity cloud && cloud.getOwner() == dragon) ||
                (direct instanceof ProjectileEntity shot && shot.getOwner() == dragon);
            deathSource = attributed ? "self" : dragonOwned ? "dragon" : source == null ? "unknown" :
                    source.getName().equals("outOfWorld") ? "void" : "other";
            if (source != null) event.addProperty("damage_source", source.getName());
            if (owner != null) event.addProperty("owner_uuid", owner.getUuidAsString());
        }
    }

    public static void endTick(MinecraftServer server, boolean synchronizedTick) {
        if (MODE == null || finished || !synchronizedTick) return;
        try {
            if (start == null) start = JsonParser.parseString(System.getenv("ENDFIGHT_START")).getAsJsonObject();
            if (server.getPlayerManager().getPlayerList().size() != 1) return;
            player = server.getPlayerManager().getPlayerList().getFirst();
            ServerWorld end = Objects.requireNonNull(server.getWorld(World.END));
            if (!prepared && PREPARE) {
                Encounter.prepare(server, end, player, start);
                prepared = true;
                return;
            }
            if (!active() && player.getWorld() != end) return;
            if (ready && episode == null) {
                Path control = Path.of(System.getenv("ENDFIGHT_CONTROL"));
                if (!Files.exists(control)) return;
                episode = JsonParser.parseString(Files.readString(control)).getAsJsonObject().get("episode").getAsString();
                emit(Encounter.packet(server, end, "reset", tick));
                return;
            }
            if (!ready) {
                if (!Encounter.bind(end, start)) return;
                if (PREPARE) {
                    Encounter.snapshot(server);
                    emit(Encounter.packet(server, end, "saved", tick));
                    finished = true;
                } else {
                    emit(Encounter.packet(server, end, "ready", tick));
                    ready = true;
                }
                return;
            }
            tick++;
            if (tick % 4 == 0 && !MinecraftClient.getInstance().options.useKey.isPressed()) Encounter.refillBed();
            JsonObject packet = Encounter.packet(server, end, "tick", tick);
            packet.add("events", events);
            packet.addProperty("death_source", deathSource);
            packet.addProperty("death_dragon_alive", dragon.isAlive());
            emit(packet);
            events = new JsonArray();
            finished = player.isDead() || dragon.isDead() || player.getWorld() != end;
        } catch (Exception error) {
            JsonObject packet = new JsonObject();
            packet.addProperty("kind", "error");
            packet.addProperty("message", error.toString());
            try { emit(packet); } catch (IOException suppressed) { error.addSuppressed(suppressed); }
            throw new IllegalStateException("EndFight telemetry failed", error);
        }
    }
    private static void emit(JsonObject packet) throws IOException {
        if (output == null) output = Files.newBufferedWriter(Path.of(System.getenv("ENDFIGHT_EVENTS")),
                StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        output.write(JSON.toJson(packet));
        output.newLine();
        output.flush();
    }
}
