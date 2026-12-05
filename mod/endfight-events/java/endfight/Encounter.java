package endfight;

import com.google.gson.*;
import java.io.*;
import java.nio.file.*;
import java.security.*;
import java.util.*;
import net.minecraft.block.Blocks;
import net.minecraft.enchantment.Enchantments;
import net.minecraft.entity.*;
import net.minecraft.entity.boss.dragon.EnderDragonEntity;
import net.minecraft.entity.decoration.EndCrystalEntity;
import net.minecraft.entity.mob.EndermanEntity;
import net.minecraft.entity.projectile.ProjectileEntity;
import net.minecraft.item.*;
import net.minecraft.registry.*;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.WorldSavePath;
import net.minecraft.util.math.*;
import net.minecraft.world.*;
import net.minecraft.world.gen.feature.EndSpikeFeature;

final class Encounter {
    private static final List<Item> HOTBAR = List.of(Items.DIAMOND_SWORD, Items.BOW, Items.DIAMOND_PICKAXE,
            Items.COBBLESTONE, Items.COOKED_BEEF, Items.WATER_BUCKET, Items.GOLDEN_APPLE, Items.WHITE_BED, Items.TNT);
    private static final int[] COUNTS = {1,1,1,64,32,1,8,1,64};
    private static JsonObject arena;
    private static JsonObject bedTransfer;
    private Encounter() {}

    static void prepare(MinecraftServer server, ServerWorld end, ServerPlayerEntity player, JsonObject start) {
        if (end.getSeed() != start.get("seed").getAsLong()) throw new IllegalStateException("World seed mismatch");
        server.setDifficulty(Difficulty.NORMAL, true);
        end.getGameRules().get(GameRules.DO_MOB_SPAWNING).set(false, server);
        int x = start.get("x").getAsInt(), z = start.get("z").getAsInt();
        var spawnChunk = end.getChunk(x >> 4, z >> 4);
        int y = 1 + spawnChunk.sampleHeightmap(Heightmap.Type.MOTION_BLOCKING_NO_LEAVES, x & 15, z & 15);
        if (!end.getBlockState(new BlockPos(x, y - 1, z)).isOf(Blocks.END_STONE))
            throw new IllegalStateException("Expected end stone at " + x + "," + (y-1) + "," + z +
                    ", found " + end.getBlockState(new BlockPos(x, y-1, z)));
        player.changeGameMode(GameMode.SURVIVAL);
        player.teleport(end, x + 0.5, y, z + 0.5, start.get("yaw").getAsFloat(),
                start.has("pitch") ? start.get("pitch").getAsFloat() : 0);
        var inventory = player.getInventory();
        inventory.clear();
        for (int i = 0; i < HOTBAR.size(); i++) inventory.setStack(i, new ItemStack(HOTBAR.get(i), COUNTS[i]));
        for (int i = 9; i <= 11; i++) inventory.setStack(i, new ItemStack(Items.COBBLESTONE, 64));
        inventory.setStack(12, new ItemStack(Items.ARROW));
        int beds = start.has("beds") ? start.get("beds").getAsInt() : 4;
        if (beds < 1 || beds > 24) throw new IllegalArgumentException("Bed count exceeds inventory");
        for (int i = 1; i < beds; i++) inventory.setStack(12 + i, new ItemStack(Items.WHITE_BED));
        inventory.setStack(40, new ItemStack(Items.FLINT_AND_STEEL));
        var enchant = end.getRegistryManager().get(RegistryKeys.ENCHANTMENT);
        inventory.getStack(1).addEnchantment(enchant.getEntry(Enchantments.INFINITY).orElseThrow(), 1);
        inventory.getStack(1).addEnchantment(enchant.getEntry(Enchantments.UNBREAKING).orElseThrow(), 3);
        int index = 36;
        for (Item item : List.of(Items.DIAMOND_BOOTS, Items.DIAMOND_LEGGINGS, Items.DIAMOND_CHESTPLATE, Items.DIAMOND_HELMET)) {
            ItemStack armor = new ItemStack(item);
            armor.addEnchantment(enchant.getEntry(Enchantments.PROTECTION).orElseThrow(), 2);
            inventory.setStack(index++, armor);
        }
        inventory.selectedSlot = 0;
        player.clearStatusEffects();
        player.setHealth(player.getMaxHealth());
        player.setAbsorptionAmount(0);
        player.getHungerManager().setFoodLevel(20);
        player.getHungerManager().setSaturationLevel(5);
        player.getHungerManager().setExhaustion(0);
        inventory.markDirty();
        player.currentScreenHandler.sendContentUpdates();
    }

    static boolean bind(ServerWorld end, JsonObject start) throws Exception {
        if (end.getSeed() != start.get("seed").getAsLong()) throw new IllegalStateException("Unexpected seed");
        if (end.getGameRules().getBoolean(GameRules.DO_MOB_SPAWNING)) throw new IllegalStateException("Mob spawning enabled");
        var fight = end.getEnderDragonFight();
        if (fight == null || fight.getDragonUuid() == null || fight.toData().isRespawning() || fight.toData().dragonKilled()) return false;
        var dragons = new ArrayList<EnderDragonEntity>();
        var crystals = new HashMap<BlockPos, EndCrystalEntity>();
        for (Entity entity : end.iterateEntities()) {
            if (entity instanceof EndermanEntity) {
                if (Bridge.PREPARE) entity.discard();
                else throw new IllegalStateException("Enderman in template");
            } else if (entity instanceof EnderDragonEntity boss) dragons.add(boss);
            else if (entity instanceof EndCrystalEntity crystal) crystals.put(crystal.getBlockPos(), crystal);
            else if (entity instanceof AreaEffectCloudEntity || entity instanceof ProjectileEntity ||
                    entity instanceof ItemEntity || entity instanceof TntEntity) {
                if (Bridge.PREPARE) entity.discard();
                else throw new IllegalStateException("Residual encounter entity " + entity.getType());
            }
        }
        if (dragons.size() != 1 || crystals.size() != 10) return false;
        var boss = dragons.getFirst();
        if (!boss.getUuid().equals(fight.getDragonUuid()) || boss.getHealth() != 200 || Bridge.player.getHealth() != 20) return false;
        JsonArray pillars = new JsonArray();
        for (var spike : EndSpikeFeature.getSpikes(end)) {
            BlockPos center = new BlockPos(spike.getCenterX(), spike.getHeight() + 1, spike.getCenterZ());
            var crystal = crystals.get(center);
            if (crystal == null || crystal.isInvulnerable() || !end.getBlockState(center.down()).isOf(Blocks.BEDROCK)) return false;
            JsonObject pillar = new JsonObject();
            pillar.addProperty("slot", crystal.getUuidAsString());
            pillar.addProperty("x", center.getX()); pillar.addProperty("y", center.getY()); pillar.addProperty("z", center.getZ());
            pillar.addProperty("guarded", spike.isGuarded());
            int bars = 0;
            for (BlockPos pos : BlockPos.iterate(center.add(-2,-1,-2), center.add(2,4,2)))
                if (end.getBlockState(pos).isOf(Blocks.IRON_BARS)) bars++;
            if (spike.isGuarded() != (bars > 0)) return false;
            pillar.addProperty("bars", bars);
            pillars.add(pillar);
        }
        ((endfight.mixin.PlayerTimerAccessor)Bridge.player).endfight$setJoinInvulnerabilityTicks(0);
        Bridge.dragon = boss;
        crystals.values().forEach(c -> Bridge.slots.add(c.getUuidAsString()));
        Bridge.intact.addAll(Bridge.slots);
        arena = new JsonObject();
        arena.add("pillars", pillars);
        arena.addProperty("terrain_sha256", terrainDigest(end));
        arena.addProperty("seed", end.getSeed());
        arena.addProperty("dimension", end.getRegistryKey().getValue().toString());
        arena.addProperty("fight_dragon", fight.getDragonUuid().toString());
        return true;
    }

    private static String terrainDigest(ServerWorld world) throws NoSuchAlgorithmException {
        var digest = MessageDigest.getInstance("SHA-256");
        for (BlockPos p : BlockPos.iterate(-55,45,-55,55,105,55)) {
            int id = net.minecraft.block.Block.getRawIdFromState(world.getBlockState(p));
            digest.update((byte)(id >>> 24)); digest.update((byte)(id >>> 16));
            digest.update((byte)(id >>> 8)); digest.update((byte)id);
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    static void refillBed() {
        var inventory = Bridge.player.getInventory();
        if (!inventory.getStack(7).isEmpty()) return;
        for (int i = 9; i < 36; i++) {
            if (inventory.getStack(i).isOf(Items.WHITE_BED)) {
                int before = inventory.count(Items.WHITE_BED);
                inventory.setStack(7, inventory.removeStack(i));
                inventory.markDirty();
                Bridge.player.currentScreenHandler.sendContentUpdates();
                bedTransfer = new JsonObject();
                bedTransfer.addProperty("from", i); bedTransfer.addProperty("to", 7);
                bedTransfer.addProperty("before", before); bedTransfer.addProperty("after", inventory.count(Items.WHITE_BED));
                return;
            }
        }
    }

    private static JsonObject playerState(ServerPlayerEntity player) {
        var state = new JsonObject();
        state.addProperty("health", player.getHealth());
        state.addProperty("absorption", player.getAbsorptionAmount());
        state.addProperty("food", player.getHungerManager().getFoodLevel());
        state.addProperty("saturation", player.getHungerManager().getSaturationLevel());
        state.addProperty("selected_slot", player.getInventory().selectedSlot);
        state.addProperty("x", player.getX()); state.addProperty("y", player.getY()); state.addProperty("z", player.getZ());
        state.addProperty("yaw", player.getYaw()); state.addProperty("pitch", player.getPitch());
        var stacks = new JsonArray();
        for (int i = 0; i < player.getInventory().size(); i++) {
            var stack = player.getInventory().getStack(i);
            if (stack.isEmpty()) continue;
            var row = new JsonObject();
            row.addProperty("slot", i); row.addProperty("item", Registries.ITEM.getId(stack.getItem()).toString());
            row.addProperty("count", stack.getCount()); row.addProperty("damage", stack.getDamage());
            row.addProperty("max_damage", stack.getMaxDamage());
            if (stack.hasEnchantments()) {
                var levels = new JsonObject();
                for (var entry : stack.getEnchantments().getEnchantmentEntries())
                    levels.addProperty(entry.getKey().getIdAsString(), entry.getIntValue());
                row.add("enchantments", levels);
                row.addProperty("components", stack.encode(player.getRegistryManager()).toString());
            }
            stacks.add(row);
        }
        state.add("stacks", stacks);
        return state;
    }

    static JsonObject packet(MinecraftServer server, ServerWorld end, String kind, int tick) {
        var p = Bridge.player;
        var d = Bridge.dragon;
        if (d.isRemoved() && !d.isDead()) throw new IllegalStateException("Target disappeared");
        var packet = new JsonObject();
        packet.addProperty("kind", kind); packet.addProperty("tick", tick); packet.addProperty("episode", Bridge.episode);
        packet.addProperty("display_name", server.getSaveProperties().getLevelName());
        packet.addProperty("player_hp", p.getHealth()); packet.addProperty("dragon_hp", d.getHealth());
        packet.addProperty("dragon_uuid", d.getUuidAsString());
        ClientTarget.writeTo(packet);
        var head = d.head.getBoundingBox().getCenter();
        packet.add("dragon_head", Bridge.JSON.toJsonTree(List.of(head.x, head.y, head.z)));
        packet.addProperty("player_dead", p.isDead()); packet.addProperty("dragon_dead", d.isDead());
        packet.add("crystal_slots", Bridge.JSON.toJsonTree(Bridge.slots));
        packet.add("intact_slots", Bridge.JSON.toJsonTree(Bridge.intact));
        int endermen = 0;
        for (Entity entity : end.iterateEntities()) if (entity instanceof EndermanEntity && !entity.isRemoved()) endermen++;
        if (endermen > 0) throw new IllegalStateException("Unexpected Enderman");
        packet.addProperty("endermen", endermen);
        var player = playerState(p);
        packet.add("player", player);
        var phase = d.getPhaseManager().getCurrent();
        packet.addProperty("phase", phase.getType().toString());
        boolean cloud = !end.getEntitiesByClass(AreaEffectCloudEntity.class, p.getBoundingBox().expand(2),
                c -> c.getOwner() == d && !c.isWaiting()).isEmpty();
        boolean blast = !end.getEntitiesByClass(TntEntity.class, p.getBoundingBox().expand(8),
                t -> t.getFuse() <= 20 && t.squaredDistanceTo(p) <= 64).isEmpty();
        boolean breath = !end.getEntitiesByClass(net.minecraft.entity.projectile.DragonFireballEntity.class,
                p.getBoundingBox().expand(8), ball -> ball.getOwner() == d &&
                ball.getVelocity().dotProduct(p.getEyePos().subtract(ball.getPos())) > 0).isEmpty();
        boolean danger = cloud || blast || breath;
        boolean recovering = p.isUsingItem() && (p.getActiveItem().isOf(Items.COOKED_BEEF) || p.getActiveItem().isOf(Items.GOLDEN_APPLE));
        packet.addProperty("danger", danger); packet.addProperty("recovering", recovering);
        boolean bow = p.getInventory().count(Items.BOW) > 0 && p.getInventory().count(Items.ARROW) > 0;
        boolean sword = p.getInventory().count(Items.DIAMOND_SWORD) > 0;
        boolean meleeWindow = false, arrowWindow = false;
        var eye = p.getEyePos();
        for (var part : d.getBodyParts()) {
            var box = part.getBoundingBox();
            var point = new Vec3d(MathHelper.clamp(eye.x, box.minX, box.maxX), MathHelper.clamp(eye.y, box.minY, box.maxY),
                    MathHelper.clamp(eye.z, box.minZ, box.maxZ));
            double distance = eye.squaredDistanceTo(point);
            if (distance > 64 * 64 || end.raycast(new RaycastContext(eye, point, RaycastContext.ShapeType.COLLIDER,
                    RaycastContext.FluidHandling.NONE, p)).getType() != net.minecraft.util.hit.HitResult.Type.MISS) continue;
            meleeWindow |= sword && distance <= Math.pow(p.getEntityInteractionRange(), 2);
            arrowWindow |= bow && !phase.isSittingOrHovering();
        }
        boolean vulnerable = d.isAlive() && !d.isInvulnerable() &&
                phase.getType() != net.minecraft.entity.boss.dragon.phase.PhaseType.DYING;
        packet.addProperty("melee_window", meleeWindow); packet.addProperty("arrow_window", arrowWindow);
        packet.addProperty("blast_danger", blast); packet.addProperty("breath_danger", cloud || breath);
        packet.addProperty("eligible", !danger && !recovering && vulnerable && (meleeWindow || arrowWindow));
        packet.addProperty("abandon", p.getWorld() != end);
        if (bedTransfer != null) { packet.add("bed_transfer", bedTransfer); bedTransfer = null; }
        if (!kind.equals("tick")) {
            var fingerprint = arena.deepCopy();
            fingerprint.add("player", player.deepCopy());
            fingerprint.addProperty("world_time", end.getTime()); fingerprint.addProperty("day_time", end.getTimeOfDay());
            fingerprint.addProperty("dragon_hurt_time", d.hurtTime); fingerprint.addProperty("player_hurt_time", p.hurtTime);
            fingerprint.addProperty("phase", phase.getType().toString());
            fingerprint.addProperty("dragon_x", d.getX()); fingerprint.addProperty("dragon_y", d.getY());
            fingerprint.addProperty("dragon_z", d.getZ()); fingerprint.addProperty("dragon_hp", d.getHealth());
            packet.add("fingerprint", fingerprint);
        }
        return packet;
    }

    static void snapshot(MinecraftServer server) throws IOException {
        Path live = server.getSavePath(WorldSavePath.ROOT).toRealPath();
        Path target = Path.of(System.getenv("ENDFIGHT_SNAPSHOT")).toAbsolutePath().normalize();
        Path parent = target.getParent().toRealPath();
        if (parent.startsWith(live) || Files.exists(target)) throw new IOException("Snapshot requires an unused external path");
        if (!server.saveAll(false, true, true)) throw new IOException("Server did not save");
        Path staging = Files.createTempDirectory(parent, ".endfight-template-");
        try (var paths = Files.walk(live)) {
            for (Path source : paths.toList()) {
                if (source.equals(live) || source.getFileName().toString().equals("session.lock")) continue;
                if (Files.isSymbolicLink(source)) throw new IOException("Unexpected symlink in world");
                Path dest = staging.resolve(live.relativize(source));
                if (Files.isDirectory(source)) Files.createDirectory(dest);
                else Files.copy(source, dest);
            }
        }
        if (!Files.isRegularFile(staging.resolve("level.dat")) || !Files.isDirectory(staging.resolve("DIM1/region")))
            throw new IOException("Incomplete End save");
        Files.move(staging, target, StandardCopyOption.ATOMIC_MOVE);
    }
}
