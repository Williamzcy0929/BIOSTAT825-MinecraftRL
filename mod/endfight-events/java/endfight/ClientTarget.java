package endfight;

import com.google.gson.JsonObject;
import java.util.List;
import net.minecraft.client.MinecraftClient;
import net.minecraft.entity.boss.dragon.EnderDragonEntity;
import net.minecraft.registry.Registries;
import net.minecraft.util.hit.*;
import net.minecraft.util.math.Vec3d;

/** Capture rendered crosshair state on the client thread before releasing the server. */
public final class ClientTarget {
    private static volatile JsonObject current = new JsonObject();
    private ClientTarget() {}

    public static void capture(MinecraftClient client) {
        if (client.player == null || client.world == null) return;
        var data = new JsonObject();
        var hit = client.crosshairTarget;
        data.addProperty("crosshair", hit == null ? "none" : hit.getType().name());
        data.addProperty("target_block", "");
        data.addProperty("target_entity", "");
        if (hit != null) addPosition(data, "target_pos", hit.getPos());
        if (hit instanceof BlockHitResult block && hit.getType() == HitResult.Type.BLOCK) {
            var state = client.world.getBlockState(block.getBlockPos());
            data.addProperty("target_block", Registries.BLOCK.getId(state.getBlock()).toString());
        }
        if (hit instanceof EntityHitResult entity) {
            data.addProperty("target_entity", entity.getEntity().getClass().getSimpleName());
            data.addProperty("target_entity_id", entity.getEntity().getId());
        }
        addPosition(data, "client_eye", client.player.getEyePos());
        data.addProperty("client_yaw", client.player.getYaw());
        data.addProperty("client_pitch", client.player.getPitch());
        var serverDragon = Bridge.dragon;
        if (serverDragon != null && client.world.getEntityById(serverDragon.getId()) instanceof EnderDragonEntity dragon)
            addPosition(data, "client_dragon_head", dragon.head.getBoundingBox().getCenter());
        current = data;
    }

    private static void addPosition(JsonObject data, String key, Vec3d pos) {
        data.add(key, Bridge.JSON.toJsonTree(List.of(pos.x, pos.y, pos.z)));
    }
    public static void writeTo(JsonObject packet) {
        current.entrySet().forEach(e -> packet.add(e.getKey(), e.getValue()));
    }
}
