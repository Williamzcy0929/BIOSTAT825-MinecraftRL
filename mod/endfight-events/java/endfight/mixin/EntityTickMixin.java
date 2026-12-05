package endfight.mixin;

import endfight.Bridge;
import net.minecraft.entity.Entity;
import net.minecraft.server.world.ServerWorld;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.*;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(ServerWorld.class)
abstract class EntityTickMixin {
    @Inject(method="tickTime", at=@At("HEAD"), cancellable=true)
    private void holdClock(CallbackInfo info) {
        if (Bridge.holdWorldClock()) info.cancel();
    }
    @Inject(method="spawnEntity", at=@At("HEAD"))
    private void spawning(Entity entity, org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable<Boolean> result) {
        Bridge.spawned(entity);
    }
    @Inject(method="tickEntity", at=@At("HEAD"), cancellable=true)
    private void beforeEntity(Entity entity, CallbackInfo info) {
        if (Bridge.holdEntity(entity)) info.cancel();
    }
}
