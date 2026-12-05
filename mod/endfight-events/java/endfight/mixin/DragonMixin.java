package endfight.mixin;

import endfight.Bridge;
import net.minecraft.entity.boss.dragon.EnderDragonEntity;
import net.minecraft.entity.boss.dragon.EnderDragonPart;
import net.minecraft.entity.damage.DamageSource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.*;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(EnderDragonEntity.class)
abstract class DragonMixin {
    @Inject(method="damagePart", at=@At("HEAD"))
    private void begin(EnderDragonPart part, DamageSource source, float amount, CallbackInfoReturnable<Boolean> result) {
        Bridge.beginDragon((EnderDragonEntity)(Object)this, source);
    }
    @Inject(method="damagePart", at=@At("RETURN"))
    private void end(EnderDragonPart part, DamageSource source, float amount, CallbackInfoReturnable<Boolean> result) {
        Bridge.endDragon((EnderDragonEntity)(Object)this);
    }
}
