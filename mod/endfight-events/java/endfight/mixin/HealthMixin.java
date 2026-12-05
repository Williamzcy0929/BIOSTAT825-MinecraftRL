package endfight.mixin;

import endfight.Bridge;
import net.minecraft.entity.LivingEntity;
import net.minecraft.entity.damage.DamageSource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(LivingEntity.class)
abstract class HealthMixin {
    @Unique private float endfight$before;

    @Inject(method = "damage", at = @At("HEAD"))
    private void beginDamage(DamageSource source, float amount, CallbackInfoReturnable<Boolean> result) {
        Bridge.beginDamage((LivingEntity)(Object)this, source);
    }

    @Inject(method = "damage", at = @At("RETURN"))
    private void endDamage(DamageSource source, float amount, CallbackInfoReturnable<Boolean> result) {
        Bridge.endDamage((LivingEntity)(Object)this);
    }

    @Inject(method = "setHealth", at = @At("HEAD"))
    private void beforeHealth(float requested, CallbackInfo ci) {
        LivingEntity self = (LivingEntity)(Object)this;
        if (Bridge.tracked(self)) endfight$before = self.getHealth();
    }

    @Inject(method = "setHealth", at = @At("RETURN"))
    private void afterHealth(float requested, CallbackInfo ci) {
        Bridge.health((LivingEntity)(Object)this, endfight$before);
    }
}
