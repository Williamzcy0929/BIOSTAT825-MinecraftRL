package endfight.mixin;

import endfight.Bridge;
import net.minecraft.entity.decoration.EndCrystalEntity;
import net.minecraft.entity.damage.DamageSource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.*;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(EndCrystalEntity.class)
abstract class CrystalMixin {
    @Inject(method="damage", at=@At("HEAD"))
    private void begin(DamageSource source, float amount, CallbackInfoReturnable<Boolean> result) {
        Bridge.beginCrystal((EndCrystalEntity)(Object)this, source);
    }
    @Inject(method="damage", at=@At(value="INVOKE", target="Lnet/minecraft/entity/decoration/EndCrystalEntity;remove(Lnet/minecraft/entity/Entity$RemovalReason;)V", shift=At.Shift.AFTER))
    private void removed(DamageSource source, float amount, CallbackInfoReturnable<Boolean> result) {
        Bridge.crystalRemoved((EndCrystalEntity)(Object)this);
    }
    @Inject(method="damage", at=@At("RETURN"))
    private void end(DamageSource source, float amount, CallbackInfoReturnable<Boolean> result) {
        Bridge.endCrystal((EndCrystalEntity)(Object)this);
    }
}
