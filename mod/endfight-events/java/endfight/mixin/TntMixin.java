package endfight.mixin;

import endfight.Bridge;
import net.minecraft.entity.TntEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.*;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(TntEntity.class)
abstract class TntMixin {
    @Inject(method="explode", at=@At("HEAD"))
    private void beforeExplosion(CallbackInfo info) { Bridge.explodeTnt((TntEntity)(Object)this, true); }
    @Inject(method="explode", at=@At("RETURN"))
    private void afterExplosion(CallbackInfo info) { Bridge.explodeTnt((TntEntity)(Object)this, false); }
}
