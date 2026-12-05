package endfight.mixin;

import net.minecraft.server.network.ServerPlayerEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(ServerPlayerEntity.class)
public interface PlayerTimerAccessor {
    @Accessor("joinInvulnerabilityTicks")
    void endfight$setJoinInvulnerabilityTicks(int ticks);
}
