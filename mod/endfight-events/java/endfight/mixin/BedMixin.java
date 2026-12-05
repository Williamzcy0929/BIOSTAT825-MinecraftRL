package endfight.mixin;

import endfight.Bridge;
import net.minecraft.block.*;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.util.ActionResult;
import net.minecraft.util.hit.BlockHitResult;
import net.minecraft.util.math.BlockPos;
import net.minecraft.world.World;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.*;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(BedBlock.class)
abstract class BedMixin {
    @Inject(method="onUse", at=@At("HEAD"))
    private void begin(BlockState state, World world, BlockPos pos, PlayerEntity user,
                       BlockHitResult hit, CallbackInfoReturnable<ActionResult> result) {
        Bridge.bed(user, true);
    }
    @Inject(method="onUse", at=@At("RETURN"))
    private void end(BlockState state, World world, BlockPos pos, PlayerEntity user,
                     BlockHitResult hit, CallbackInfoReturnable<ActionResult> result) {
        Bridge.bed(user, false);
    }
}
