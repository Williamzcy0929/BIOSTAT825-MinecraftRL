package endfight;

import endfight.mixin.ClientFramebuffer;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import net.minecraft.client.MinecraftClient;
import net.minecraft.client.gl.SimpleFramebuffer;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL30;

/** Optional second view of a synchronized tick, after CraftGround has copied its RGB. */
public final class Presentation {
    private static final int WIDTH = 1920, HEIGHT = 1080;
    private static final String PATH = System.getenv("ENDFIGHT_PRESENTATION");
    private static SimpleFramebuffer view;
    private static ByteBuffer pixels;
    private static FileChannel file;

    public static void capture(MinecraftClient client) throws IOException {
        if (PATH == null || Bridge.episode == null) return;
        var window = client.getWindow();
        var original = client.getFramebuffer();
        var target = client.crosshairTarget;
        var entity = client.targetedEntity;
        int width = window.getFramebufferWidth(), height = window.getFramebufferHeight();
        double scale = window.getScaleFactor();
        if (view == null) {
            view = new SimpleFramebuffer(WIDTH, HEIGHT, true, MinecraftClient.IS_SYSTEM_MAC);
            pixels = ByteBuffer.allocateDirect(WIDTH * HEIGHT * 3);
            file = FileChannel.open(Path.of(PATH), StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
        }
        var swap = (ClientFramebuffer) client;
        try {
            swap.endfightSetFramebuffer(view);
            window.setFramebufferWidth(WIDTH);
            window.setFramebufferHeight(HEIGHT);
            // A two-pixel GUI scale keeps the complete hotbar and boss bar legible.
            window.setScaleFactor(2.0);
            view.clear(MinecraftClient.IS_SYSTEM_MAC);
            view.beginWrite(true);
            client.gameRenderer.render(client.getRenderTickCounter(), true);
            GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, view.fbo);
            GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, 1);
            pixels.clear();
            GL11.glReadPixels(0, 0, WIDTH, HEIGHT, GL11.GL_RGB, GL11.GL_UNSIGNED_BYTE, pixels);
            file.position(0);
            var header = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(Bridge.presentationTick()).flip();
            while (header.hasRemaining()) file.write(header);
            while (pixels.hasRemaining()) file.write(pixels);
        } finally {
            swap.endfightSetFramebuffer(original);
            window.setFramebufferWidth(width);
            window.setFramebufferHeight(height);
            window.setScaleFactor(scale);
            client.crosshairTarget = target;
            client.targetedEntity = entity;
            original.beginWrite(true);
        }
    }

    private Presentation() {}
}
