package com.qxotic.jinfer.models.lfm3;

import static com.qxotic.jinfer.stablehlo.testing.LlmParity.MediaStep.rows;
import static com.qxotic.jinfer.stablehlo.testing.LlmParity.MediaStep.rowsInChunks;
import static com.qxotic.jinfer.stablehlo.testing.LlmParity.MediaStep.text;
import static com.qxotic.jinfer.stablehlo.testing.LlmParity.gaussianRows;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.stablehlo.models.lfm3.Lfm3HloExporter;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import com.qxotic.toknroll.Tokenizer;
import java.lang.foreign.Arena;
import java.lang.reflect.Constructor;
import java.lang.reflect.Method;
import java.util.List;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Media rows in an LFM3 program ({@link Lfm3HloExporter.Options#withMedia}): {@code embed_N}
 * entries read the towers' rows in place of token embeddings, causally (the Java model refuses
 * bidirectional blocks, so the program takes no {@code block} flag and the runner may split a
 * block). Against the Java model on {@link Lfm3HloParityTest}'s configuration with post-norms and
 * FFN scales (sliding layers with a window of 4 on rings, partial RoPE on the full layers): logits,
 * caches and conv states after every batch.
 */
class Lfm3HloMediaTest {

    private static final int CONTEXT = 40;

    @Test
    void interpreter() {
        check(InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(m -> new IreeHloRunner(m, config));
    }

    private static void check(
            Function<com.qxotic.jinfer.stablehlo.program.ExportedModel, HloRunner> open) {
        Lfm3.Configuration c = Lfm3HloParityTest.config();
        int dim = c.embeddingLength();
        Lfm3HloExporter.Options options =
                new Lfm3HloExporter.Options(CONTEXT, 8, 1)
                        .withTensors(Lfm3HloParityTest.tensors(c, true))
                        .withMedia(8, 4);
        try (Arena arena = Arena.ofShared()) {
            Lfm3HloParityTest.Model m = Lfm3HloParityTest.model(c, options, false, arena);
            try (HloRunner r = new InterpreterHloRunner(m.exported())) {
                assertEquals(false, r.embedBlocks(), "LFM3 reads media causally: no block flag");
            }
            Random random = new Random(42);
            List<LlmParity.MediaStep> steps =
                    List.of(
                            text(3, 1, 4, 1, 5),
                            rows(gaussianRows(random, 7, dim), 7, false),
                            text(9, 2, 6),
                            rowsInChunks(gaussianRows(random, 9, dim), 9, 8, 1),
                            text(11),
                            text(6),
                            rows(gaussianRows(random, 3, dim), 3, false),
                            text(4));
            LlmParity.runMedia(
                    "lfm3 media",
                    withVision(c, m),
                    m.exported(),
                    m.tensors(),
                    open,
                    steps,
                    5e-4,
                    (state, runner) -> Lfm3HloParityTest.compareState(c, state, runner, false));
        }
    }

    /**
     * {@link Lfm3HloParityTest#newModel} with a stand-in vision tower: the Java model refuses
     * embedding rows without an encoder and never calls it for them.
     */
    private static Lfm3 withVision(Lfm3.Configuration c, Lfm3HloParityTest.Model m) {
        try {
            Method scales =
                    Lfm3.class.getDeclaredMethod("ffnScales", java.util.Map.class, int.class);
            scales.setAccessible(true);
            Constructor<Lfm3> ctor =
                    Lfm3.class.getDeclaredConstructor(
                            Lfm3.Configuration.class,
                            Tokenizer.class,
                            Lfm3.Weights.class,
                            float[][].class,
                            Lfm3Vision.class,
                            Lfm3Audio.class,
                            Lfm3Speech.class);
            ctor.setAccessible(true);
            return ctor.newInstance(
                    c,
                    null,
                    m.model().weights(),
                    scales.invoke(null, m.tensors(), c.numberOfLayers()),
                    LlmParity.unconstructed(Lfm3Vision.class),
                    null,
                    null);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }
}
