package com.qxotic.jinfer.models.lfm2;

import static com.qxotic.jinfer.stablehlo.testing.LlmParity.MediaStep.rows;
import static com.qxotic.jinfer.stablehlo.testing.LlmParity.MediaStep.rowsInChunks;
import static com.qxotic.jinfer.stablehlo.testing.LlmParity.MediaStep.text;
import static com.qxotic.jinfer.stablehlo.testing.LlmParity.gaussianRows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.stablehlo.models.lfm2.Lfm2HloExporter;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import com.qxotic.toknroll.Tokenizer;
import java.lang.foreign.Arena;
import java.lang.reflect.Constructor;
import java.util.List;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Media rows in an LFM2 program ({@link Lfm2HloExporter.Options#withMedia}): {@code embed_N}
 * entries read the vision tower's rows as {@code Lfm2.forwardEmbeddings} does, an image block
 * ({@code bidirectional}) as one group (every row sees the whole block, the cache causally; the
 * conv layers stay causal), a causal block possibly split. Against the Java model on {@link
 * Lfm2HloParityTest}'s dense and MoE (sigmoid, bias, soft-cap) variants: logits, KV caches and conv
 * states after every batch.
 */
class Lfm2HloMediaTest {

    private static final int CONTEXT = 40;

    @Test
    void interpreter() {
        check(Lfm2HloParityTest.DENSE, InterpreterHloRunner::new);
        check(Lfm2HloParityTest.MOE_SIGMOID_BIAS, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(
                Lfm2HloParityTest.MOE_SIGMOID_BIAS,
                m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(Lfm2HloParityTest.DENSE, m -> new IreeHloRunner(m, config));
    }

    private static void check(
            Lfm2HloParityTest.Variant v, Function<ExportedModel, HloRunner> open) {
        Lfm2.Configuration c = Lfm2HloParityTest.config(v);
        int dim = c.embeddingLength();
        Lfm2HloExporter.Options options =
                new Lfm2HloExporter.Options(CONTEXT, 8, 1)
                        .withMoe(Moe.Impl.AUTO)
                        .withTensors(Lfm2HloParityTest.tensors(c, v))
                        .withMedia(8, 4);
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt =
                    LlmParity.checkpoint(
                            Lfm2HloExporter.export(c, options).manifest().weights(),
                            false,
                            false,
                            arena);
            ExportedModel exported = Lfm2HloExporter.export(c, options.withFormats(ckpt.formats()));
            Lfm2 model = withVision(c, Lfm2.loadWeights(ckpt.tensors(), c));
            Random random = new Random(42);
            float[] image = gaussianRows(random, 7, dim);
            List<LlmParity.MediaStep> steps =
                    List.of(
                            text(3, 1, 4, 1, 5),
                            rows(image, 7, true),
                            text(9, 2, 6),
                            rowsInChunks(gaussianRows(random, 9, dim), 9, 8, 1),
                            text(11),
                            text(6),
                            rows(gaussianRows(random, 6, dim), 6, true),
                            text(4));
            String label = "lfm2 media " + v;
            LlmParity.runMedia(
                    label,
                    model,
                    exported,
                    ckpt.tensors(),
                    open,
                    steps,
                    5e-4,
                    (state, runner) -> Lfm2HloParityTest.compareState(c, state, runner));

            // the same image read causally differs: the flag reaches the attention mask
            try (HloRunner runner = open.apply(exported)) {
                runner.bindWeights(GgufWeights.of(ckpt.tensors(), GgufWeights.TIED_OUTPUT));
                int[] prompt = {3, 1, 4, 1, 5};
                runner.forward(prompt);
                float[] group = runner.embed(image, 7, null, 7, true);
                runner.resumeAt(0);
                runner.forward(prompt);
                double gap = Hlo.maxAbsErr(group, runner.embed(image, 7, null, 7, false));
                System.out.printf("%s: causal image moves by %.2e%n", label, gap);
                assertTrue(gap > 1e-2, label + ": the image read causally, gap " + gap);
            }
        }
    }

    /**
     * {@code Lfm2}'s private constructor with a stand-in vision tower: the Java model refuses
     * embedding rows without one and never calls it for them.
     */
    static Lfm2 withVision(Lfm2.Configuration c, Lfm2.Weights weights) {
        try {
            Constructor<Lfm2> ctor =
                    Lfm2.class.getDeclaredConstructor(
                            Lfm2.Configuration.class,
                            Tokenizer.class,
                            Lfm2.Weights.class,
                            Lfm2Vision.class);
            ctor.setAccessible(true);
            return ctor.newInstance(c, null, weights, LlmParity.unconstructed(Lfm2Vision.class));
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }
}
