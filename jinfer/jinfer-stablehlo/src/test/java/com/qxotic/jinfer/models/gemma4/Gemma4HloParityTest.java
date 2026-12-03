package com.qxotic.jinfer.models.gemma4;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4HloExporter;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.util.HashSet;
import java.util.Set;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Gemma 4 text export ({@link Gemma4HloExporter}) against the Java {@code Gemma4}, on two tiny
 * configurations of 6 layers (sliding / full alternating, sliding heads of 8, full heads of 16,
 * window 4, logit soft-cap, the last 2 layers sharing the KV of layers 2 and 3):
 *
 * <ul>
 *   <li>{@code dense}: E2B-like, per-layer inputs (PLE), layer 1 without {@code attn_v} (V from the
 *       raw K), {@code layer_output_scale} on layers 0 and 4, per-layer FFN widths;
 *   <li>{@code moe}: 26B-A4B-like, a shared GeGLU FFN plus 4 routed experts (top 2, per-expert down
 *       scale), frequency factors on the full layers' RoPE.
 * </ul>
 *
 * Prompts long enough for the windows to slide and for a chunk (8 rows) to wrap a ring of 4.
 */
class Gemma4HloParityTest {

    private static final int CONTEXT = 32;
    private static final int[][] CALLS = {
        {3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5, 8, 9}, {7}, {9}, {2, 7, 1, 8, 2, 8, 1, 8}, {3}, {1}
    };

    private static final double ATOL = 5e-4;

    private static final boolean[] SWA = {true, false, true, false, true, false};

    static Gemma4.Configuration config(boolean moe) {
        return new Gemma4.Configuration(
                32, // embeddingLength
                moe ? new int[] {32, 32, 32, 32, 32, 32} : new int[] {32, 64, 32, 64, 32, 32},
                6, // layers
                4, // heads
                new int[] {2, 1, 2, 1, 2, 1}, // KV heads: kvDim 16 on every layer
                32, // vocabulary
                64, // maxContextLength
                1e-6f,
                1_000_000f, // full RoPE theta
                10_000f, // sliding RoPE theta
                16, // headSizeFull
                8, // headSizeSwa
                4, // slidingWindow
                30f, // logit soft-cap
                SWA,
                4, // ownKvLayers
                moe ? 0 : 8, // embeddingLengthPerLayer
                moe ? 4 : 0, // experts
                moe ? 2 : 0, // used
                moe ? 16 : 0); // expert FF
    }

    /** The checkpoint's tensor names: the default slots, with the variant's optional ones. */
    static Set<String> tensors(Gemma4.Configuration c, boolean moe) {
        Set<String> names = new HashSet<>();
        for (Slot s :
                Gemma4HloExporter.export(c, new Gemma4HloExporter.Options(CONTEXT, 1))
                        .manifest()
                        .weights()) {
            names.add(s.name());
        }
        if (!moe) {
            names.remove("blk.1.attn_v.weight");
            names.add("blk.0.layer_output_scale.weight");
            names.add("blk.4.layer_output_scale.weight");
        }
        return names;
    }

    /**
     * With jinfer's rational tanh in GELU and the soft-cap ({@code Options.withRationalTanh}) the
     * program computes the Java model's function: the remaining gap is accumulation order.
     */
    @Test
    void interpreterRationalTanh() {
        check(false, false, Moe.Impl.AUTO, false, true, 1e-4, InterpreterHloRunner::new);
        check(false, false, Moe.Impl.AUTO, true, true, 1e-4, InterpreterHloRunner::new);
        check(true, false, Moe.Impl.AUTO, false, true, 1e-4, InterpreterHloRunner::new);
    }

    @Test
    void interpreterDense() {
        check(false, false, Moe.Impl.AUTO, false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterMoe() {
        check(true, false, Moe.Impl.AUTO, false, InterpreterHloRunner::new);
    }

    @Test
    void interpreterMoeGatherAndDense() {
        check(true, false, Moe.Impl.GATHER, false, InterpreterHloRunner::new);
        check(true, false, Moe.Impl.DENSE, false, InterpreterHloRunner::new);
    }

    /** Linear caches on the sliding layers too: same logits, the full layers' caches compared. */
    @Test
    void interpreterLinearCaches() {
        check(false, false, Moe.Impl.AUTO, true, InterpreterHloRunner::new);
    }

    @Test
    void interpreterRawQ8Tied() {
        check(false, true, Moe.Impl.AUTO, false, InterpreterHloRunner::new);
        check(true, true, Moe.Impl.AUTO, false, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        Function<ExportedModel, HloRunner> open =
                m -> new XlaHloRunner(m, XlaPlugin.load(config), null);
        check(false, false, Moe.Impl.AUTO, false, open);
        check(true, true, Moe.Impl.AUTO, false, open);
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        Function<ExportedModel, HloRunner> open = m -> new IreeHloRunner(m, config);
        check(false, false, Moe.Impl.AUTO, false, open);
        check(true, true, Moe.Impl.AUTO, false, open);
    }

    @Test
    void checkpointsMoveBothWays() {
        for (boolean moe : new boolean[] {false, true}) {
            Gemma4.Configuration c = config(moe);
            try (Arena arena = Arena.ofShared()) {
                Fixture f =
                        fixture(c, moe, false, new Gemma4HloExporter.Options(CONTEXT, 8, 1), arena);
                LlmParity.checkpointsMoveBothWays(
                        "gemma4 " + (moe ? "moe" : "dense"),
                        f.model(),
                        f.exported(),
                        f.ckpt().tensors(),
                        Gemma4HloExporter.checkpoints(c),
                        new int[] {3, 1, 4, 1, 5, 9, 2},
                        new int[] {6, 5, 3, 5, 8},
                        5e-4);
            }
        }
    }

    record Fixture(Gemma4 model, ExportedModel exported, LlmParity.Checkpoint ckpt) {}

    static Fixture fixture(
            Gemma4.Configuration c,
            boolean moe,
            boolean rawQ8Tied,
            Gemma4HloExporter.Options options,
            Arena arena) {
        Set<String> names = tensors(c, moe);
        options = options.withTensors(names);
        LlmParity.Checkpoint ckpt =
                LlmParity.checkpoint(
                        Gemma4HloExporter.export(c, options).manifest().weights(),
                        rawQ8Tied,
                        rawQ8Tied,
                        arena);
        var tensors = ckpt.tensors();
        // Gemma attends with scale 1 on RMS-normed Q and K: with random norm weights near 1 the
        // scores are O(headSize) and the softmax is so sharp that one f16 rounding flip in a
        // cache row (from a 1e-6 f32 difference) moves the logits by up to 2e-3. Q norms × 0.25
        // keep the scores O(1), as trained checkpoints do.
        var memory = MemoryAllocators.ofArena(arena);
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String name = "blk." + l + ".attn_q_norm.weight";
            float[] v = Views.toFloatArray(tensors.get(name), name);
            for (int i = 0; i < v.length; i++) {
                v[i] *= 0.25f;
            }
            tensors.put(name, Views.fromFloatArray(memory, v));
        }
        if (moe) {
            // frequency factors on the full layers (some lanes slowed down, as long-context
            // checkpoints ship them)
            float[] factors = new float[c.headSizeFull() / 2];
            for (int j = 0; j < factors.length; j++) {
                factors[j] = j < factors.length / 2 ? 1f : 1f + j;
            }
            tensors.put("rope_freqs.weight", Views.fromFloatArray(memory, factors));
        }
        Gemma4.Weights weights = Gemma4.loadWeights(tensors, c);
        if (moe) {
            options = options.withRope(weights.ropeFull());
        }
        ExportedModel exported = Gemma4HloExporter.export(c, options.withFormats(ckpt.formats()));
        return new Fixture(new Gemma4(c, null, weights), exported, ckpt);
    }

    private static void check(
            boolean moe,
            boolean rawQ8Tied,
            Moe.Impl impl,
            boolean linearCaches,
            Function<ExportedModel, HloRunner> open) {
        check(moe, rawQ8Tied, impl, linearCaches, false, ATOL, open);
    }

    private static void check(
            boolean moe,
            boolean rawQ8Tied,
            Moe.Impl impl,
            boolean linearCaches,
            boolean rationalTanh,
            double atol,
            Function<ExportedModel, HloRunner> open) {
        Gemma4.Configuration c = config(moe);
        Gemma4HloExporter.Options options =
                new Gemma4HloExporter.Options(CONTEXT, 8, 1).withMoe(impl);
        if (linearCaches) {
            options = options.withLinearCaches();
        }
        if (rationalTanh) {
            options = options.withRationalTanh();
        }
        try (Arena arena = Arena.ofShared()) {
            Fixture f = fixture(c, moe, rawQ8Tied, options, arena);
            LlmParity.run(
                    "gemma4 "
                            + (moe ? "moe " + impl : "dense")
                            + (linearCaches ? " (linear caches)" : "")
                            + (rawQ8Tied ? " (raw Q8_0, tied)" : "")
                            + (rationalTanh ? " (rational tanh)" : ""),
                    f.model(),
                    f.exported(),
                    f.ckpt().tensors(),
                    open,
                    CALLS,
                    atol,
                    (state, runner) ->
                            LlmParity.compareKvCaches(
                                    state.keyCache, state.valueCache, runner, linearCaches));
        }
    }
}
