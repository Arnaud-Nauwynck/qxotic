package com.qxotic.jinfer.models.qwen4exp;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter;
import com.qxotic.jinfer.stablehlo.nn.Moe;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;

/**
 * A tiny random Qwen4 ({@code qwen4exp}: 8 layers, Gated DeltaNet and QSA full attention, 4
 * hyper-connection streams, MoE, the PLE layer) run by the Java model and by its StableHLO export
 * on the interpreter, from the same weights: logits after every call, then every state slot (KV
 * caches, conv / recurrent states, PLE history and n-gram window); merged and separate projections;
 * checkpoints moved both ways with the model's own codec.
 *
 * <p>The n-gram hash multipliers are 64-bit odd constants so the products wrap and the mixed values
 * reach 2^63; the calls contain the PLE EOS (59), which cuts the n-gram window. In the model's
 * package (test sources only) for its package-private API; {@code jinfer-qwen4exp} itself is
 * unchanged.
 */
class Qwen4ExpHloParityTest {

    /** Below the tiny model's dense prefix (top_k 16 + pool 4 − 1 = 19 positions). */
    private static final int CONTEXT = 16;

    private static final String P = "qwen4exp.";

    /** Prefill, steps, a padded bucket (3 of 8 rows) with the EOS, more steps across batches. */
    private static final int[][] CALLS = {{3, 1, 4, 1, 5}, {9}, {26}, {59, 2, 6}, {5}, {3}, {7}};

    /** {@code Qwen4ExpConfigurationTest.metadata()}, with 64-bit hash multipliers. */
    static Builder metadata() {
        return Builder.newBuilder()
                .putString("general.architecture", "qwen4exp")
                .putInteger(P + "context_length", 128)
                .putInteger(P + "embedding_length", 16)
                .putInteger(P + "block_count", 8)
                .putInteger(P + "attention.head_count", 2)
                .putInteger(P + "attention.head_count_kv", 1)
                .putInteger(P + "attention.key_length", 8)
                .putInteger(P + "attention.value_length", 8)
                .putFloat(P + "attention.layer_norm_rms_epsilon", 1e-6f)
                .putInteger(P + "rope.dimension_count", 8)
                .putArrayOfInteger(P + "rope.dimension_sections", new int[] {2, 1, 1, 0})
                .putFloat(P + "rope.freq_base", 10_000_000f)
                .putArrayOfBoolean(
                        P + "attention.recurrent_layers",
                        new boolean[] {true, true, true, false, true, true, true, false})
                .putInteger(P + "ssm.conv_kernel", 4)
                .putInteger(P + "ssm.state_size", 4)
                .putInteger(P + "ssm.group_count", 2)
                .putInteger(P + "ssm.time_step_rank", 2)
                .putInteger(P + "ssm.inner_size", 8)
                .putInteger(P + "hyper_connection.count", 4)
                .putInteger(P + "hyper_connection.low_rank", 6)
                .putInteger(P + "attention.indexer.head_count", 2)
                .putInteger(P + "attention.indexer.key_length", 8)
                .putInteger(P + "attention.indexer.top_k", 16)
                .putArrayOfInteger(
                        P + "attention.compress_ratios", new int[] {0, 0, 0, 4, 0, 0, 0, 4})
                .putArrayOfInteger(P + "ple.layers", new int[] {1})
                .putInteger(P + "ple.ngram_size", 3)
                .putInteger(P + "ple.heads_per_ngram", 2)
                .putInteger(P + "ple.conv_kernel", 3)
                .putInteger(P + "ple.eos_token_id", 59)
                .putInteger(P + "ple.image_token_id", 60)
                .putInteger(P + "embedding_length_per_layer_input", 4)
                .putArrayOfLong(
                        P + "ple.layer_multipliers",
                        new long[] {0x9E3779B97F4A7C15L, 0xC2B2AE3D27D4EB4FL, 0x165667B19E3779F9L})
                .putArrayOfLong(P + "ple.head_offsets", new long[] {0, 11, 24, 41})
                .putArrayOfLong(P + "ple.head_vocab_sizes", new long[] {11, 13, 17, 19})
                .putInteger(P + "expert_count", 8)
                .putInteger(P + "expert_used_count", 2)
                .putInteger(P + "expert_feed_forward_length", 12)
                .putInteger(P + "expert_shared_feed_forward_length", 12);
    }

    static Qwen4Exp.Configuration config() {
        return Qwen4Exp.readConfiguration(metadata().build(), 64);
    }

    /**
     * {@link #config()} with 8 indexer heads: a pool scores 0 only when all 8 heads do, so tied
     * scores at the cut are rare (with 2 heads a quarter of the pools score 0).
     */
    static Qwen4Exp.Configuration qsaConfig() {
        return Qwen4Exp.readConfiguration(
                metadata().putInteger(P + "attention.indexer.head_count", 8).build(), 64);
    }

    /** Merged projections ({@code *_down_inject}, {@code attn_qkv_gate}, ...) or separate ones. */
    enum Variant {
        MERGED,
        SEPARATE,
        /** Merged, with {@code per_layer_token_embd.scale}. */
        MERGED_SCALED
    }

    /** The GGUF tensor names of {@code v}. */
    static Set<String> tensors(Qwen4Exp.Configuration c, Variant v) {
        if (v == Variant.SEPARATE) {
            return Set.of("none"); // no merged name present: every projection separate
        }
        Set<String> names = new HashSet<>();
        for (Slot s :
                Qwen4ExpHloExporter.export(c, new Qwen4ExpHloExporter.Options(CONTEXT, 1))
                        .manifest()
                        .weights()) {
            names.add(s.name());
        }
        if (v == Variant.MERGED_SCALED) {
            names.add("per_layer_token_embd.scale");
        }
        return names;
    }

    @Test
    void mergedProjectionsMatchTheJavaModel() {
        check(Variant.MERGED, Moe.Impl.AUTO);
    }

    @Test
    void separateProjectionsMatchTheJavaModel() {
        check(Variant.SEPARATE, Moe.Impl.GATHER);
    }

    @Test
    void expertLoopMatchesTheJavaModel() {
        check(Variant.SEPARATE, Moe.Impl.LOOP);
    }

    @Test
    void scaledPleTableMatchesTheJavaModel() {
        check(Variant.MERGED_SCALED, Moe.Impl.DENSE);
    }

    private static void check(Variant v, Moe.Impl impl) {
        Qwen4Exp.Configuration c = config();
        Qwen4ExpHloExporter.Options options =
                new Qwen4ExpHloExporter.Options(CONTEXT, 8, 1)
                        .withMoe(impl)
                        .withTensors(tensors(c, v));
        ExportedModel exported = Qwen4ExpHloExporter.export(c, options);
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt = checkpoint(c, exported, arena);
            Qwen4Exp model = new Qwen4Exp(c, null, Qwen4Exp.loadWeights(ckpt.tensors(), c));
            LlmParity.run(
                    "qwen4exp " + v + " " + impl,
                    model,
                    exported,
                    ckpt.tensors(),
                    InterpreterHloRunner::new,
                    CALLS,
                    2e-3,
                    (state, runner) -> compareState(c, state, runner));
        }
    }

    /**
     * Random tensors for the program's slots plus the QSA indexer query weights, which the Java
     * model loads but a program below the dense prefix does not read.
     */
    static LlmParity.Checkpoint checkpoint(
            Qwen4Exp.Configuration c, ExportedModel exported, Arena arena) {
        return checkpoint(c, exported, false, arena);
    }

    /**
     * {@link #checkpoint}, with the indexer of the draft block {@code blk.N} when {@code
     * mtpIndexed}.
     */
    static LlmParity.Checkpoint checkpoint(
            Qwen4Exp.Configuration c, ExportedModel exported, boolean mtpIndexed, Arena arena) {
        List<Slot> slots = new ArrayList<>(exported.manifest().weights());
        Set<String> have = new HashSet<>();
        slots.forEach(x -> have.add(x.name()));
        int width = c.indexerKeyLength(), dim = c.embeddingLength();
        for (int l = 0; l <= c.numberOfLayers(); l++) {
            boolean indexed = l < c.numberOfLayers() ? c.compressRatios()[l] > 0 : mtpIndexed;
            if (!indexed) {
                continue;
            }
            String p = "blk." + l + ".indexer.";
            for (Slot x :
                    List.of(
                            slot(p + "q_proj.weight", (long) c.indexerHeadCount() * width, dim),
                            slot(p + "k_proj.weight", width, dim),
                            slot(p + "q_norm.weight", width),
                            slot(p + "k_norm.weight", width))) {
                if (!have.contains(x.name())) {
                    slots.add(x);
                }
            }
        }
        return LlmParity.checkpoint(slots, false, false, arena);
    }

    private static Slot slot(String name, long... dims) {
        return new Slot(name, TensorType.of(FloatType.F32, dims));
    }

    /** Every state slot against the Java state. */
    static void compareState(Qwen4Exp.Configuration c, Qwen4Exp.State state, HloRunner runner) {
        List<Slot> slots = runner.manifest().state();
        List<float[]> values = runner.state();
        int i = 0;
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            if (c.isRecurrent()[l]) {
                assertEquals(p + "conv_state", slots.get(i).name());
                assertClose(
                        Views.toFloatArray(state.convState[l], "conv"),
                        values.get(i++),
                        2e-3,
                        2e-3);
                assertClose(
                        Views.toFloatArray(state.recurrentState[l], "ssm"),
                        values.get(i++),
                        2e-3,
                        2e-3);
            } else {
                assertEquals(p + "key_cache", slots.get(i).name());
                assertClose(Hlo.f16ToFloats(state.keyCache[l]), values.get(i++), 2e-3, 2e-3);
                assertClose(Hlo.f16ToFloats(state.valueCache[l]), values.get(i++), 2e-3, 2e-3);
                if (c.compressRatios()[l] > 0) {
                    assertEquals(p + "index_cache", slots.get(i).name());
                    compareIndexCache(c, state.indexCache[l], values.get(i++), state.position());
                }
            }
        }
        int n = c.numberOfLayers();
        if (state.keyCache[n] != null) { // the draft block's
            String p = "blk." + n + ".";
            assertEquals(p + "key_cache", slots.get(i).name());
            assertClose(Hlo.f16ToFloats(state.keyCache[n]), values.get(i++), 2e-3, 2e-3);
            assertClose(Hlo.f16ToFloats(state.valueCache[n]), values.get(i++), 2e-3, 2e-3);
            if (state.indexCache[n] != null) {
                assertEquals(p + "index_cache", slots.get(i).name());
                compareIndexCache(c, state.indexCache[n], values.get(i++), state.position());
            }
            assertEquals(Qwen4ExpHloExporter.MTP_HIDDEN, slots.get(i).name());
            assertClose(
                    Views.toFloatArray(state.pendingHidden, "pending"),
                    values.get(i++),
                    2e-3,
                    2e-3);
        }
        assertEquals(Qwen4ExpHloExporter.PLE_HISTORY, slots.get(i).name());
        assertClose(Views.toFloatArray(state.pleHistory, "ple"), values.get(i++), 2e-3, 2e-3);
        assertEquals(Qwen4ExpHloExporter.PLE_WINDOW, slots.get(i).name());
        float[] window = new float[state.history.length];
        for (int k = 0; k < window.length; k++) {
            window[k] = state.history[k];
        }
        assertClose(window, values.get(i++), 0, 0);
        if (i < slots.size()) { // media: the cells' 3D positions and the M-RoPE delta
            assertEquals(Qwen4ExpHloExporter.CELL_POSITION, slots.get(i).name());
            int n3 = state.position() * 3;
            float[] cells = new float[n3];
            for (int k = 0; k < n3; k++) {
                cells[k] = state.cellPosition[k];
            }
            assertClose(cells, Arrays.copyOf(values.get(i++), n3), 0, 0);
            assertEquals(Qwen4ExpHloExporter.ROPE_DELTA, slots.get(i).name());
            assertEquals((float) state.ropeDelta, values.get(i++)[0], "rope delta");
        }
        assertEquals(slots.size(), i);
    }

    /** A prompt captured Java → program and program → Java with the model's own codec. */
    @Test
    void checkpointsMoveBothWays() {
        Qwen4Exp.Configuration c = config();
        ExportedModel exported =
                Qwen4ExpHloExporter.export(c, new Qwen4ExpHloExporter.Options(CONTEXT, 8, 1));
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt = checkpoint(c, exported, arena);
            Qwen4Exp model = new Qwen4Exp(c, null, Qwen4Exp.loadWeights(ckpt.tensors(), c));
            LlmParity.checkpointsMoveBothWays(
                    "qwen4exp",
                    model,
                    exported,
                    ckpt.tensors(),
                    Qwen4ExpHloExporter.checkpoints(c),
                    new int[] {3, 59, 4, 1, 5, 9},
                    new int[] {2, 6, 5},
                    2e-3);
        }
    }

    /**
     * The indexer cache: raw keys of the first {@code positions} cells, and the pooled key of every
     * pool complete by then (the Java model never writes the pooled half of other rows).
     */
    static void compareIndexCache(
            Qwen4Exp.Configuration c, MemoryView<MemorySegment> java, float[] hlo, int positions) {
        int w = c.indexerKeyLength(), pool = c.poolSize();
        float[] want = Hlo.f16ToFloats(java);
        float[] raw = new float[positions * w], rawHlo = new float[positions * w];
        for (int cell = 0; cell < positions; cell++) {
            System.arraycopy(want, cell * 2 * w, raw, cell * w, w);
            System.arraycopy(hlo, cell * 2 * w, rawHlo, cell * w, w);
        }
        assertClose(raw, rawHlo, 2e-3, 2e-3);
        int pools = positions / pool;
        float[] pooled = new float[pools * w], pooledHlo = new float[pools * w];
        for (int p = 0; p < pools; p++) {
            int at = ((p + 1) * pool - 1) * 2 * w + w;
            System.arraycopy(want, at, pooled, p * w, w);
            System.arraycopy(hlo, at, pooledHlo, p * w, w);
        }
        assertClose(pooled, pooledHlo, 2e-3, 2e-3);
    }

    /** Context 40, past the dense prefix of 19: the indexer selects 4 of up to 9 pools. */
    private static final int LONG_CONTEXT = 40;

    /**
     * Prefill across the dense prefix (12 then 12 rows, the second padded in {@code prefill_16}), a
     * padded batch of 3, then decode steps up to position 37: the logits after each call and every
     * state slot (index caches included) at the end. The Java model's indexer scores are probed: a
     * row whose tied scores straddle the cut may legitimately select otherwise (Java replays
     * libstdc++'s heap, the program keeps the lowest pools), so the test requires none here, which
     * this seed and these calls give.
     */
    @Test
    void qsaSelectionPastTheDensePrefixMatchesTheJavaModel() {
        int[][] calls = {
            {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8},
            {9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4},
            {3, 3, 8},
            {3},
            {2},
            {7},
            {9},
            {5},
            {0},
            {2},
            {8},
            {8},
            {4}
        };
        int ties = runLong(Moe.Impl.AUTO, calls, true);
        assertEquals(0, ties, "rows with tied indexer scores at the cut");
    }

    /**
     * Runs {@code calls} on both sides at context {@link #LONG_CONTEXT} ({@code decode} and padded
     * {@code prefill_16}); returns how many (layer, row) selections had tied scores at the cut.
     * {@code strict}: compare the logits after every call and the state at the end.
     */
    private static int runLong(Moe.Impl impl, int[][] calls, boolean strict) {
        Qwen4Exp.Configuration c = qsaConfig();
        ExportedModel exported =
                Qwen4ExpHloExporter.export(
                        c, new Qwen4ExpHloExporter.Options(LONG_CONTEXT, 16, 1).withMoe(impl));
        Hlo.assertVerifies(exported.program());
        int budget = c.indexerTopK() / c.poolSize();
        int[] ties = {0, 0};
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt = checkpoint(c, exported, arena);
            Qwen4Exp model = new Qwen4Exp(c, null, Qwen4Exp.loadWeights(ckpt.tensors(), c));
            try (Qwen4Exp.State state = model.newState(LONG_CONTEXT, 16);
                    HloRunner runner = new InterpreterHloRunner(exported)) {
                state.probe =
                        (name, layer, rows, row, width) -> {
                            if (!name.equals("indexer_score")) {
                                return;
                            }
                            ties[1]++;
                            float[] sorted = Arrays.copyOf(state.score, width);
                            Arrays.sort(sorted);
                            int cut = width - budget; // sorted ascending: kept from here
                            if (width > budget && sorted[cut] == sorted[cut - 1]) {
                                ties[0]++;
                            }
                        };
                runner.bindWeights(GgufWeights.of(ckpt.tensors(), GgufWeights.TIED_OUTPUT));
                for (int[] tokens : calls) {
                    int pos = runner.position();
                    int tiesBefore = ties[0];
                    model.ingest(
                            state,
                            tokens.length == 1 ? Batch.step(tokens[0]) : Batch.prefill(tokens));
                    @SuppressWarnings("unchecked")
                    float[] expected =
                            Views.toFloatArray(
                                    (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
                    float[] actual = runner.forward(tokens);
                    System.out.printf(
                            "qwen4exp qsa %s, %d tokens at %d: logits max abs err %.2e%s%n",
                            impl,
                            tokens.length,
                            pos,
                            Hlo.maxAbsErr(expected, actual),
                            ties[0] > tiesBefore ? " (" + (ties[0] - tiesBefore) + " ties)" : "");
                    if (strict) {
                        assertClose(expected, actual, 2e-3, 1e-3);
                    }
                }
                if (strict) {
                    compareState(c, state, runner);
                }
            }
        }
        System.out.printf(
                "qwen4exp qsa: %d of %d selections with tied scores at the cut%n",
                ties[0], ties[1]);
        assertTrue(ties[1] > 0, "no row past the dense prefix was scored");
        return ties[0];
    }

    /** Checkpoints past the dense prefix carry the indexer rows both ways. */
    @Test
    void checkpointsPastTheDensePrefixMoveBothWays() {
        Qwen4Exp.Configuration c = qsaConfig();
        ExportedModel exported =
                Qwen4ExpHloExporter.export(c, new Qwen4ExpHloExporter.Options(LONG_CONTEXT, 16, 1));
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt = checkpoint(c, exported, arena);
            Qwen4Exp model = new Qwen4Exp(c, null, Qwen4Exp.loadWeights(ckpt.tensors(), c));
            LlmParity.checkpointsMoveBothWays(
                    "qwen4exp qsa",
                    model,
                    exported,
                    ckpt.tensors(),
                    Qwen4ExpHloExporter.checkpoints(c),
                    new int[] {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3},
                    new int[] {2, 3, 8, 4, 6, 2},
                    2e-3);
        }
    }
}
