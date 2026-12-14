package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import com.qxotic.jota.runtime.xla.pjrt.PjrtApi;
import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;

/**
 * Opt-in ({@code JINFER_HLO_BENCH} set, a PJRT plugin configured): TODO-qwen4exp P2.5, the cost of
 * QSA selection on XLA CPU. A mid-size synthetic Qwen4 (dim 256, 4 layers of which 2 QSA, hc 4,
 * indexer 8 heads of 64, top_k 256, pool 4: dense prefix 259) against the same model with dense
 * attention (no QSA layer), at context 4096 and 8192: {@code decode} and {@code prefill_32} near
 * the end of the context. Compile time is reported apart from the run time. Random weights, zero
 * caches (so every pool scores 0 and ties: the heap replay runs in full, the worst case): timings
 * only. {@code JINFER_HLO_BENCH=real}: the 35B's layer shapes ({@link #realShapes}).
 */
class Qwen4ExpQsaXlaBench {

    private static final String P = "qwen4exp.";
    private static final int WARMUP = 3, RUNS = 10;

    static Qwen4Exp.Configuration config(boolean qsa) {
        return Qwen4Exp.readConfiguration(metadata(qsa).build(), 4096);
    }

    /** The mid-size model's header ({@code qsa}: layers 1 and 3 select). */
    static Builder metadata(boolean qsa) {
        return Builder.newBuilder()
                .putString("general.architecture", "qwen4exp")
                .putInteger(P + "context_length", 16384)
                .putInteger(P + "embedding_length", 256)
                .putInteger(P + "block_count", 4)
                .putInteger(P + "attention.head_count", 8)
                .putInteger(P + "attention.head_count_kv", 2)
                .putInteger(P + "attention.key_length", 64)
                .putInteger(P + "attention.value_length", 64)
                .putFloat(P + "attention.layer_norm_rms_epsilon", 1e-6f)
                .putInteger(P + "rope.dimension_count", 64)
                .putArrayOfInteger(P + "rope.dimension_sections", new int[] {16, 8, 8, 0})
                .putFloat(P + "rope.freq_base", 10_000_000f)
                .putArrayOfBoolean(
                        P + "attention.recurrent_layers", new boolean[] {true, false, true, false})
                .putInteger(P + "ssm.conv_kernel", 4)
                .putInteger(P + "ssm.state_size", 64)
                .putInteger(P + "ssm.group_count", 2)
                .putInteger(P + "ssm.time_step_rank", 4)
                .putInteger(P + "ssm.inner_size", 256)
                .putInteger(P + "hyper_connection.count", 4)
                .putInteger(P + "hyper_connection.low_rank", 32)
                .putInteger(P + "attention.indexer.head_count", 8)
                .putInteger(P + "attention.indexer.key_length", 64)
                .putInteger(P + "attention.indexer.top_k", 256)
                .putArrayOfInteger(
                        P + "attention.compress_ratios", qsa ? new int[] {0, 4, 0, 4} : new int[4])
                .putArrayOfInteger(P + "ple.layers", new int[] {0})
                .putInteger(P + "ple.ngram_size", 3)
                .putInteger(P + "ple.heads_per_ngram", 2)
                .putInteger(P + "ple.conv_kernel", 3)
                .putInteger(P + "ple.eos_token_id", 1)
                .putInteger(P + "embedding_length_per_layer_input", 64)
                .putArrayOfLong(
                        P + "ple.layer_multipliers",
                        new long[] {0x9E3779B97F4A7C15L, 0xC2B2AE3D27D4EB4FL, 0x165667B19E3779F9L})
                .putArrayOfLong(P + "ple.head_offsets", new long[] {0, 1009, 2018, 3027})
                .putArrayOfLong(P + "ple.head_vocab_sizes", new long[] {1009, 1009, 1009, 1009})
                .putInteger(P + "expert_count", 8)
                .putInteger(P + "expert_used_count", 2)
                .putInteger(P + "expert_feed_forward_length", 256)
                .putInteger(P + "expert_shared_feed_forward_length", 256);
    }

    /**
     * TODO-qwen4exp P2.7: the 35B's per-layer shapes (dim 2048; attention 16 heads of 256, 2 KV
     * heads, rotary 64; DeltaNet 32 heads of 128; indexer 4 heads of 128, top_k 2048, pool 4:
     * budget 512, dense prefix 2051; hc 4, low rank 256), 4 layers of which 2 QSA, 8 experts of 512
     * (the MoE is not what is measured here).
     */
    static Builder realShapes(boolean qsa) {
        return metadata(qsa)
                .putInteger(P + "embedding_length", 2048)
                .putInteger(P + "attention.head_count", 16)
                .putInteger(P + "attention.head_count_kv", 2)
                .putInteger(P + "attention.key_length", 256)
                .putInteger(P + "attention.value_length", 256)
                .putInteger(P + "rope.dimension_count", 64)
                .putArrayOfInteger(P + "rope.dimension_sections", new int[] {11, 11, 10, 0})
                .putInteger(P + "ssm.state_size", 128)
                .putInteger(P + "ssm.group_count", 16)
                .putInteger(P + "ssm.time_step_rank", 32)
                .putInteger(P + "ssm.inner_size", 4096)
                .putInteger(P + "hyper_connection.low_rank", 256)
                .putInteger(P + "attention.indexer.head_count", 4)
                .putInteger(P + "attention.indexer.key_length", 128)
                .putInteger(P + "attention.indexer.top_k", 2048)
                .putInteger(P + "embedding_length_per_layer_input", 512)
                .putInteger(P + "expert_feed_forward_length", 512)
                .putInteger(P + "expert_shared_feed_forward_length", 512);
    }

    /** {@code JINFER_HLO_BENCH=real}: {@link #realShapes} instead of the mid-size model. */
    private static boolean real() {
        return "real".equals(System.getenv("JINFER_HLO_BENCH"));
    }

    @Test
    void qsaSelectionAgainstDenseAttention() throws Exception {
        assumeTrue(System.getenv("JINFER_HLO_BENCH") != null, "JINFER_HLO_BENCH not set");
        XlaConfig xla = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(xla).isPresent(), "no PJRT plugin");
        PjrtApi api = XlaPlugin.load(xla);
        System.out.println("plugin " + XlaPlugin.configured(xla).get());
        for (int ctx : new int[] {4096, 8192}) {
            for (boolean qsa : new boolean[] {false, true}) {
                bench(api, ctx, qsa);
            }
        }
    }

    private static void bench(PjrtApi api, int ctx, boolean qsa) throws Exception {
        Qwen4Exp.Configuration c =
                real() ? Qwen4Exp.readConfiguration(realShapes(qsa).build(), 4096) : config(qsa);
        ExportedModel exported =
                Qwen4ExpHloExporter.export(c, new Qwen4ExpHloExporter.Options(ctx, 32, 1));
        Path cache = Files.createTempDirectory("qwen4-qsa-bench"); // fresh: the compile is timed
        try (Arena arena = Arena.ofShared();
                HloRunner runner = new XlaHloRunner(exported, api, cache)) {
            LlmParity.Checkpoint ckpt = Qwen4ExpHloParityTest.checkpoint(c, exported, arena);
            runner.bindWeights(GgufWeights.of(ckpt.tensors(), GgufWeights.TIED_OUTPUT));
            int[] prompt = new int[32];
            for (int i = 0; i < prompt.length; i++) {
                prompt[i] = 5 + 31 * i;
            }
            int start = ctx - (WARMUP + RUNS) * (prompt.length + 1) - 8;
            runner.resumeAt(start);
            double prefill = 0, decode = 0;
            for (int i = 0; i < WARMUP + RUNS; i++) {
                long t0 = System.nanoTime();
                runner.forward(prompt);
                long t1 = System.nanoTime();
                runner.forward(7 + i);
                long t2 = System.nanoTime();
                if (i >= WARMUP) {
                    prefill += (t1 - t0) / 1e6;
                    decode += (t2 - t1) / 1e6;
                }
            }
            System.out.printf(
                    "qwen4exp-bench%s ctx %d %-5s: compile %.1f s (decode + prefill_32), decode"
                            + " %.2f ms, prefill_32 %.2f ms (mean of %d, from position %d)%n",
                    real() ? " real-shapes" : "",
                    ctx,
                    qsa ? "qsa" : "dense",
                    runner.compileSeconds(),
                    decode / RUNS,
                    prefill / RUNS,
                    RUNS,
                    start);
        }
    }
}
