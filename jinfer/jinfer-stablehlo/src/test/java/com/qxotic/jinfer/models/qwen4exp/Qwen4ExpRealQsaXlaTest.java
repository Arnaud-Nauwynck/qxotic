package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;

/**
 * Opt-in ({@code JINFER_HLO_LONG} set, a PJRT plugin configured): TODO-qwen4exp P2.6, QSA at the
 * real model's indexer shapes (4 heads of 128, top_k 2048, pool 4: 512 pools kept, dense prefix
 * 2051) on a synthetic model with tiny dims otherwise. A 2200-token prompt in {@code prefill_32}
 * calls crosses the dense prefix, then decode steps; XLA against the Java model after every call
 * past position 2016. The Java model's indexer scores are probed: exact ties at the cut and
 * near-ties (relative margin below 1e-5) are counted per call.
 *
 * <p>At these shapes most selections tie at the cut, all at score 0 (pools that every indexer head
 * scores below zero). A stable top-k kept other tied pools than the Java model's heap ({@code
 * Qwen4ExpTopK}): logits ~1e-3 apart here, ~1 on the real 35B. The program now replays the heap
 * ({@code Qsa.select}), so every call must match, ties included.
 */
class Qwen4ExpRealQsaXlaTest {

    private static final String P = "qwen4exp.";
    private static final int CONTEXT = 2304, PROMPT = 2200, STEPS = 24;

    static Qwen4Exp.Configuration config() {
        Builder m =
                Qwen4ExpQsaXlaBench.metadata(true)
                        .putInteger(P + "attention.indexer.head_count", 4)
                        .putInteger(P + "attention.indexer.key_length", 128)
                        .putInteger(P + "attention.indexer.top_k", 2048)
                        // the real model's partial rotary: 64 of 128 dims, M-RoPE sections
                        .putInteger(P + "attention.key_length", 128)
                        .putInteger(P + "attention.value_length", 128)
                        .putInteger(P + "rope.dimension_count", 64)
                        .putArrayOfInteger(
                                P + "rope.dimension_sections", new int[] {11, 11, 10, 0});
        return Qwen4Exp.readConfiguration(m.build(), CONTEXT);
    }

    @Test
    void realIndexerShapesPastTheDensePrefix() throws Exception {
        run(false);
    }

    /** The same with {@code --media}: pooled keys rotated from {@code cell_position}. */
    @Test
    void realIndexerShapesWithMediaStatePastTheDensePrefix() throws Exception {
        run(true);
    }

    private static void run(boolean media) throws Exception {
        assumeTrue(System.getenv("JINFER_HLO_LONG") != null, "JINFER_HLO_LONG not set");
        XlaConfig xla = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(xla).isPresent(), "no PJRT plugin");
        Qwen4Exp.Configuration c = config();
        int budget = c.indexerTopK() / c.poolSize();
        ExportedModel exported =
                Qwen4ExpHloExporter.export(
                        c,
                        media
                                ? new Qwen4ExpHloExporter.Options(CONTEXT, 32, 1).withMedia(4)
                                : new Qwen4ExpHloExporter.Options(CONTEXT, 32, 1));
        int[] counts = new int[4]; // exact ties, near ties, selections, stable set differs
        double[] minMargin = {Double.MAX_VALUE};
        int vocab = c.vocabularySize();
        java.util.Random random = new java.util.Random(7);
        try (Arena arena = Arena.ofShared()) {
            LlmParity.Checkpoint ckpt = Qwen4ExpHloParityTest.checkpoint(c, exported, arena);
            Qwen4Exp model = new Qwen4Exp(c, null, Qwen4Exp.loadWeights(ckpt.tensors(), c));
            try (Qwen4Exp.State state = model.newState(CONTEXT, 32);
                    HloRunner runner = new XlaHloRunner(exported, XlaPlugin.load(xla), null)) {
                state.probe =
                        (name, layer, rows, row, width) -> {
                            if (!name.equals("indexer_score") || width <= budget) {
                                return;
                            }
                            counts[2]++;
                            if (!sameSet(state.score, width, budget)) {
                                counts[3]++;
                            }
                            float[] sorted = Arrays.copyOf(state.score, width);
                            Arrays.sort(sorted);
                            int cut = width - budget; // ascending: kept from here
                            float lo = sorted[cut - 1], hi = sorted[cut];
                            double margin =
                                    (hi - lo) / Math.max(1e-30, Math.abs(sorted[width - 1]));
                            minMargin[0] = Math.min(minMargin[0], margin);
                            if (hi == lo) {
                                counts[0]++;
                            } else if (margin < 1e-5) {
                                counts[1]++;
                            }
                        };
                runner.bindWeights(GgufWeights.of(ckpt.tensors(), GgufWeights.TIED_OUTPUT));
                double worst = 0, strict = 0;
                int fed = 0;
                while (fed < PROMPT + STEPS) {
                    int n = fed < PROMPT ? Math.min(32, PROMPT - fed) : 1;
                    int[] tokens = new int[n];
                    for (int i = 0; i < n; i++) {
                        tokens[i] = random.nextInt(vocab);
                    }
                    int[] before = counts.clone();
                    model.ingest(state, n == 1 ? Batch.step(tokens[0]) : Batch.prefill(tokens));
                    @SuppressWarnings("unchecked")
                    float[] expected =
                            Views.toFloatArray(
                                    (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
                    float[] actual = runner.forward(tokens);
                    double err = Hlo.maxAbsErr(expected, actual);
                    if (counts[0] == 0) {
                        // the same pools on both sides so far: a program error shows here
                        strict = Math.max(strict, err);
                    }
                    if (fed + n > 2016) {
                        System.out.printf(
                                "qwen4exp real-qsa %d tokens at %d: logits max abs err %.2e"
                                        + " (selections %d, ties %d, near ties %d)%n",
                                n,
                                fed,
                                err,
                                counts[2] - before[2],
                                counts[0] - before[0],
                                counts[1] - before[1]);
                        worst = Math.max(worst, err);
                    }
                    fed += n;
                }
                System.out.printf(
                        "qwen4exp real-qsa"
                                + (media ? " media" : "")
                                + ": worst %.2e; %d selections, %d exact ties, %d near"
                                + " ties, min relative margin %.2e; a stable top-k keeps other"
                                + " pools in %d%n",
                        worst,
                        counts[2],
                        counts[0],
                        counts[1],
                        minMargin[0],
                        counts[3]);
                assertTrue(counts[2] > 0, "no selection past the dense prefix");
                assertTrue(counts[0] > 0, "no tie at the cut: the replay is not exercised");
                assertTrue(strict < 1e-3, "logits before the first tie at the cut: " + strict);
                assertTrue(worst < 1e-3, "logits past the dense prefix, ties included: " + worst);
            }
        }
    }

    /** Whether a stable top-k (ties to the lower index) keeps the pools the Java heap keeps. */
    private static boolean sameSet(float[] score, int width, int budget) {
        int[] heap = new int[budget];
        Qwen4ExpTopK.select(score, width, budget, heap);
        Arrays.sort(heap);
        int[] stable =
                IntStream.range(0, width)
                        .boxed()
                        .sorted((a, b) -> Float.compare(score[b], score[a]))
                        .limit(budget)
                        .mapToInt(Integer::intValue)
                        .sorted()
                        .toArray();
        return Arrays.equals(heap, stable);
    }
}
