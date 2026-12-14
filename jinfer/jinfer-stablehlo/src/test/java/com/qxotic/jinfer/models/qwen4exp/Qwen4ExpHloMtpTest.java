package com.qxotic.jinfer.models.qwen4exp;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.llm.Generator.Constraints;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter.Mtp;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.serve.HloLanguageModel;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * TODO-qwen4exp Phase 3: the {@code mtp-*.gguf} draft block on a program against {@code
 * Qwen4Exp.withSpeculation} (the sidecar written as a GGUF and loaded the Java model's way): the
 * forward logits and every state slot, the draft block's caches and pending row included; {@code
 * draft_D} tokens against {@code Qwen4Exp.draft}; {@code score_T} logits against {@code logitsAll};
 * the draft-and-verify loop ({@code HloSpeculative} against {@code Qwen4ExpSpeculative});
 * checkpoints both ways.
 */
class Qwen4ExpHloMtpTest {

    private static final String P = "qwen4exp.";
    private static final int CONTEXT = 16, LONG_CONTEXT = 40;

    /** How much of the pending row the agreeing draft block reads ({@link #agreeing}). */
    private static final float HIDDEN = 0.2f;

    @TempDir Path dir;

    /** The program, its weights by slot name, and the Java model with the sidecar attached. */
    record Fixture(
            Qwen4Exp.Configuration c,
            ExportedModel exported,
            Map<String, MemoryView<MemorySegment>> tensors,
            Qwen4Exp model) {}

    /**
     * A program of {@code c} with the draft block ({@code indexed}: QSA, as the trunk's QSA layers)
     * and its Java twin; {@code metadata} is the trunk's header.
     */
    private Fixture fixture(Builder metadata, int context, boolean indexed, Arena arena)
            throws IOException {
        return fixture(metadata, context, indexed, false, arena);
    }

    /**
     * {@code agreeing}: the draft block made to agree with the trunk mostly ({@link #agreeing}).
     */
    private Fixture fixture(
            Builder metadata, int context, boolean indexed, boolean agreeing, Arena arena)
            throws IOException {
        Qwen4Exp.Configuration c = Qwen4Exp.readConfiguration(metadata.build(), 64);
        ExportedModel exported =
                Qwen4ExpHloExporter.export(
                        c,
                        new Qwen4ExpHloExporter.Options(context, 8, 1)
                                .withMtp(new Mtp(indexed), 1, 3)
                                .withScoreRows(4));
        Hlo.assertVerifies(exported.program());
        Map<String, MemoryView<MemorySegment>> tensors =
                Qwen4ExpHloParityTest.checkpoint(c, exported, indexed, arena).tensors();
        if (agreeing) {
            agreeing(c, tensors);
        }
        Qwen4Exp trunk = new Qwen4Exp(c, null, Qwen4Exp.loadWeights(tensors, c));
        Path sidecar = dir.resolve("mtp-" + context + "-" + indexed + ".gguf");
        writeSidecar(metadata, c, indexed, tensors, sidecar);
        return new Fixture(c, exported, tensors, trunk.withSpeculation(sidecar, arena));
    }

    /**
     * Makes the draft block predict what the trunk predicts, mostly (as {@code
     * Qwen35HloSpeculativeTest.agreeing}): every branch's output projection (trunk and draft block)
     * and the PLE's value and conv taps scaled by 0.05, so the wide residual stays close to the
     * token's embedding in every stream and the next token depends mostly, not only, on the current
     * one; {@code eh_proj = [I, HIDDEN·random]} (each stream reads the token's normed embedding and
     * a little of its pending row); the trunk's embedding, head mixer and output copied into the
     * draft block's, but two output rows swapped (drafts of those two tokens are wrong).
     */
    private static void agreeing(
            Qwen4Exp.Configuration c, Map<String, MemoryView<MemorySegment>> t) {
        for (Map.Entry<String, MemoryView<MemorySegment>> e : t.entrySet()) {
            String n = e.getKey();
            if (n.endsWith("attn_output.weight")
                    || n.endsWith("ssm_out.weight")
                    || n.contains("ffn_down")
                    || n.endsWith("ple_value.weight")
                    || n.endsWith("ple_conv1d.weight")) {
                float[] w = Views.toFloatArray(e.getValue(), n);
                for (int i = 0; i < w.length; i++) {
                    w[i] *= 0.05f;
                }
                set(e.getValue(), w);
            }
        }
        int dim = c.embeddingLength();
        String p = "blk." + c.numberOfLayers() + ".nextn.";
        // [I, h·HIDDEN]: the embedding, and a little of the pending row (which a rollback restores)
        float[] eh = Views.toFloatArray(t.get(p + "eh_proj.weight"), "eh");
        for (int i = 0; i < dim; i++) {
            for (int j = 0; j < dim; j++) {
                eh[i * 2 * dim + j] = i == j ? 1 : 0;
                eh[i * 2 * dim + dim + j] *= HIDDEN;
            }
        }
        set(t.get(p + "eh_proj.weight"), eh);
        float[] ones = new float[dim];
        java.util.Arrays.fill(ones, 1);
        set(t.get(p + "enorm.weight"), ones);
        for (String part : new String[] {"norm", "down", "up"}) {
            set(
                    t.get(p + "hc_head_" + part + ".weight"),
                    Views.toFloatArray(t.get("output_hc_" + part + ".weight"), part));
        }
        float[] embedding = Views.toFloatArray(t.get("token_embd.weight"), "e");
        set(t.get(Qwen4ExpHloExporter.MTP_TOKEN_EMBD), embedding);
        MemoryView<MemorySegment> output = t.get("output.weight");
        float[] head = output != null ? Views.toFloatArray(output, "h") : embedding.clone();
        for (int i = 0; i < dim; i++) { // rows 1 and 2 swapped
            float x = head[dim + i];
            head[dim + i] = head[2 * dim + i];
            head[2 * dim + i] = x;
        }
        MemoryView<MemorySegment> draftHead = t.get(Qwen4ExpHloExporter.MTP_OUTPUT);
        assertTrue(draftHead != null, "the fixture has no " + Qwen4ExpHloExporter.MTP_OUTPUT);
        set(draftHead, head);
    }

    private static void set(MemoryView<MemorySegment> view, float[] values) {
        Views.copyFromArray(view, 0, values, 0, values.length, "weights");
    }

    static void writeSidecar(
            Builder metadata,
            Qwen4Exp.Configuration c,
            boolean indexed,
            Map<String, MemoryView<MemorySegment>> tensors,
            Path file)
            throws IOException {
        Qwen4ExpTestGgufs.writeSidecar(metadata, c, indexed, tensors, file);
    }

    private static HloRunner runner(Fixture f) {
        HloRunner runner = new InterpreterHloRunner(f.exported());
        runner.bindWeights(GgufWeights.of(f.tensors(), Qwen4ExpHloExporter.WEIGHT_FALLBACKS));
        return runner;
    }

    @Test
    void forwardDraftAndScoreMatchTheJavaModel() throws IOException {
        try (Arena arena = Arena.ofShared()) {
            check(
                    fixture(Qwen4ExpHloParityTest.metadata(), CONTEXT, false, arena),
                    arena,
                    new int[][] {{3, 1, 4, 1, 5}, {9}, {26}, {59, 2, 6}, {5}});
        }
    }

    /**
     * Past the dense prefix with a QSA draft block: the block's own indexer selects in the forward
     * entries and in the draft steps. 8 indexer heads: no tied scores at the cut (counted).
     */
    @Test
    void qsaDraftBlockPastTheDensePrefixMatchesTheJavaModel() throws IOException {
        try (Arena arena = Arena.ofShared()) {
            Builder m =
                    Qwen4ExpHloParityTest.metadata()
                            .putInteger(P + "attention.indexer.head_count", 8);
            check(
                    fixture(m, LONG_CONTEXT, true, arena),
                    arena,
                    new int[][] {
                        {3, 1, 4, 1, 5, 9, 2, 6},
                        {5, 3, 5, 8, 9, 7, 9, 3},
                        {2, 3, 8, 4, 6, 2},
                        {6},
                        {4},
                        {3},
                        {3},
                        {8}
                    });
        }
    }

    /**
     * Every call: forward logits within 2e-3, then {@code draft_3} and {@code draft_1} from the
     * logits' argmax against {@code Qwen4Exp.draft}; the state at the end; then a {@code score_4}
     * against {@code logitsAll}.
     */
    private static void check(Fixture f, Arena arena, int[][] calls) {
        Qwen4Exp.Configuration c = f.c();
        int vocab = c.vocabularySize(), budget = c.indexerTopK() / Math.max(1, c.poolSize());
        int[] ties = {0};
        try (Qwen4Exp.State state =
                        f.model().newState(f.exported().manifest().contextCapacity(), 8);
                HloRunner runner = runner(f)) {
            state.probe =
                    (name, layer, rows, row, width) -> {
                        if (name.equals("indexer_score") && width > budget) {
                            float[] sorted = java.util.Arrays.copyOf(state.score, width);
                            java.util.Arrays.sort(sorted);
                            if (sorted[width - budget] == sorted[width - budget - 1]) {
                                ties[0]++;
                            }
                        }
                    };
            for (int[] tokens : calls) {
                int pos = runner.position();
                f.model()
                        .ingest(
                                state,
                                tokens.length == 1 ? Batch.step(tokens[0]) : Batch.prefill(tokens));
                @SuppressWarnings("unchecked")
                float[] expected =
                        Views.toFloatArray(
                                (MemoryView<MemorySegment>) f.model().logits(state, 0), "logits");
                float[] actual = runner.forward(tokens);
                assertClose(expected, actual, 2e-3, 1e-3);
                int seed = argmax(expected);
                for (int depth : new int[] {3, 1}) {
                    int[] candidates = new int[depth + 1];
                    candidates[0] = seed;
                    f.model().draft(state, depth, candidates);
                    int[] drafted = runner.draft(seed, depth);
                    System.out.printf(
                            "qwen4exp mtp, %d tokens at %d: logits max abs err %.2e, draft_%d %s"
                                    + " (java %s)%n",
                            tokens.length,
                            pos,
                            Hlo.maxAbsErr(expected, actual),
                            depth,
                            java.util.Arrays.toString(drafted),
                            java.util.Arrays.toString(
                                    java.util.Arrays.copyOfRange(candidates, 1, depth + 1)));
                    assertArrayEquals(
                            java.util.Arrays.copyOfRange(candidates, 1, depth + 1), drafted);
                }
            }
            Qwen4ExpHloParityTest.compareState(c, state, runner);

            int[] verify = {7, 1, 26, 5};
            f.model().ingest(state, Batch.score(verify));
            MemoryView<MemorySegment> all =
                    Views.fromFloatArray(
                                    MemoryAllocators.ofArena(arena),
                                    new float[verify.length * vocab])
                            .view(Shape.flat(verify.length, vocab));
            f.model().logitsAll(state, all);
            float[] scored = runner.score(verify);
            System.out.printf(
                    "qwen4exp mtp score_4: max abs err %.2e%n",
                    Hlo.maxAbsErr(Views.toFloatArray(all, "all"), scored));
            assertClose(Views.toFloatArray(all, "all"), scored, 2e-3, 1e-3);
            Qwen4ExpHloParityTest.compareState(c, state, runner);
        }
        System.out.println("qwen4exp mtp: " + ties[0] + " selections with tied scores at the cut");
        assertEquals(0, ties[0], "tied indexer scores at the cut");
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) {
                best = i;
            }
        }
        return best;
    }

    /**
     * The draft-and-verify loop on the program ({@code HloSpeculative}: draft, score, roll back the
     * rejected tail through the checkpoint codec) emits what the Java loop emits, with the same
     * drafted / accepted counts, and what plain greedy decoding emits.
     */
    @Test
    void speculationMatchesTheJavaLoop() throws IOException {
        speculation(false, 8, CONTEXT);
    }

    /**
     * P3.7: with a draft block that mostly agrees ({@link #agreeing}), drafts are accepted whole,
     * in part, or not at all, so the rollback restores the checkpoint and rewrites only the
     * rejected tail of a verify call. Context 40: past the dense prefix, the QSA layers select.
     */
    @Test
    void speculationWithAnAgreeingDraftBlockMatchesTheJavaLoop() throws IOException {
        speculation(true, 16, LONG_CONTEXT);
    }

    private void speculation(boolean agreeing, int tokens, int context) throws IOException {
        int[] prompt = {3, 1, 4, 1, 5, 9};
        try (Arena arena = Arena.ofShared()) {
            Fixture f = fixture(Qwen4ExpHloParityTest.metadata(), context, false, agreeing, arena);
            KvCheckpoints checkpoints = Qwen4ExpHloExporter.checkpoints(f.c(), new Mtp(false));
            int[] greedy = new int[tokens];
            try (Qwen4Exp.State state = f.model().newState(context, 8)) {
                f.model().ingest(state, Batch.prefill(prompt));
                for (int i = 0; i < tokens; i++) {
                    @SuppressWarnings("unchecked")
                    float[] logits =
                            Views.toFloatArray(
                                    (MemoryView<MemorySegment>) f.model().logits(state, 0), "l");
                    greedy[i] = argmax(logits);
                    if (i + 1 < tokens) {
                        f.model().ingest(state, Batch.step(greedy[i]));
                    }
                }
            }
            try (HloRunner runner = runner(f)) {
                HloLanguageModel<Qwen4Exp.Configuration> hlo =
                        new HloLanguageModel<>(f.c(), f.exported(), runner, checkpoints);
                assertTrue(hlo.speculationReady());
                Constraints limit = new Constraints(tokens, java.time.Duration.ZERO, Set.of());
                SpeculationResult expected, actual;
                try (Qwen4Exp.State java = f.model().newState(context, 8);
                        HloLanguageModel.State state = hlo.newState(context, 8)) {
                    f.model().ingest(java, Batch.prefill(prompt));
                    expected = f.model().speculate(java, Sampler.ARGMAX, limit, 3, null, null);
                    hlo.ingest(state, Batch.prefill(prompt));
                    actual = hlo.speculate(state, Sampler.ARGMAX, limit, 3, null, null);
                    assertEquals(prompt.length + actual.committed().length(), state.position());
                    // every slot, the draft block's cache rows and pending row after the rollbacks
                    Qwen4ExpHloParityTest.compareState(f.c(), java, runner);
                }
                System.out.printf(
                        "qwen4exp hlo speculative%s: emitted %s (java %s, greedy %s), drafted %d"
                                + " accepted %d forwards %d (java %d / %d / %d)%n",
                        agreeing ? " (agreeing draft block)" : "",
                        java.util.Arrays.toString(actual.emitted().toArray()),
                        java.util.Arrays.toString(expected.emitted().toArray()),
                        java.util.Arrays.toString(greedy),
                        actual.drafted(),
                        actual.accepted(),
                        actual.forwards(),
                        expected.drafted(),
                        expected.accepted(),
                        expected.forwards());
                assertArrayEquals(expected.emitted().toArray(), actual.emitted().toArray());
                assertArrayEquals(expected.committed().toArray(), actual.committed().toArray());
                assertEquals(expected.drafted(), actual.drafted());
                assertEquals(expected.accepted(), actual.accepted());
                assertEquals(expected.forwards(), actual.forwards());
                assertArrayEquals(greedy, actual.emitted().toArray(), "plain greedy decoding");
                if (agreeing) { // accepted drafts (kept from one verify call) and rejected ones
                    assertTrue(actual.accepted() > 0, "some accepted");
                    assertTrue(actual.accepted() < actual.drafted(), "some rejected");
                }
            }
        }
    }

    /** Checkpoints carry the draft block's rows and pending row both ways. */
    @Test
    void checkpointsWithTheDraftBlockMoveBothWays() throws IOException {
        try (Arena arena = Arena.ofShared()) {
            Fixture f = fixture(Qwen4ExpHloParityTest.metadata(), CONTEXT, false, arena);
            LlmParity.checkpointsMoveBothWays(
                    "qwen4exp mtp",
                    f.model(),
                    f.exported(),
                    f.tensors(),
                    Qwen4ExpHloExporter.checkpoints(f.c(), new Mtp(false)),
                    new int[] {3, 59, 4, 1, 5, 9},
                    new int[] {2, 6, 5},
                    2e-3);
        }
    }
}
