package com.qxotic.jinfer.models.qwen35;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.llm.Generator.Constraints;
import com.qxotic.jinfer.llm.Generator.FinishReason;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloCheckpoints;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter.Mtp;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.serve.HloCheckTool;
import com.qxotic.jinfer.stablehlo.serve.HloLanguageModel;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * {@link HloLanguageModel#speculate} on a program with Qwen3.5's MTP layer: greedy speculative
 * decoding emits the target's own greedy tokens (the audit tap, and the same tokens as plain greedy
 * decoding on the program), the same tokens, drafts and acceptances as the Java model's own
 * speculative loop, and stops on a stop token like it.
 */
class Qwen35HloSpeculativeTest {

    private static final int CONTEXT = 32;
    private static final int[] PROMPT = {3, 1, 4, 1, 5, 9, 2};
    private static final int TOKENS = 20;

    /** Random weights: the draft head never agrees, every draft is rolled back. */
    @Test
    void interpreter() {
        check(Qwen35HloMtpTest.config(0, 0, 0, 0), false, InterpreterHloRunner::new);
        check(Qwen35HloMtpTest.config(8, 2, 12, 10), false, InterpreterHloRunner::new);
    }

    /**
     * A draft head built to agree with the trunk most of the time ({@link #agreeing}): blocks
     * accepted whole, in part, or not at all.
     */
    @Test
    void interpreterAgreeingDraftHead() {
        check(Qwen35HloMtpTest.config(0, 0, 0, 0), true, InterpreterHloRunner::new);
        check(Qwen35HloMtpTest.config(8, 2, 12, 10), true, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        for (boolean agreeing : new boolean[] {false, true}) {
            check(
                    Qwen35HloMtpTest.config(0, 0, 0, 0),
                    agreeing,
                    m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        }
    }

    /**
     * Makes the MTP layer predict what the trunk predicts, mostly: every layer's output projections
     * scaled by 0.05 (the next token then depends mostly, not only, on the current one), {@code
     * eh_proj = [I, 0]} (the MTP layer reads the token's embedding), the trunk's embedding, final
     * norm and head copied into the MTP layer's, but two head rows swapped (drafts of those two
     * tokens are wrong).
     */
    private static void agreeing(Qwen35.Configuration c, Map<String, MemoryView<MemorySegment>> t) {
        for (Map.Entry<String, MemoryView<MemorySegment>> e : t.entrySet()) {
            String n = e.getKey();
            if (n.endsWith("attn_output.weight")
                    || n.endsWith("ssm_out.weight")
                    || n.contains("ffn_down")) {
                float[] w = Views.toFloatArray(e.getValue(), n);
                for (int i = 0; i < w.length; i++) {
                    w[i] *= 0.05f;
                }
                set(e.getValue(), w);
            }
        }
        int dim = c.embeddingLength(), vocab = c.vocabularySize();
        String p = "blk." + c.numberOfLayers() + ".nextn.";
        float[] eh = new float[dim * 2 * dim];
        for (int i = 0; i < dim; i++) {
            eh[i * 2 * dim + i] = 1;
        }
        set(t.get(p + "eh_proj.weight"), eh);
        float[] ones = new float[dim];
        java.util.Arrays.fill(ones, 1);
        set(t.get(p + "enorm.weight"), ones);
        set(t.get(p + "embed_tokens.weight"), Views.toFloatArray(t.get("token_embd.weight"), "e"));
        set(
                t.get(p + "shared_head_norm.weight"),
                Views.toFloatArray(t.get("output_norm.weight"), "n"));
        float[] head = Views.toFloatArray(t.get("output.weight"), "h");
        for (int i = 0; i < dim; i++) { // rows 1 and 2 swapped
            float x = head[dim + i];
            head[dim + i] = head[2 * dim + i];
            head[2 * dim + i] = x;
        }
        set(t.get(p + "shared_head_head.weight"), head);
        assertEquals(vocab * dim, head.length);
    }

    private static void set(MemoryView<MemorySegment> view, float[] values) {
        Views.copyFromArray(view, 0, values, 0, values.length, "weights");
    }

    private static void check(
            Qwen35.Configuration c, boolean agreeing, Function<ExportedModel, HloRunner> open) {
        ExportedModel exported =
                Qwen35HloExporter.export(
                        c,
                        new Qwen35HloExporter.Options(CONTEXT, 8, 1)
                                .withMtp(Mtp.OWN, 3)
                                .withScoreRows(4));
        try (Arena arena = Arena.ofShared();
                HloRunner runner = open.apply(exported)) {
            Map<String, MemoryView<MemorySegment>> tensors =
                    LlmParity.checkpoint(exported.manifest().weights(), false, false, arena)
                            .tensors();
            if (agreeing) {
                agreeing(c, tensors);
            }
            runner.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
            Qwen35 javaModel = new Qwen35(c, null, Qwen35.loadWeights(tensors, c));
            HloLanguageModel<Qwen35.Configuration> hlo =
                    new HloLanguageModel<>(c, exported, runner, new Qwen35HloCheckpoints(c, true));
            assertTrue(hlo.speculationReady());
            String label =
                    (c.expertCount() > 0 ? "moe " : "dense ")
                            + (agreeing ? "agreeing " : "")
                            + runner.getClass().getSimpleName();

            int[] plain = greedy(hlo);
            SpeculationResult expected;
            try (Qwen35.State state = javaModel.newState(CONTEXT, 16)) {
                javaModel.ingest(state, Batch.prefill(PROMPT));
                expected =
                        javaModel.speculate(state, Sampler.ARGMAX, limit(Set.of()), 3, null, null);
            }
            int[] violations = {0};
            SpeculationResult actual;
            try (HloLanguageModel.State state = hlo.newState(CONTEXT, 16)) {
                hlo.ingest(state, Batch.prefill(PROMPT));
                actual =
                        hlo.speculate(
                                state,
                                Sampler.ARGMAX,
                                limit(Set.of()),
                                3,
                                null,
                                (token, argmax) -> {
                                    if (token != argmax) {
                                        violations[0]++;
                                    }
                                });
                assertEquals(
                        PROMPT.length + actual.committed().length(),
                        state.position(),
                        "committed tokens are the state's");
            }
            System.out.printf(
                    "qwen35 hlo speculative %s: emitted %s (java %s), drafted %d accepted %d"
                            + " forwards %d (java %d / %d / %d)%n",
                    label,
                    java.util.Arrays.toString(actual.emitted().toArray()),
                    java.util.Arrays.toString(expected.emitted().toArray()),
                    actual.drafted(),
                    actual.accepted(),
                    actual.forwards(),
                    expected.drafted(),
                    expected.accepted(),
                    expected.forwards());
            assertEquals(0, violations[0], "every emitted token is the target's greedy token");
            assertArrayEquals(plain, actual.emitted().toArray(), "plain greedy decoding");
            assertArrayEquals(
                    expected.emitted().toArray(),
                    actual.emitted().toArray(),
                    "the Java speculative loop");
            assertArrayEquals(expected.committed().toArray(), actual.committed().toArray());
            assertEquals(expected.drafted(), actual.drafted());
            assertEquals(expected.accepted(), actual.accepted());
            assertEquals(expected.forwards(), actual.forwards());
            if (agreeing) { // accepted drafts (kept from one verify call) and rejected ones
                assertTrue(actual.accepted() > 0, "some accepted");
                assertTrue(actual.accepted() < actual.drafted(), "some rejected");
            }

            // a stop token in the middle: emitted up to it, finish STOP
            int stop = plain[TOKENS / 2];
            int at = 0;
            while (plain[at] != stop) {
                at++;
            }
            try (HloLanguageModel.State state = hlo.newState(CONTEXT, 16)) {
                hlo.ingest(state, Batch.prefill(PROMPT));
                SpeculationResult stopped =
                        hlo.speculate(state, Sampler.ARGMAX, limit(Set.of(stop)), 3, null, null);
                assertEquals(FinishReason.STOP, stopped.finishReason());
                assertArrayEquals(java.util.Arrays.copyOf(plain, at), stopped.emitted().toArray());
                assertFalse(stopped.stopToken().isEmpty());
            }
        }
    }

    /**
     * {@link HloCheckTool#checkSpeculation}, the {@code --speculate} mode of the check tool: passes
     * on a program whose draft head agrees with the Java model's, and fails when the program's
     * draft head is wrong (its head negated: every draft rejected) while the Java one accepts.
     */
    @Test
    void checkToolSpeculation() {
        Qwen35.Configuration c = Qwen35HloMtpTest.config(0, 0, 0, 0);
        ExportedModel exported =
                Qwen35HloExporter.export(
                        c,
                        new Qwen35HloExporter.Options(CONTEXT, 8, 1)
                                .withMtp(Mtp.OWN, 3)
                                .withScoreRows(4));
        int[] greedy;
        for (boolean wrongHead : new boolean[] {false, true}) {
            try (Arena arena = Arena.ofShared();
                    HloRunner runner = new InterpreterHloRunner(exported)) {
                Map<String, MemoryView<MemorySegment>> java =
                        LlmParity.checkpoint(exported.manifest().weights(), false, false, arena)
                                .tensors();
                Map<String, MemoryView<MemorySegment>> program =
                        LlmParity.checkpoint(exported.manifest().weights(), false, false, arena)
                                .tensors();
                agreeing(c, java);
                agreeing(c, program);
                if (wrongHead) {
                    String head = "blk." + c.numberOfLayers() + ".nextn.shared_head_head.weight";
                    float[] w = Views.toFloatArray(program.get(head), head);
                    for (int i = 0; i < w.length; i++) {
                        w[i] = -w[i];
                    }
                    set(program.get(head), w);
                }
                runner.bindWeights(GgufWeights.of(program, GgufWeights.TIED_OUTPUT));
                Qwen35 javaModel = new Qwen35(c, null, Qwen35.loadWeights(java, c));
                HloLanguageModel<Qwen35.Configuration> hlo =
                        new HloLanguageModel<>(
                                c, exported, runner, new Qwen35HloCheckpoints(c, true));
                greedy = greedy(hlo);
                ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                boolean ok =
                        HloCheckTool.checkSpeculation(
                                javaModel,
                                hlo,
                                PROMPT,
                                greedy,
                                3,
                                CONTEXT,
                                16,
                                "interpreter",
                                new PrintStream(bytes, true, StandardCharsets.UTF_8));
                String out = bytes.toString(StandardCharsets.UTF_8);
                assertEquals(!wrongHead, ok, out);
                assertTrue(out.contains("tokens not its own greedy token: 0"), out);
                assertTrue(out.contains("same tokens as java plain greedy: " + TOKENS + "/"), out);
                if (wrongHead) {
                    assertTrue(out.contains("accepted 0 (0%)"), out);
                    assertTrue(out.contains("the package accepts no draft"), out);
                }
            }
        }
        // a program without draft entries
        ExportedModel plain =
                Qwen35HloExporter.export(c, new Qwen35HloExporter.Options(CONTEXT, 8, 1));
        try (Arena arena = Arena.ofShared();
                HloRunner runner = new InterpreterHloRunner(plain)) {
            Map<String, MemoryView<MemorySegment>> t =
                    LlmParity.checkpoint(plain.manifest().weights(), false, false, arena).tensors();
            runner.bindWeights(GgufWeights.of(t, GgufWeights.TIED_OUTPUT));
            HloLanguageModel<Qwen35.Configuration> hlo =
                    new HloLanguageModel<>(c, plain, runner, new Qwen35HloCheckpoints(c, true));
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            assertFalse(
                    HloCheckTool.checkSpeculation(
                            null,
                            hlo,
                            PROMPT,
                            new int[TOKENS],
                            3,
                            CONTEXT,
                            16,
                            "interpreter",
                            new PrintStream(bytes, true, StandardCharsets.UTF_8)));
            assertTrue(bytes.toString(StandardCharsets.UTF_8).contains("export with --draft D"));
        }
    }

    private static Constraints limit(Set<Integer> stops) {
        return new Constraints(TOKENS, Duration.ZERO, stops);
    }

    /** {@link #TOKENS} greedy tokens after the prompt, one decode call each. */
    private static int[] greedy(HloLanguageModel<?> model) {
        List<Integer> out = new ArrayList<>();
        try (HloLanguageModel.State state = model.newState(CONTEXT, 16)) {
            model.ingest(state, Batch.prefill(PROMPT));
            for (int i = 0; i < TOKENS; i++) {
                int token = Sampler.ARGMAX.sampleToken(model.logits(state, 0));
                out.add(token);
                model.ingest(state, Batch.step(token));
            }
        }
        return out.stream().mapToInt(Integer::intValue).toArray();
    }
}
