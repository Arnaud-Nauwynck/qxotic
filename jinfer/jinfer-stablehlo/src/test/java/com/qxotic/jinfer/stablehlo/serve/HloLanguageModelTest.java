package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import com.qxotic.toknroll.Tokenizer;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Plan §5 / study §6: a GGUF loaded through {@code Models.load} with {@link HloModelProvider} on
 * ({@code jinfer.hlo.backend=interpreter}) is an {@link HloLanguageModel} that the jinfer API
 * drives like the Java model: same logits per call, several states at once, scoring, reset, resume.
 */
class HloLanguageModelTest {

    private static final int CONTEXT = 32;
    private static final double TOL = 3e-4;

    @TempDir Path dir;
    private Path file;
    private Llama.Configuration config;
    private Tokenizer tokenizer;

    @BeforeEach
    void writeModel() throws Exception {
        config = SyntheticLlamaGguf.config(2);
        file = dir.resolve("synthetic-llama.gguf");
        SyntheticLlamaGguf.write(config, 11, file);
        tokenizer = SyntheticLlamaGguf.tokenizer(config.vocabularySize());
    }

    @AfterEach
    void clearSettings() {
        for (String k :
                new String[] {
                    "jinfer.hlo.backend",
                    "jinfer.hlo.context",
                    "jinfer.hlo.prefill",
                    "jinfer.hlo.weights",
                    "jinfer.hlo.cache",
                    "jinfer.hlo.packages"
                }) {
            System.clearProperty(k);
        }
    }

    private LoadedModel<?> loadHlo(Arena arena) throws Exception {
        return loadHlo(arena, "interpreter");
    }

    private LoadedModel<?> loadHlo(Arena arena, String backend) throws Exception {
        System.setProperty("jinfer.hlo.backend", backend);
        System.setProperty("jinfer.hlo.cache", "none");
        System.setProperty("jinfer.hlo.packages", "none");
        System.setProperty("jinfer.hlo.context", String.valueOf(CONTEXT));
        System.setProperty("jinfer.hlo.prefill", "8");
        return Models.load(file, arena, Map.of(), tokenizer);
    }

    @SuppressWarnings("unchecked")
    private static float[] logits(LanguageModel<?, ?, ?> m, ContextState s, int output) {
        return Views.toFloatArray(
                (MemoryView<MemorySegment>)
                        ((LanguageModel<?, ?, ContextState>) m).logits(s, output),
                "logits");
    }

    @SuppressWarnings("unchecked")
    private static void ingest(LanguageModel<?, ?, ?> m, ContextState s, Batch b) {
        ((LanguageModel<?, ?, ContextState>) m).ingest(s, b);
    }

    private static Batch read(int[] tokens) {
        return tokens.length == 1 ? Batch.step(tokens[0]) : Batch.prefill(tokens);
    }

    private static void assertClose(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what);
        double err = 0;
        for (int i = 0; i < expected.length; i++) {
            err = Math.max(err, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(err < TOL, what + ": max abs err " + err);
    }

    @Test
    void offByDefault() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            LoadedModel<?> bundled = Models.load(file, arena, Map.of(), tokenizer);
            assertInstanceOf(Llama.class, bundled.model());
        }
    }

    @Test
    void servesTheExportedProgramLikeTheJavaModel() throws Exception {
        servesLikeTheJavaModel("interpreter", InterpreterHloRunner.class);
    }

    @Test
    void servesOnXla() throws Exception {
        assumeTrue(XlaPlugin.configured(XlaConfig.fromEnvironment()).isPresent(), "no PJRT plugin");
        servesLikeTheJavaModel("xla", XlaHloRunner.class);
    }

    @Test
    void servesOnIree() throws Exception {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        servesLikeTheJavaModel("iree", IreeHloRunner.class);
    }

    private void servesLikeTheJavaModel(String backend, Class<?> runnerClass) throws Exception {
        try (Arena arena = Arena.ofShared()) {
            LoadedModel<?> java = Models.load(file, arena, Map.of(), tokenizer);
            LoadedModel<?> hlo = loadHlo(arena, backend);
            HloLanguageModel<?> model = assertInstanceOf(HloLanguageModel.class, hlo.model());
            assertInstanceOf(runnerClass, model.runner());
            assertEquals(java.stopTokens(), hlo.stopTokens());
            assertEquals(java.seed(), hlo.seed());
            assertEquals(java.chatTemplateSource(), hlo.chatTemplateSource());
            assertEquals(config.vocabularySize(), model.configuration().vocabularySize());
            Llama reference = (Llama) java.model();

            // two contexts read interleaved: each matches its own Java state
            int[][] a = {{3, 1, 4, 1, 5, 9, 2, 6}, {5, 3}, {5}, {8}, {9, 7, 9}};
            int[][] b = {{2, 7, 1, 8}, {2, 8, 1, 8, 2, 8}, {4}, {5, 9}};
            try (ContextState ja = reference.newState(CONTEXT, 16);
                    ContextState jb = reference.newState(CONTEXT, 16);
                    ContextState ha = model.newState(CONTEXT, 16);
                    ContextState hb = model.newState(CONTEXT, 16)) {
                for (int i = 0; i < Math.max(a.length, b.length); i++) {
                    if (i < a.length) {
                        ingest(reference, ja, read(a[i]));
                        ingest(model, ha, read(a[i]));
                        assertClose(logits(reference, ja, 0), logits(model, ha, 0), "a" + i);
                        assertEquals(ja.position(), ha.position());
                    }
                    if (i < b.length) {
                        ingest(reference, jb, read(b[i]));
                        ingest(model, hb, read(b[i]));
                        assertClose(logits(reference, jb, 0), logits(model, hb, 0), "b" + i);
                    }
                }

                // resume an earlier prefix (linear KV: positions past it are overwritten)
                ja.resumeAt(5);
                ha.resumeAt(5);
                ingest(reference, ja, read(new int[] {7, 7}));
                ingest(model, ha, read(new int[] {7, 7}));
                assertClose(logits(reference, ja, 0), logits(model, ha, 0), "resumed");

                // reset: a fresh context gives the first logits again
                float[] first = null;
                for (int round = 0; round < 2; round++) {
                    hb.reset();
                    assertEquals(0, hb.position());
                    ingest(model, hb, read(b[0]));
                    float[] l = logits(model, hb, 0);
                    if (first == null) {
                        first = l;
                    } else {
                        assertArrayEquals(first, l, 0f, "reset");
                    }
                }
            }
        }
    }

    /**
     * The codec (prompt caches): checkpoints move Java → program, program → Java, and between two
     * states of the program (sequence switching), in the Java codec's byte layout.
     */
    @Test
    @SuppressWarnings("unchecked")
    void checkpointsMoveBothWays() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            Llama reference = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            HloLanguageModel<?> model = (HloLanguageModel<?>) loadHlo(arena).model();
            CheckpointCodec<ContextState> java =
                    (CheckpointCodec<ContextState>)
                            (CheckpointCodec<?>) reference.checkpointCodec().orElseThrow();
            CheckpointCodec<ContextState> hlo =
                    (CheckpointCodec<ContextState>)
                            (CheckpointCodec<?>) model.checkpointCodec().orElseThrow();
            int[] prompt = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3};
            int[] next = {5, 8, 9};
            int p = prompt.length;
            for (int n : new int[] {0, 1, p, CONTEXT}) {
                assertEquals(java.byteSize(n), hlo.byteSize(n), "positions " + n);
            }
            MemorySegment blob = arena.allocate(java.byteSize(p));
            try (ContextState j = reference.newState(CONTEXT, 16);
                    ContextState h = model.newState(CONTEXT, 16);
                    ContextState other = model.newState(CONTEXT, 16)) {
                // Java -> program
                ingest(reference, j, Batch.prefill(prompt));
                java.capture(j, 0, p, blob);
                ingest(model, other, Batch.prefill(new int[] {7, 7, 7})); // another sequence
                hlo.restore(h, 0, p, blob);
                h.resumeAt(p);
                for (int t : next) {
                    ingest(reference, j, Batch.step(t));
                    ingest(model, h, Batch.step(t));
                    assertClose(logits(reference, j, 0), logits(model, h, 0), "java -> hlo " + t);
                }

                // program -> program (other sequence) and program -> Java
                MemorySegment blob2 = arena.allocate(hlo.byteSize(p + next.length));
                hlo.capture(h, 0, p + next.length, blob2);
                other.reset();
                hlo.restore(other, 0, p + next.length, blob2);
                other.resumeAt(p + next.length);
                try (ContextState restored = reference.newState(CONTEXT, 16)) {
                    java.restore(restored, 0, p + next.length, blob2);
                    restored.resumeAt(p + next.length);
                    for (int t : new int[] {2, 7}) {
                        ingest(model, h, Batch.step(t));
                        ingest(model, other, Batch.step(t));
                        ingest(reference, restored, Batch.step(t));
                        float[] expected = logits(model, h, 0);
                        assertArrayEquals(expected, logits(model, other, 0), 0f, "hlo -> hlo");
                        assertClose(logits(reference, restored, 0), expected, "hlo -> java " + t);
                    }
                }

                // a suffix span [from, to) on top of a restored prefix
                MemorySegment suffix = arena.allocate(hlo.byteSize(2));
                hlo.capture(h, p + next.length, p + next.length + 2, suffix);
                try (ContextState s = model.newState(CONTEXT, 16)) {
                    hlo.restore(s, 0, p + next.length, blob2);
                    hlo.restore(s, p + next.length, p + next.length + 2, suffix);
                    s.resumeAt(p + next.length + 2);
                    ingest(model, h, Batch.step(4));
                    ingest(model, s, Batch.step(4));
                    assertArrayEquals(logits(model, h, 0), logits(model, s, 0), 0f, "suffix");
                }
            }
        }
    }

    /** Outputs.ALL keeps every row: the same logits as reading the tokens one by one. */
    @Test
    void scoringRetainsEveryRow() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            Llama reference = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            HloLanguageModel<?> model = (HloLanguageModel<?>) loadHlo(arena).model();
            int[] span = {4, 8, 15, 16, 23, 42};
            try (ContextState j = reference.newState(CONTEXT, 16);
                    ContextState h = model.newState(CONTEXT, 16)) {
                ingest(model, h, Batch.score(span));
                assertEquals(span.length, h.outputCount());
                for (int i = 0; i < span.length; i++) {
                    ingest(reference, j, Batch.step(span[i]));
                    assertClose(logits(reference, j, 0), logits(model, h, i), "row " + i);
                }
                assertClose(
                        logits(model, h, span.length - 1),
                        logits(model, h, span.length - 1),
                        "borrowed view");
            }
        }
    }

    @Test
    void refusesWhatTheProgramCannotRead() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            HloLanguageModel<?> model = (HloLanguageModel<?>) loadHlo(arena).model();
            assertThrows(IllegalArgumentException.class, () -> model.newState(CONTEXT + 1, 8));
            try (ContextState s = model.newState(8, 4)) {
                assertThrows(
                        IllegalArgumentException.class,
                        () -> ingest(model, s, Batch.prefill(new int[] {1, 2, 3, 4, 5})));
                ingest(model, s, Batch.prefill(new int[] {1, 2, 3, 4}));
                ingest(model, s, Batch.prefill(new int[] {1, 2, 3, 4}));
                assertThrows(
                        IllegalArgumentException.class,
                        () -> ingest(model, s, Batch.step(1)),
                        "context full");
                assertThrows(
                        IllegalArgumentException.class,
                        () -> ingest(model, s, Batch.step(config.vocabularySize())));
                assertEquals(8, s.position());
            }
            // a closed state's sequence is freed; new states still work
            ContextState closed = model.newState(CONTEXT, 8);
            closed.close();
            try (ContextState s = model.newState(CONTEXT, 8)) {
                ingest(model, s, Batch.prefill(new int[] {1, 2, 3}));
                assertEquals(3, s.position());
            }
        }
    }

    @Test
    void settingsParse() {
        System.setProperty("jinfer.hlo.context", "2048");
        System.setProperty("jinfer.hlo.prefill", "16, 64,1");
        System.setProperty("jinfer.hlo.weights", "raw");
        HloExports.Settings s = HloModelProvider.settings();
        assertEquals(2048, s.contextCapacity());
        assertEquals("[1, 16, 64]", Arrays.toString(s.rowCounts()));
        assertEquals(HloExports.WeightMode.RAW, s.weights());
        if (HloModelProvider.backend() == null) {
            assertTrue(new HloModelProvider().architectures().isEmpty(), "off by default");
        }
    }
}
