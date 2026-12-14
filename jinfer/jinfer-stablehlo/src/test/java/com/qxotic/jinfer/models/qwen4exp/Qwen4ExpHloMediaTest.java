package com.qxotic.jinfer.models.qwen4exp;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter.Mtp;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * TODO-qwen4exp P4.1: media rows ({@code embed_N}) on a program against {@code Qwen4Exp}: rows at
 * their 3D M-RoPE coordinates, the delta they leave, text after them at the shifted positions, QSA
 * pools whose first cell sits off its cache index (an image row) past the dense prefix, the PLE
 * hashing media rows as the image token, the draft block reading the rows as given; every state
 * slot after every step; checkpoints with a non-zero delta both ways.
 */
class Qwen4ExpHloMediaTest {

    private static final String P = "qwen4exp.";
    private static final int CONTEXT = 40;

    @TempDir Path dir;

    @Test
    void mediaRowsMatchTheJavaModel() throws IOException {
        check(false, InterpreterHloRunner::new);
    }

    @Test
    void mediaRowsWithTheDraftBlockMatchTheJavaModel() throws IOException {
        check(true, InterpreterHloRunner::new);
    }

    @Test
    void xla() throws IOException {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(true, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() throws IOException {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(true, m -> new IreeHloRunner(m, config));
    }

    private void check(boolean mtp, Function<ExportedModel, HloRunner> open) throws IOException {
        Builder metadata =
                Qwen4ExpHloParityTest.metadata().putInteger(P + "attention.indexer.head_count", 8);
        Qwen4Exp.Configuration c = Qwen4Exp.readConfiguration(metadata.build(), 64);
        Qwen4ExpHloExporter.Options o = new Qwen4ExpHloExporter.Options(CONTEXT, 8, 1).withMedia(4);
        if (mtp) {
            o = o.withMtp(new Mtp(true), 3);
        }
        ExportedModel exported = Qwen4ExpHloExporter.export(c, o);
        Hlo.assertVerifies(exported.program());
        Hlo.assertRoundTrips(exported.program());
        assertTrue(
                exported.manifest().entryPoints().stream()
                        .anyMatch(e -> e.kind() == EntryPoint.Kind.EMBED && e.rows() == 4));
        int dim = c.embeddingLength(), budget = c.indexerTopK() / c.poolSize();
        int[] ties = {0};
        String label;
        try (Arena arena = Arena.ofShared();
                HloRunner runner = open.apply(exported)) {
            label = "qwen4exp media" + (mtp ? " mtp " : " ") + runner.getClass().getSimpleName();
            Map<String, MemoryView<MemorySegment>> tensors =
                    Qwen4ExpTestGgufs.tensors(c, exported, mtp, arena);
            runner.bindWeights(GgufWeights.of(tensors, Qwen4ExpHloExporter.WEIGHT_FALLBACKS));
            Qwen4Exp model = new Qwen4Exp(c, null, Qwen4Exp.loadWeights(tensors, c));
            if (mtp) {
                Path sidecar = dir.resolve("mtp.gguf");
                Qwen4ExpTestGgufs.writeSidecar(metadata, c, true, tensors, sidecar);
                model = model.withSpeculation(sidecar, arena);
            }
            var memory = MemoryAllocators.ofArena(arena);
            Random random = new Random(42);
            try (Qwen4Exp.State state = model.newState(CONTEXT, 16)) {
                state.probe =
                        (name, layer, rows, row, width) -> {
                            if (name.equals("indexer_score") && width > budget) {
                                float[] sorted = Arrays.copyOf(state.score, width);
                                Arrays.sort(sorted);
                                if (sorted[width - budget] == sorted[width - budget - 1]) {
                                    ties[0]++;
                                }
                            }
                        };
                int[] prompt = {3, 1, 4, 1, 5, 9, 2, 6};
                model.ingest(state, Batch.prefill(prompt));
                compare(label + " prompt", c, model, state, runner.forward(prompt), runner);

                // an image: 2 x 3 patches at temporal 0, advancing the position by 3, not 6;
                // embed_4 reads it in two calls (4 + 2 padded)
                float[] image = LlmParity.gaussianRows(random, 6, dim);
                int[] grid = new int[6 * 3];
                for (int r = 0; r < 6; r++) {
                    grid[3 * r + 1] = r / 3;
                    grid[3 * r + 2] = r % 3;
                }
                MemoryView<MemorySegment> rows = Views.allocateF32(memory, 6, dim);
                Views.copyFromArray(rows, 0, image, 0, image.length, "image");
                model.ingest(
                        state,
                        Batch.embeddings(rows, 6, true, null, new Batch.Positions(3, grid, 3)));
                compare(label + " image", c, model, state, runner.embed(image, 6, grid, 3), runner);
                assertEquals(-3, state.ropeDelta, "the Java model's delta");

                // text across the dense prefix (19): pool 3 (cells 12..15) starts on an image row
                int[] text = {7, 2, 9, 5, 3, 5, 8, 9};
                model.ingest(state, Batch.prefill(text));
                compare(
                        label + " text after the image",
                        c,
                        model,
                        state,
                        runner.forward(text),
                        runner);

                // rows without positions: plain RoPE at the shifted position, delta unchanged
                float[] audio = LlmParity.gaussianRows(random, 3, dim);
                MemoryView<MemorySegment> a = Views.allocateF32(memory, 3, dim);
                Views.copyFromArray(a, 0, audio, 0, audio.length, "audio");
                model.ingest(state, Batch.embeddings(a, 3, true));
                compare(
                        label + " rows without positions",
                        c,
                        model,
                        state,
                        runner.embed(audio, 3, null, 3),
                        runner);
                for (int token : new int[] {11, 6, 59, 4, 2}) {
                    model.ingest(state, Batch.step(token));
                    compare(
                            label + " decode " + token,
                            c,
                            model,
                            state,
                            runner.forward(token),
                            runner);
                }
                if (mtp) { // drafting at the shifted positions, cells written as Java writes them
                    int[] candidates = {5, 0, 0, 0};
                    model.draft(state, 3, candidates);
                    assertArrayEquals(
                            Arrays.copyOfRange(candidates, 1, 4), runner.draft(5, 3), "drafts");
                }
                checkpoints(label, c, model, state, runner, arena, mtp);
            }
        }
        System.out.println(label + ": " + ties[0] + " selections with tied scores at the cut");
        assertEquals(0, ties[0], "tied indexer scores at the cut");
    }

    private static void compare(
            String label,
            Qwen4Exp.Configuration c,
            Qwen4Exp model,
            Qwen4Exp.State state,
            float[] actual,
            HloRunner runner) {
        float[] expected = logits(model, state);
        System.out.printf("%s: logits max abs err %.2e%n", label, Hlo.maxAbsErr(expected, actual));
        assertClose(expected, actual, 2e-3, 1e-3);
        assertEquals(state.position(), runner.position(), label + " position");
        Qwen4ExpHloParityTest.compareState(c, state, runner);
    }

    @SuppressWarnings("unchecked")
    private static float[] logits(Qwen4Exp model, Qwen4Exp.State state) {
        return Views.toFloatArray((MemoryView<MemorySegment>) model.logits(state, 0), "logits");
    }

    /**
     * A checkpoint with a non-zero delta and cells off their cache index moves both ways: Java → a
     * new sequence, which then reads text as the Java model does; that sequence → a new Java state,
     * which then reads the same.
     */
    private static void checkpoints(
            String label,
            Qwen4Exp.Configuration c,
            Qwen4Exp model,
            Qwen4Exp.State state,
            HloRunner runner,
            Arena arena,
            boolean mtp) {
        CheckpointCodec<Qwen4Exp.State> codec = model.checkpointCodec().orElseThrow();
        KvCheckpoints hlo = Qwen4ExpHloExporter.checkpoints(c, mtp ? new Mtp(true) : null, true);
        int p = state.position();
        assertEquals(codec.byteSize(p), hlo.byteSize(runner, p));
        MemorySegment blob = arena.allocate(codec.byteSize(p));
        codec.capture(state, 0, p, blob);

        HloRunner.Sequence original = runner.active();
        HloRunner.Sequence restored = runner.newSequence();
        runner.use(restored);
        hlo.restore(runner, 0, p, blob);
        runner.resumeAt(p);
        model.ingest(state, Batch.step(8));
        float[] expected = logits(model, state);
        float[] actual = runner.forward(8);
        System.out.printf(
                "%s, restored java -> hlo: max abs err %.2e%n",
                label, Hlo.maxAbsErr(expected, actual));
        assertClose(expected, actual, 2e-3, 1e-3);

        MemorySegment back = arena.allocate(codec.byteSize(p + 1));
        hlo.capture(runner, 0, p + 1, back);
        try (Qwen4Exp.State other = model.newState(CONTEXT, 16)) {
            codec.restore(other, 0, p + 1, back);
            other.resumeAt(p + 1);
            assertEquals(state.ropeDelta, other.ropeDelta, label + " delta hlo -> java");
            model.ingest(state, Batch.step(4));
            model.ingest(other, Batch.step(4));
            float[] a = logits(model, state), b = logits(model, other);
            System.out.printf(
                    "%s, restored hlo -> java: max abs err %.2e%n", label, Hlo.maxAbsErr(a, b));
            assertClose(a, b, 2e-3, 1e-3);
        }
        runner.use(original);
        restored.close();
    }
}
