package com.qxotic.jinfer.models.qwen35;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloCheckpoints;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter.Mtp;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jinfer.stablehlo.serve.HloLanguageModel;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Media rows in a Qwen3.5 program ({@link Qwen35HloExporter.Options#withMedia}): {@code embed_N}
 * entries read encoder rows as {@code Qwen35.forwardMedia} does, with M-RoPE coordinates per
 * section and the RoPE delta ({@code State.ropeDelta}) as a state slot, so the text read after an
 * image is rotated at the shifted positions. Checked against the Java model: logits after every
 * batch (text, media with and without positions, a block split over two entries, decode), the
 * delta, MTP drafts after media, checkpoints both ways with a non-zero delta, and the same through
 * {@link HloLanguageModel}.
 */
class Qwen35HloMediaTest {

    private static final int CONTEXT = 48;
    private static final int[] PROMPT = {3, 1, 4, 1, 5};

    /**
     * {@link Qwen35HloMtpTest#config} with 4 RoPE lanes in three M-RoPE sections (lanes 0, 3:
     * temporal, 1: height, 2: width), so every coordinate shows in the logits.
     */
    static Qwen35.Configuration config(int experts, int used, int expertFfn, int shared) {
        return new Qwen35.Configuration(
                16,
                4,
                1,
                4,
                2,
                8,
                32,
                64,
                1e-6f,
                10_000f,
                8,
                new int[] {1, 1, 1},
                24,
                new boolean[] {false, true, false, true, true},
                16,
                2,
                4,
                4,
                4,
                experts,
                used,
                expertFfn,
                shared,
                true);
    }

    private static Qwen35HloExporter.Options options(boolean mtp) {
        Qwen35HloExporter.Options o = new Qwen35HloExporter.Options(CONTEXT, 8, 1).withMedia(4);
        return mtp ? o.withMtp(Mtp.OWN, 3) : o;
    }

    @Test
    void interpreter() {
        check(config(0, 0, 0, 0), false, InterpreterHloRunner::new);
        check(config(0, 0, 0, 0), true, InterpreterHloRunner::new);
        check(config(8, 2, 12, 10), true, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(config(0, 0, 0, 0), true, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        check(config(8, 2, 12, 10), true, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(config(0, 0, 0, 0), true, m -> new IreeHloRunner(m, config));
    }

    @Test
    void manifestAndRefusals() {
        Qwen35.Configuration c = config(0, 0, 0, 0);
        ExportedModel e = Qwen35HloExporter.export(c, options(false));
        assertEquals(
                List.of("prefill_8", "decode", "embed_4"),
                e.manifest().entryPoints().stream().map(EntryPoint::function).toList());
        assertEquals(EntryPoint.Kind.EMBED, e.manifest().entryPoints().get(2).kind());
        assertEquals(Qwen35HloExporter.ROPE_DELTA, e.manifest().state().getLast().name());
        try (HloRunner r = new InterpreterHloRunner(e)) {
            assertArrayEquals(new int[] {16, 3}, r.embedShape());
            assertThrows(
                    IllegalArgumentException.class,
                    () -> r.embed(new float[15], 1, null, 1)); // not a row of 16
            assertThrows(
                    IllegalArgumentException.class,
                    () -> r.embed(new float[16], 1, new int[2], 1)); // 2 coordinates, not 3
        }
        // without media: no embed entry, no delta slot, a checked zero delta in checkpoints
        ExportedModel text =
                Qwen35HloExporter.export(c, new Qwen35HloExporter.Options(CONTEXT, 8, 1));
        try (HloRunner r = new InterpreterHloRunner(text)) {
            assertEquals(null, r.embedShape());
            assertThrows(
                    UnsupportedOperationException.class, () -> r.embed(new float[16], 1, null, 1));
        }
        assertEquals(
                false,
                text.manifest().state().stream()
                        .anyMatch(s -> s.name().equals(Qwen35HloExporter.ROPE_DELTA)));
    }

    private static void check(
            Qwen35.Configuration c, boolean mtp, Function<ExportedModel, HloRunner> open) {
        ExportedModel exported = Qwen35HloExporter.export(c, options(mtp));
        Hlo.assertVerifies(exported.program());
        Hlo.assertRoundTrips(exported.program());
        int dim = c.embeddingLength();
        try (Arena arena = Arena.ofShared();
                HloRunner runner = open.apply(exported)) {
            String label =
                    (c.expertCount() > 0 ? "moe" : "dense")
                            + (mtp ? " mtp " : " ")
                            + runner.getClass().getSimpleName();
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            // the Java model loads the MTP layer whether or not the program has it
            List<Slot> slots = Qwen35HloExporter.export(c, options(true)).manifest().weights();
            Map<String, MemoryView<MemorySegment>> tensors =
                    LlmParity.checkpoint(slots, false, false, arena).tensors();
            runner.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
            Qwen35 model = new Qwen35(c, null, Qwen35.loadWeights(tensors, c));
            Qwen35.State state = model.newState(CONTEXT, 16);
            Random random = new Random(42);

            model.ingest(state, Batch.prefill(PROMPT));
            compare(label + " prompt", model, state, runner.forward(PROMPT), runner);

            // an image: 2 x 3 patches at temporal 0, advancing the position by 3, not 6;
            // embed_4 reads it in two calls (4 + 2 padded)
            float[] image = rows(random, 6, dim);
            int[] grid = new int[6 * 3];
            for (int r = 0; r < 6; r++) {
                grid[3 * r + 1] = r / 3;
                grid[3 * r + 2] = r % 3;
            }
            Batch.Positions positions = new Batch.Positions(3, grid, 3);
            model.ingest(
                    state, Batch.embeddings(view(memory, image, 6, dim), 6, true, null, positions));
            compare(label + " image", model, state, runner.embed(image, 6, grid, 3), runner);
            assertEquals(-3, state.ropeDelta, "the Java model's delta");

            int[] text = {7, 2, 9};
            model.ingest(state, Batch.prefill(text));
            compare(label + " text after the image", model, state, runner.forward(text), runner);

            // media rows without positions: plain RoPE at the shifted position, delta unchanged
            float[] audio = rows(random, 3, dim);
            model.ingest(state, Batch.embeddings(view(memory, audio, 3, dim), 3, true));
            compare(
                    label + " rows without positions",
                    model,
                    state,
                    runner.embed(audio, 3, null, 3),
                    runner);
            for (int token : new int[] {11, 6}) {
                model.ingest(state, Batch.step(token));
                compare(label + " decode " + token, model, state, runner.forward(token), runner);
            }

            if (mtp) {
                // drafting uses the shifted RoPE positions too
                int[] candidates = {5, 0, 0, 0};
                model.draft(state, 3, candidates);
                assertArrayEquals(
                        Arrays.copyOfRange(candidates, 1, 4),
                        runner.draft(5, 3),
                        label + " drafts");
            }
            checkpoints(label, c, model, state, runner, arena, mtp);
            languageModel(label, c, model, exported, runner, arena, mtp);
        }
    }

    /**
     * A checkpoint with a non-zero delta moves both ways: Java → a new sequence, which then reads
     * text as the Java model does; that sequence → a new Java state, which then reads the same.
     */
    private static void checkpoints(
            String label,
            Qwen35.Configuration c,
            Qwen35 model,
            Qwen35.State state,
            HloRunner runner,
            Arena arena,
            boolean mtp) {
        CheckpointCodec<Qwen35.State> codec = model.checkpointCodec().orElseThrow();
        Qwen35HloCheckpoints hlo = new Qwen35HloCheckpoints(c, mtp, true);
        int p = state.position();
        assertEquals(codec.byteSize(p), hlo.byteSize(p));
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
                "qwen35 media %s, restored java -> hlo: max abs err %.2e%n",
                label, Hlo.maxAbsErr(expected, actual));
        assertClose(expected, actual, 1.5e-3, 1e-3);

        MemorySegment back = arena.allocate(codec.byteSize(p + 1));
        hlo.capture(runner, 0, p + 1, back);
        Qwen35.State other = model.newState(CONTEXT, 16);
        codec.restore(other, 0, p + 1, back);
        other.resumeAt(p + 1);
        assertEquals(state.ropeDelta, other.ropeDelta, label + " delta hlo -> java");
        model.ingest(state, Batch.step(4));
        model.ingest(other, Batch.step(4));
        assertClose(logits(model, state), logits(model, other), 1.5e-3, 1e-3);
        runner.use(original);
        restored.close();
    }

    /** {@link HloLanguageModel#ingest} of embedding batches, against the Java model. */
    private static void languageModel(
            String label,
            Qwen35.Configuration c,
            Qwen35 model,
            ExportedModel exported,
            HloRunner runner,
            Arena arena,
            boolean mtp) {
        int dim = c.embeddingLength();
        MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
        HloLanguageModel<Qwen35.Configuration> hlo =
                new HloLanguageModel<>(c, exported, runner, new Qwen35HloCheckpoints(c, mtp, true));
        HloLanguageModel.State hs = hlo.newState(CONTEXT, 16);
        Qwen35.State js = model.newState(CONTEXT, 16);
        float[] image = rows(new Random(7), 5, dim);
        int[] grid = new int[5 * 3];
        for (int r = 0; r < 5; r++) {
            grid[3 * r] = r / 4; // two temporal frames
            grid[3 * r + 2] = r % 4;
        }
        List<Batch> batches =
                List.of(
                        Batch.prefill(PROMPT),
                        Batch.embeddings(
                                view(memory, image, 5, dim),
                                5,
                                true,
                                null,
                                new Batch.Positions(3, grid, 2)),
                        Batch.prefill(new int[] {9, 9}),
                        Batch.step(3));
        for (Batch batch : batches) {
            model.ingest(js, batch);
            hlo.ingest(hs, batch);
            float[] expected = logits(model, js);
            float[] actual = Views.toFloatArray(castF32(hlo.logits(hs, 0)), "logits");
            assertClose(expected, actual, 1.5e-3, 1e-3);
            assertEquals(js.position(), hs.position());
        }
        System.out.printf("qwen35 media %s: HloLanguageModel agrees%n", label);
        hs.close();
    }

    @SuppressWarnings("unchecked")
    private static MemoryView<MemorySegment> castF32(MemoryView<?> v) {
        return (MemoryView<MemorySegment>) v;
    }

    private static void compare(
            String label, Qwen35 model, Qwen35.State state, float[] actual, HloRunner runner) {
        float[] expected = logits(model, state);
        System.out.printf(
                "qwen35 media %s at %d: logits max abs err %.2e%n",
                label, state.position(), Hlo.maxAbsErr(expected, actual));
        assertClose(expected, actual, 1.5e-3, 1e-3);
        assertEquals(state.position(), runner.position(), label + " position");
        int slot = runner.manifest().state().size() - 1;
        try (Arena arena = Arena.ofConfined()) {
            int delta =
                    runner.readState(slot, arena)
                            .get(java.lang.foreign.ValueLayout.JAVA_INT_UNALIGNED, 0);
            assertEquals(state.ropeDelta, delta, label + " delta");
        }
    }

    private static float[] rows(Random random, int count, int dim) {
        float[] v = new float[count * dim];
        for (int i = 0; i < v.length; i++) {
            v[i] = (float) random.nextGaussian();
        }
        return v;
    }

    private static MemoryView<MemorySegment> view(
            MemoryAllocator<MemorySegment> memory, float[] values, int count, int dim) {
        MemoryView<MemorySegment> v = Views.allocateF32(memory, count, dim);
        Views.copyFromArray(v, 0, values, 0, values.length, "rows");
        return v;
    }

    @SuppressWarnings("unchecked")
    private static float[] logits(Qwen35 model, Qwen35.State state) {
        return Views.toFloatArray((MemoryView<MemorySegment>) model.logits(state, 0), "logits");
    }
}
