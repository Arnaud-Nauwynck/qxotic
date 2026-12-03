package com.qxotic.jinfer.models.qwen35;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Ops;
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
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jinfer.stablehlo.testing.LlmParity;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Qwen3.5's MTP layer in the program ({@link Qwen35HloExporter.Options#withMtp}): after every
 * forward the MTP layer's KV rows and pending hidden row match the Java model's ({@code
 * synchronizeMtp}); {@code draft_D} drafts the tokens {@code Qwen35.draft} drafts; {@code score_T}
 * returns the logits {@code logitsAll} returns for a verification block; and checkpoints carry the
 * MTP state both ways, so drafting continues alike after a restore.
 */
class Qwen35HloMtpTest {

    private static final int CONTEXT = 32;
    private static final int[] PROMPT = {3, 1, 4, 1, 5};

    /** Qwen3.5's parity configuration plus an MTP layer (stored layer 4, full attention). */
    static Qwen35.Configuration config(int experts, int used, int expertFfn, int shared) {
        return new Qwen35.Configuration(
                16,
                4,
                1,
                4,
                2,
                8,
                32,
                32,
                1e-6f,
                10_000f,
                4,
                new int[] {2, 0, 0},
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

    private static Qwen35HloExporter.Options options(Mtp mtp) {
        return new Qwen35HloExporter.Options(CONTEXT, 8, 1).withMtp(mtp, 1, 3).withScoreRows(4);
    }

    @Test
    void interpreter() {
        check(config(0, 0, 0, 0), Mtp.OWN, InterpreterHloRunner::new);
        // the checkpoint shares the trunk's embedding, final norm and head
        check(config(0, 0, 0, 0), new Mtp(false, false, false), InterpreterHloRunner::new);
        check(config(8, 2, 12, 10), Mtp.OWN, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(config(0, 0, 0, 0), Mtp.OWN, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        check(
                config(8, 2, 12, 10),
                Mtp.OWN,
                m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(config(0, 0, 0, 0), Mtp.OWN, m -> new IreeHloRunner(m, config));
    }

    @Test
    void manifestNamesTheEntryKinds() {
        ExportedModel e = Qwen35HloExporter.export(config(0, 0, 0, 0), options(Mtp.OWN));
        assertEquals(
                List.of("prefill_8", "decode", "score_4", "draft_1", "draft_3"),
                e.manifest().entryPoints().stream().map(EntryPoint::function).toList());
        assertEquals(
                List.of(EntryPoint.Kind.SCORE),
                e.manifest().entries(EntryPoint.Kind.SCORE).stream()
                        .map(EntryPoint::kind)
                        .toList());
        assertEquals("mtp_hidden", e.manifest().state().getLast().name());
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        new Qwen35HloExporter.Options(CONTEXT, 8, 1)
                                .withMtp(null, 3)); // drafting needs the MTP layer
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Qwen35HloExporter.export(
                                Qwen35HloParityTest.config(), options(Mtp.OWN))); // no nextn layer
    }

    /**
     * A package keeps the entry kinds and the MTP checkpoint parts; the program read back drafts
     * and scores bit-identically to the one written.
     */
    @Test
    void packageKeepsEntryKindsAndMtpLayout(
            @org.junit.jupiter.api.io.TempDir java.nio.file.Path dir) throws Exception {
        Qwen35.Configuration c = config(0, 0, 0, 0);
        ExportedModel exported = Qwen35HloExporter.export(c, options(Mtp.OWN));
        var layout = new Qwen35HloCheckpoints(c, true).layout();
        new com.qxotic.jinfer.stablehlo.program.ProgramPackage(
                        "k",
                        exported,
                        c.vocabularySize(),
                        c.maxContextLength(),
                        GgufWeights.TIED_OUTPUT,
                        java.util.Optional.of(layout))
                .write(dir.resolve("p"));
        var read = com.qxotic.jinfer.stablehlo.program.ProgramPackage.read(dir.resolve("p"));
        assertEquals(exported.manifest().entryPoints(), read.model().manifest().entryPoints());
        assertEquals(exported.manifest().state(), read.model().manifest().state());
        assertEquals(layout.parts(), read.checkpoints().orElseThrow().parts());
        assertTrue(
                layout.parts()
                        .contains(
                                new com.qxotic.jinfer.stablehlo.program.KvCheckpoints.Part.Whole(
                                        Qwen35HloExporter.MTP_HIDDEN)));
        try (Arena arena = Arena.ofShared();
                HloRunner a = new InterpreterHloRunner(exported);
                HloRunner b = new InterpreterHloRunner(read.model())) {
            var tensors =
                    LlmParity.checkpoint(exported.manifest().weights(), false, false, arena)
                            .tensors();
            for (HloRunner r : List.of(a, b)) {
                r.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
                r.forward(PROMPT);
            }
            assertArrayEquals(a.draft(7, 3), b.draft(7, 3));
            assertArrayEquals(a.score(7, 8, 9), b.score(7, 8, 9));
        }
    }

    private static void check(
            Qwen35.Configuration c, Mtp mtp, Function<ExportedModel, HloRunner> open) {
        ExportedModel exported = Qwen35HloExporter.export(c, options(mtp));
        Hlo.assertVerifies(exported.program());
        Hlo.assertRoundTrips(exported.program());
        int vocab = c.vocabularySize();
        try (Arena arena = Arena.ofShared();
                HloRunner runner = open.apply(exported)) {
            String label =
                    (c.expertCount() > 0 ? "moe" : "dense")
                            + (mtp.ownHead() ? "" : " shared head")
                            + " "
                            + runner.getClass().getSimpleName();
            var memory = com.qxotic.jota.memory.MemoryAllocators.ofArena(arena);
            List<Slot> slots = exported.manifest().weights();
            Map<String, MemoryView<MemorySegment>> tensors =
                    LlmParity.checkpoint(slots, false, false, arena).tensors();
            if (!mtp.ownHead()) {
                String p = "blk." + c.numberOfLayers() + ".nextn.";
                for (String name :
                        List.of("embed_tokens", "shared_head_norm", "shared_head_head")) {
                    assertEquals(null, tensors.get(p + name + ".weight"));
                }
            }
            runner.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
            Qwen35 model = new Qwen35(c, null, Qwen35.loadWeights(tensors, c));
            Qwen35.State state = model.newState(CONTEXT, 16);

            model.ingest(state, Batch.prefill(PROMPT));
            float[] expected = logits(model, state);
            float[] actual = runner.forward(PROMPT);
            assertClose(expected, actual, 1.5e-3, 1e-3);
            compareMtp(label + " after the prompt", c, state, runner, runner.position());

            int seed = argmax(expected);
            for (int round = 0; round < 3; round++) {
                int pos = runner.position();
                int[] candidates = new int[4];
                candidates[0] = seed;
                model.draft(state, 3, candidates);
                int[] drafted = runner.draft(seed, 3);
                System.out.printf(
                        "qwen35 mtp %s, round %d at %d: java drafts %s, program drafts %s%n",
                        label,
                        round,
                        pos,
                        Arrays.toString(Arrays.copyOfRange(candidates, 1, 4)),
                        Arrays.toString(drafted));
                assertArrayEquals(Arrays.copyOfRange(candidates, 1, 4), drafted, label);
                assertEquals(pos, runner.position(), "drafting does not move the position");
                compareMtp(label + " after drafting", c, state, runner, pos + 3);
                // a shallower draft through draft_1, and through draft_3's first two tokens
                assertArrayEquals(Arrays.copyOf(drafted, 1), runner.draft(seed, 1));
                assertArrayEquals(Arrays.copyOf(drafted, 2), runner.draft(seed, 2));

                // verification: the logits of every row of the block
                model.ingest(state, Batch.score(candidates));
                MemoryView<MemorySegment> all = Views.allocateF32(memory, 4, vocab);
                model.logitsAll(state, all);
                float[] verified = runner.score(candidates);
                System.out.printf(
                        "qwen35 mtp %s, score of 4 at %d: logits max abs err %.2e%n",
                        label, pos, Hlo.maxAbsErr(Views.toFloatArray(all, "all"), verified));
                assertClose(Views.toFloatArray(all, "all"), verified, 1.5e-3, 1e-3);
                compareMtp(label + " after scoring", c, state, runner, pos + 4);
                seed = argmax(Arrays.copyOfRange(verified, 3 * vocab, 4 * vocab));
            }

            // a score longer than the largest score entry: 4 + 2 (padded)
            int[] six = {7, 2, 9, 4, 4, 1};
            model.ingest(state, Batch.score(six));
            MemoryView<MemorySegment> all = Views.allocateF32(memory, 6, vocab);
            model.logitsAll(state, all);
            assertClose(Views.toFloatArray(all, "all"), runner.score(six), 1.5e-3, 1e-3);
            compareMtp(label + " after a split score", c, state, runner, runner.position());

            checkpoints(label, c, model, state, runner, arena);
        }
    }

    /**
     * The MTP state moves with a checkpoint (Java → a new runner sequence, that sequence → a new
     * Java state): drafting from both sides afterwards gives the same tokens.
     */
    private static void checkpoints(
            String label,
            Qwen35.Configuration c,
            Qwen35 model,
            Qwen35.State state,
            HloRunner runner,
            Arena arena) {
        CheckpointCodec<Qwen35.State> codec = model.checkpointCodec().orElseThrow();
        Qwen35HloCheckpoints hlo = new Qwen35HloCheckpoints(c, true);
        int p = state.position();
        assertEquals(codec.byteSize(p), hlo.byteSize(p));
        MemorySegment blob = arena.allocate(codec.byteSize(p));
        codec.capture(state, 0, p, blob);

        HloRunner.Sequence original = runner.active();
        HloRunner.Sequence restored = runner.newSequence();
        runner.use(restored);
        hlo.restore(runner, 0, p, blob);
        runner.resumeAt(p);
        int seed = 11;
        int[] candidates = {seed, 0, 0, 0};
        model.draft(state, 3, candidates);
        assertArrayEquals(
                Arrays.copyOfRange(candidates, 1, 4),
                runner.draft(seed, 3),
                label + " java -> hlo");
        compareMtp(label + " restored", c, state, runner, p + 3);

        blob.fill((byte) 0);
        hlo.capture(runner, 0, p, blob);
        Qwen35.State back = model.newState(CONTEXT, 16);
        codec.restore(back, 0, p, blob);
        back.resumeAt(p);
        int[] again = {seed, 0, 0, 0};
        model.draft(back, 3, again);
        assertArrayEquals(candidates, again, label + " hlo -> java");
        runner.use(original);
        restored.close();
    }

    /**
     * The MTP layer's K and V rows {@code [0, rows)} and its pending hidden row, Java vs program.
     */
    private static void compareMtp(
            String label, Qwen35.Configuration c, Qwen35.State state, HloRunner runner, int rows) {
        List<Slot> slots = runner.manifest().state();
        List<float[]> hlo = runner.state();
        int l = c.numberOfLayers();
        int kvDim = c.numberOfKeyValueHeads() * c.headSize();
        int keys = index(slots, "blk." + l + ".key_cache");
        int values = index(slots, "blk." + l + ".value_cache");
        int n = rows * kvDim;
        assertClose(
                Arrays.copyOf(Hlo.f16ToFloats(state.keyCache[l]), n),
                Arrays.copyOf(hlo.get(keys), n),
                2e-3,
                2e-3);
        assertClose(
                Arrays.copyOf(Hlo.f16ToFloats(state.valueCache[l]), n),
                Arrays.copyOf(hlo.get(values), n),
                2e-3,
                2e-3);
        float[] hidden = Views.toFloatArray(state.pendingHidden, "pendingHidden");
        float[] actual = hlo.get(index(slots, Qwen35HloExporter.MTP_HIDDEN));
        System.out.printf(
                "qwen35 mtp %s: hidden max abs err %.2e%n", label, Hlo.maxAbsErr(hidden, actual));
        assertClose(hidden, actual, 1e-3, 1e-3);
    }

    private static int index(List<Slot> slots, String name) {
        for (int i = 0; i < slots.size(); i++) {
            if (slots.get(i).name().equals(name)) {
                return i;
            }
        }
        throw new AssertionError("no state slot " + name);
    }

    @SuppressWarnings("unchecked")
    private static float[] logits(Qwen35 model, Qwen35.State state) {
        return Views.toFloatArray((MemoryView<MemorySegment>) model.logits(state, 0), "logits");
    }

    private static int argmax(float[] logits) {
        return Ops.argmax(
                Views.fromFloatArray(
                        com.qxotic.jota.memory.MemoryAllocators.ofArena(Arena.ofAuto()), logits),
                0,
                logits.length);
    }
}
