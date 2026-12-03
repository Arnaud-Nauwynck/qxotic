package com.qxotic.jinfer.models.gemma4;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4HloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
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
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.Vocabulary;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.Constructor;
import java.lang.reflect.Proxy;
import java.util.List;
import java.util.OptionalInt;
import java.util.Random;
import java.util.function.Consumer;
import java.util.function.Function;
import org.junit.jupiter.api.Test;

/**
 * Media rows in a Gemma 4 program ({@link Gemma4HloExporter.Options#withMedia}): {@code embed_N}
 * entries read the towers' rows as {@code Gemma4.forwardEmbeddings} does (rows unscaled, per-layer
 * inputs of the {@code <pad>} token) and attend an image block ({@code bidirectional}) as one
 * group: every row sees the whole block, the cache causally through the window on sliding layers
 * ({@code FlashAttention.slidingWindowPrefill} with {@code bidir}); causal blocks (audio) may be
 * split. On {@link Gemma4HloParityTest}'s configurations (window 4, so a block of 6 or 7 rows
 * slides the window inside itself and wraps the rings), against the Java model: logits and KV
 * caches after text, images, a causal (audio) block split over two calls, decode steps; the same
 * through {@link HloLanguageModel}.
 */
class Gemma4HloMediaTest {

    private static final int CONTEXT = 40;
    private static final int PAD = 7; // not 0, so per-layer inputs of the wrong token show
    private static final int[] PROMPT = {3, 1, 4, 1, 5};

    private static Gemma4HloExporter.Options options() {
        return new Gemma4HloExporter.Options(CONTEXT, 8, 1).withMedia(PAD, 8, 4);
    }

    @Test
    void interpreter() {
        check(false, InterpreterHloRunner::new);
        check(true, InterpreterHloRunner::new);
    }

    @Test
    void xla() {
        XlaConfig config = XlaConfig.fromEnvironment();
        assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
        check(false, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
        check(true, m -> new XlaHloRunner(m, XlaPlugin.load(config), null));
    }

    @Test
    void iree() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        check(false, m -> new IreeHloRunner(m, config));
    }

    @Test
    void manifestAndRefusals() {
        Gemma4.Configuration c = Gemma4HloParityTest.config(false);
        ExportedModel e = Gemma4HloExporter.export(c, options());
        assertEquals(
                List.of("prefill_8", "decode", "embed_8", "embed_4"),
                e.manifest().entryPoints().stream().map(EntryPoint::function).toList());
        try (HloRunner r = new InterpreterHloRunner(e)) {
            assertArrayEquals(new int[] {32, 0}, r.embedShape());
            assertTrue(r.embedBlocks());
            // a bidirectional block is never split: 9 rows exceed every entry
            assertThrows(
                    IllegalStateException.class,
                    () -> r.embed(new float[9 * 32], 9, null, 9, true));
            assertEquals(0, r.position());
        }
        try (HloRunner r =
                new InterpreterHloRunner(
                        Gemma4HloExporter.export(
                                c, new Gemma4HloExporter.Options(CONTEXT, 8, 1)))) {
            assertEquals(null, r.embedShape());
            assertEquals(false, r.embedBlocks());
        }
    }

    private static void check(boolean moe, Function<ExportedModel, HloRunner> open) {
        Gemma4.Configuration c = Gemma4HloParityTest.config(moe);
        int dim = c.embeddingLength();
        try (Arena arena = Arena.ofShared()) {
            Gemma4HloParityTest.Fixture f =
                    Gemma4HloParityTest.fixture(c, moe, false, options(), arena);
            ExportedModel exported = f.exported();
            Hlo.assertVerifies(exported.program());
            Hlo.assertRoundTrips(exported.program());
            Gemma4 model = withMedia(f.model());
            MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
            try (HloRunner runner = open.apply(exported)) {
                String label = (moe ? "moe " : "dense ") + runner.getClass().getSimpleName();
                runner.bindWeights(
                        com.qxotic.jinfer.stablehlo.runtime.GgufWeights.of(
                                f.ckpt().tensors(),
                                com.qxotic.jinfer.stablehlo.runtime.GgufWeights.TIED_OUTPUT));
                Gemma4.State state = model.newState(CONTEXT, 16);
                Random random = new Random(42);

                model.ingest(state, Batch.prefill(PROMPT));
                compare(label + " prompt", model, state, runner.forward(PROMPT), runner);

                // an image of 7 rows: one group, read by embed_8 in one call
                float[] image = rows(random, 7, dim);
                model.ingest(state, Batch.embeddings(view(memory, image, 7, dim), 7, true));
                float[] bidirectional = runner.embed(image, 7, null, 7, true);
                compare(label + " image", model, state, bidirectional, runner);

                // the same rows read causally differ: the flag reaches the mask
                HloRunner.Sequence main = runner.active();
                try (HloRunner.Sequence causal = runner.newSequence()) {
                    runner.use(causal);
                    runner.forward(PROMPT);
                    double gap =
                            Hlo.maxAbsErr(bidirectional, runner.embed(image, 7, null, 7, false));
                    System.out.printf("gemma4 media %s: causal image moves by %.2e%n", label, gap);
                    assertTrue(gap > 1e-2, label + ": the image read causally, gap " + gap);
                    runner.use(main);
                }

                int[] text = {9, 2, 6};
                model.ingest(state, Batch.prefill(text));
                compare(
                        label + " text after the image",
                        model,
                        state,
                        runner.forward(text),
                        runner);

                // audio: a causal block of 9 rows, which the runner splits 8 + 1; the Java model
                // reads the same two batches (one batch of 9 would attend the first 8 rows in f32
                // from the last one, the split reads them back from the f16 cache)
                float[] audio = rows(random, 9, dim);
                model.ingest(state, Batch.embeddings(view(memory, audio, 8, dim), 8, false));
                float[] tail = java.util.Arrays.copyOfRange(audio, 8 * dim, 9 * dim);
                model.ingest(state, Batch.embeddings(view(memory, tail, 1, dim), 1, false));
                compare(
                        label + " audio (causal, split)",
                        model,
                        state,
                        runner.embed(audio, 9, null, 9, false),
                        runner);
                for (int token : new int[] {11, 6}) {
                    model.ingest(state, Batch.step(token));
                    compare(
                            label + " decode " + token,
                            model,
                            state,
                            runner.forward(token),
                            runner);
                }

                // a second image, at a position where the rings have wrapped several times
                float[] second = rows(random, 6, dim);
                model.ingest(state, Batch.embeddings(view(memory, second, 6, dim), 6, true));
                compare(
                        label + " second image",
                        model,
                        state,
                        runner.embed(second, 6, null, 6, true),
                        runner);
                model.ingest(state, Batch.step(4));
                compare(label + " decode after it", model, state, runner.forward(4), runner);
                languageModel(label, c, model, exported, runner, arena);
            }
        }
    }

    /** {@link HloLanguageModel#ingest} of embedding batches, against the Java model. */
    private static void languageModel(
            String label,
            Gemma4.Configuration c,
            Gemma4 model,
            ExportedModel exported,
            HloRunner runner,
            Arena arena) {
        int dim = c.embeddingLength();
        MemoryAllocator<MemorySegment> memory = MemoryAllocators.ofArena(arena);
        HloLanguageModel<Gemma4.Configuration> hlo =
                new HloLanguageModel<>(
                        c, exported, runner, Gemma4HloExporter.checkpoints(c), model);
        assertTrue(hlo.supports(Media.Image.class), "projectors delegated to the Java model");
        HloLanguageModel.State hs = hlo.newState(CONTEXT, 16);
        Gemma4.State js = model.newState(CONTEXT, 16);
        Random random = new Random(7);
        List<Batch> batches =
                List.of(
                        Batch.prefill(PROMPT),
                        Batch.embeddings(view(memory, rows(random, 8, dim), 8, dim), 8, true),
                        Batch.prefill(new int[] {9, 9}),
                        Batch.embeddings(view(memory, rows(random, 5, dim), 5, dim), 5, false),
                        Batch.step(3));
        for (Batch batch : batches) {
            model.ingest(js, batch);
            hlo.ingest(hs, batch);
            float[] expected = logits(model, js);
            float[] actual = Views.toFloatArray(castF32(hlo.logits(hs, 0)), "logits");
            assertClose(expected, actual, 5e-4, 5e-4);
            assertEquals(js.position(), hs.position());
        }
        System.out.printf("gemma4 media %s: HloLanguageModel agrees%n", label);
        hs.close();
    }

    /**
     * The fixture's model with a stand-in image tower (the Java model refuses embedding rows
     * without one) and a tokenizer whose {@code <pad>} is {@link #PAD}.
     */
    private static Gemma4 withMedia(Gemma4 model) {
        MediaProjector<Media.Image> tower =
                new MediaProjector<>() {
                    @Override
                    public int positions(Media.Image media) {
                        throw new UnsupportedOperationException();
                    }

                    @Override
                    public void project(
                            Media.Image media, int maxChunkSize, Consumer<MemoryView<?>> sink) {
                        throw new UnsupportedOperationException();
                    }
                };
        Vocabulary vocabulary =
                (Vocabulary)
                        Proxy.newProxyInstance(
                                Vocabulary.class.getClassLoader(),
                                new Class<?>[] {Vocabulary.class},
                                (p, m, a) -> {
                                    if (m.getName().equals("findId") && "<pad>".equals(a[0])) {
                                        return OptionalInt.of(PAD);
                                    }
                                    throw new UnsupportedOperationException(m.getName());
                                });
        Tokenizer tokenizer =
                (Tokenizer)
                        Proxy.newProxyInstance(
                                Tokenizer.class.getClassLoader(),
                                new Class<?>[] {Tokenizer.class},
                                (p, m, a) -> {
                                    if (m.getName().equals("vocabulary")) {
                                        return vocabulary;
                                    }
                                    throw new UnsupportedOperationException(m.getName());
                                });
        try {
            Constructor<Gemma4> ctor =
                    Gemma4.class.getDeclaredConstructor(
                            Gemma4.Configuration.class,
                            Tokenizer.class,
                            Gemma4.Weights.class,
                            Gemma4.Towers.class,
                            Gemma4Mtp.class);
            ctor.setAccessible(true);
            return ctor.newInstance(
                    model.configuration(),
                    tokenizer,
                    model.weights(),
                    new Gemma4.Towers(tower, null),
                    null);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }

    private static void compare(
            String label, Gemma4 model, Gemma4.State state, float[] actual, HloRunner runner) {
        float[] expected = logits(model, state);
        System.out.printf(
                "gemma4 media %s at %d: logits max abs err %.2e%n",
                label, state.position(), Hlo.maxAbsErr(expected, actual));
        assertClose(expected, actual, 5e-4, 5e-4);
        assertEquals(state.position(), runner.position(), label + " position");
        LlmParity.compareKvCaches(state.keyCache, state.valueCache, runner, false);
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
        Views.copyFromArray(v, 0, values, 0, count * dim, "rows");
        return v;
    }

    @SuppressWarnings("unchecked")
    private static MemoryView<MemorySegment> castF32(MemoryView<?> v) {
        return (MemoryView<MemorySegment>) v;
    }

    @SuppressWarnings("unchecked")
    private static float[] logits(Gemma4 model, Gemma4.State state) {
        return Views.toFloatArray((MemoryView<MemorySegment>) model.logits(state, 0), "logits");
    }
}
