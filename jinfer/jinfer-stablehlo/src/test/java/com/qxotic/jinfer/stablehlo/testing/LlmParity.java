package com.qxotic.jinfer.stablehlo.testing;

import static com.qxotic.jinfer.stablehlo.testing.Hlo.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.nn.QuantTest;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.BiConsumer;
import java.util.function.Function;

/**
 * The validation recipe (plan §4) for any jinfer {@link LanguageModel} and its export: a random
 * checkpoint, the Java model and an {@link HloRunner} fed the same chunks, logits compared after
 * every call; and checkpoint interop through {@link KvCheckpoints}.
 */
public final class LlmParity {

    private LlmParity() {}

    /** A random checkpoint: tensors by GGUF name, and the raw formats used (for the exporter). */
    public record Checkpoint(
            Map<String, MemoryView<MemorySegment>> tensors, Map<String, Quant.Format> formats) {}

    /**
     * Random tensors for the logical weight {@code slots} of an f32 export: f32 ({@link
     * RandomWeights}), or Q8_0 blocks for every matrix when {@code rawQ8}; {@code tied} leaves out
     * {@code output.weight} (the head is the embedding, as in many checkpoints).
     */
    public static Checkpoint checkpoint(
            List<Slot> slots, boolean rawQ8, boolean tied, Arena arena) {
        return checkpoint(slots, rawQ8, tied, name -> true, arena);
    }

    /** {@link #checkpoint} with only the matrices {@code quantize} accepts quantized. */
    public static Checkpoint checkpoint(
            List<Slot> slots,
            boolean rawQ8,
            boolean tied,
            java.util.function.Predicate<String> quantize,
            Arena arena) {
        return checkpoint(
                slots,
                name -> rawQ8 && quantize.test(name) ? Quant.Format.Q8_0 : null,
                tied,
                arena);
    }

    /**
     * Random tensors: a matrix gets the block format {@code format} gives its name (null: f32),
     * when its last dim is a multiple of that format's block.
     */
    public static Checkpoint checkpoint(
            List<Slot> slots, Function<String, Quant.Format> format, boolean tied, Arena arena) {
        Map<String, float[]> floats = RandomWeights.of(slots, new Random(42));
        var memory = MemoryAllocators.ofArena(arena);
        Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
        Map<String, Quant.Format> formats = new HashMap<>();
        Random r = new Random(7);
        for (Slot s : slots) {
            if (tied && s.name().equals("output.weight")) {
                continue;
            }
            long[] dims = s.type().dims();
            long k = dims.length == 0 ? 1 : dims[dims.length - 1];
            Quant.Format f = dims.length >= 2 ? format.apply(s.name()) : null;
            if (f != null && f.isBlock() && k % f.elementsPerBlock() == 0) {
                byte[] raw =
                        QuantTest.randomBlocks(
                                f,
                                s.type().numElements() / f.elementsPerBlock(),
                                r,
                                (float) (1.7 / Math.sqrt(k)));
                MemorySegment seg =
                        arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
                long[] blocks = dims.clone();
                blocks[dims.length - 1] = k / f.elementsPerBlock();
                tensors.put(s.name(), Views.wrap(seg, QuantTest.dataType(f), Shape.flat(blocks)));
                formats.put(s.name(), f);
            } else {
                tensors.put(
                        s.name(),
                        Views.fromFloatArray(memory, floats.get(s.name())).view(Shape.flat(dims)));
            }
        }
        if (tied && formats.containsKey("token_embd.weight")) {
            formats.put("output.weight", formats.get("token_embd.weight"));
        }
        return new Checkpoint(tensors, formats);
    }

    /**
     * Feeds {@code calls} to {@code model} and to a runner of {@code exported} (weights from {@code
     * tensors}), asserting the logits within {@code atol} (+ 1e-3 relative) after every call, then
     * hands both states to {@code after} (e.g. cache comparisons).
     */
    public static <S extends ContextState> void run(
            String label,
            LanguageModel<?, ?, S> model,
            ExportedModel exported,
            Map<String, MemoryView<MemorySegment>> tensors,
            Function<ExportedModel, HloRunner> open,
            int[][] calls,
            double atol,
            BiConsumer<S, HloRunner> after) {
        Hlo.assertVerifies(exported.program());
        Hlo.assertRoundTrips(exported.program());
        try (S state = model.newState(exported.manifest().contextCapacity(), 16);
                HloRunner runner = open.apply(exported)) {
            runner.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
            for (int[] tokens : calls) {
                model.ingest(
                        state, tokens.length == 1 ? Batch.step(tokens[0]) : Batch.prefill(tokens));
                float[] expected = logits(model, state);
                int pos = runner.position();
                float[] actual = runner.forward(tokens);
                System.out.printf(
                        "%s %s, %d tokens at %d: logits max abs err %.2e%n",
                        label,
                        runner.getClass().getSimpleName(),
                        tokens.length,
                        pos,
                        Hlo.maxAbsErr(expected, actual));
                assertClose(expected, actual, atol, 1e-3);
            }
            if (after != null) {
                after.accept(state, runner);
            }
        }
    }

    /**
     * One batch of a media script ({@link #runMedia}): token ids, or {@code count} embedding rows
     * ({@code [count, dim]} f32) that are one bidirectional group or not; {@code javaChunks}: how
     * the Java model reads the rows (row counts summing to {@code count}), to match a runner that
     * splits a causal block (each chunk then reads the earlier ones back from the f16 caches),
     * {@code null}: one batch.
     */
    public record MediaStep(
            int[] tokens, float[] rows, int count, boolean bidirectional, int[] javaChunks) {

        public static MediaStep text(int... tokens) {
            return new MediaStep(tokens, null, tokens.length, false, null);
        }

        public static MediaStep rows(float[] rows, int count, boolean bidirectional) {
            return new MediaStep(null, rows, count, bidirectional, null);
        }

        /** Causal rows that the Java model reads in {@code javaChunks}. */
        public static MediaStep rowsInChunks(float[] rows, int count, int... javaChunks) {
            return new MediaStep(null, rows, count, false, javaChunks);
        }

        @Override
        public String toString() {
            return tokens != null
                    ? tokens.length + " tokens"
                    : count + (bidirectional ? " rows (one group)" : " rows (causal)");
        }
    }

    /**
     * An instance of {@code type} whose constructor never ran: a stand-in for a media tower that a
     * Java model only checks for presence before it reads embedding rows (its methods must not be
     * called).
     */
    public static <T> T unconstructed(Class<T> type) {
        try {
            java.lang.reflect.Field f = sun.misc.Unsafe.class.getDeclaredField("theUnsafe");
            f.setAccessible(true);
            return type.cast(((sun.misc.Unsafe) f.get(null)).allocateInstance(type));
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }

    /** {@code count × dim} Gaussian floats. */
    public static float[] gaussianRows(Random random, int count, int dim) {
        float[] v = new float[count * dim];
        for (int i = 0; i < v.length; i++) {
            v[i] = (float) random.nextGaussian();
        }
        return v;
    }

    /**
     * Feeds {@code steps} to {@code model} and to a runner of {@code exported} (weights from {@code
     * tensors}; rows through {@code HloRunner.embed} with their bidirectional flag), asserting the
     * logits within {@code atol} (+ 1e-3 relative) and the positions after every step and calling
     * {@code after} on both states after every step.
     */
    public static <S extends ContextState> void runMedia(
            String label,
            LanguageModel<?, ?, S> model,
            ExportedModel exported,
            Map<String, MemoryView<MemorySegment>> tensors,
            Function<ExportedModel, HloRunner> open,
            List<MediaStep> steps,
            double atol,
            BiConsumer<S, HloRunner> after) {
        Hlo.assertVerifies(exported.program());
        Hlo.assertRoundTrips(exported.program());
        try (Arena arena = Arena.ofConfined();
                S state = model.newState(exported.manifest().contextCapacity(), 16);
                HloRunner runner = open.apply(exported)) {
            runner.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
            var memory = MemoryAllocators.ofArena(arena);
            for (MediaStep step : steps) {
                int pos = runner.position();
                float[] actual;
                if (step.tokens() != null) {
                    int[] t = step.tokens();
                    model.ingest(state, t.length == 1 ? Batch.step(t[0]) : Batch.prefill(t));
                    actual = runner.forward(t);
                } else {
                    int dim = step.rows().length / step.count();
                    int[] chunks =
                            step.javaChunks() != null
                                    ? step.javaChunks()
                                    : new int[] {step.count()};
                    int done = 0;
                    for (int n : chunks) {
                        MemoryView<MemorySegment> v = Views.allocateF32(memory, n, dim);
                        Views.copyFromArray(v, 0, step.rows(), done * dim, n * dim, "rows");
                        model.ingest(state, Batch.embeddings(v, n, step.bidirectional()));
                        done += n;
                    }
                    assertEquals(step.count(), done, "java chunks");
                    actual =
                            runner.embed(
                                    step.rows(),
                                    step.count(),
                                    null,
                                    step.count(),
                                    step.bidirectional());
                }
                float[] expected = logits(model, state);
                System.out.printf(
                        "%s %s, %s at %d: logits max abs err %.2e%n",
                        label,
                        runner.getClass().getSimpleName(),
                        step,
                        pos,
                        Hlo.maxAbsErr(expected, actual));
                assertClose(expected, actual, atol, 1e-3);
                assertEquals(state.position(), runner.position(), label + " position");
                if (after != null) {
                    after.accept(state, runner);
                }
            }
        }
    }

    /**
     * Validation step 9 for KV-only models: {@code prompt} checkpointed Java → runner and runner →
     * Java with the model's own codec and {@link KvCheckpoints}, then {@code next} decoded on both.
     */
    public static <S extends ContextState> void checkpointsMoveBothWays(
            String label,
            LanguageModel<?, ?, S> model,
            ExportedModel exported,
            Map<String, MemoryView<MemorySegment>> tensors,
            int layers,
            int[] prompt,
            int[] next,
            double atol) {
        checkpointsMoveBothWays(
                label,
                model,
                exported,
                tensors,
                KvCheckpoints.ofLayers(layers),
                prompt,
                next,
                atol);
    }

    /** {@link #checkpointsMoveBothWays} with the program side's layout {@code hlo}. */
    public static <S extends ContextState> void checkpointsMoveBothWays(
            String label,
            LanguageModel<?, ?, S> model,
            ExportedModel exported,
            Map<String, MemoryView<MemorySegment>> tensors,
            KvCheckpoints hlo,
            int[] prompt,
            int[] next,
            double atol) {
        int context = exported.manifest().contextCapacity();
        CheckpointCodec<S> codec = model.checkpointCodec().orElseThrow();
        try (Arena arena = Arena.ofConfined();
                HloRunner runner = new InterpreterHloRunner(exported)) {
            runner.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
            int p = prompt.length;
            for (int n : new int[] {0, 1, p, context}) {
                assertEquals(codec.byteSize(n), hlo.byteSize(runner, n), "positions " + n);
            }
            MemorySegment blob = arena.allocate(codec.byteSize(p));
            try (S state = model.newState(context, 16)) {
                model.ingest(state, Batch.prefill(prompt));
                codec.capture(state, 0, p, blob);
                hlo.restore(runner, 0, p, blob);
                runner.resumeAt(p);
                continueBoth(
                        label + " checkpoint java -> runner", model, state, runner, next, atol);
            }
            runner.reset();
            runner.forward(prompt);
            blob.fill((byte) 0);
            hlo.capture(runner, 0, p, blob);
            try (S restored = model.newState(context, 16)) {
                codec.restore(restored, 0, p, blob);
                restored.resumeAt(p);
                continueBoth(
                        label + " checkpoint runner -> java", model, restored, runner, next, atol);
            }
        }
    }

    private static <S extends ContextState> void continueBoth(
            String label,
            LanguageModel<?, ?, S> model,
            S state,
            HloRunner runner,
            int[] next,
            double atol) {
        for (int token : next) {
            model.ingest(state, Batch.step(token));
            float[] expected = logits(model, state);
            float[] actual = runner.forward(token);
            System.out.printf(
                    "%s, token %d: logits max abs err %.2e%n",
                    label, token, Hlo.maxAbsErr(expected, actual));
            assertClose(expected, actual, atol, 1e-3);
        }
    }

    /**
     * Compares each layer's f16 K and V caches ({@code keys[l]}, {@code values[l]}) with the
     * runner's state slots {@code 2l}, {@code 2l + 1} (within 2e-3): every layer, rings included
     * (same {@code [W, kvDim]} layout, slot {@code pos mod W}); with {@code linearRunner} the
     * runner's sliding layers are linear and only the layers of equal size are compared.
     */
    public static void compareKvCaches(
            MemoryView<MemorySegment>[] keys,
            MemoryView<MemorySegment>[] values,
            HloRunner runner,
            boolean linearRunner) {
        List<float[]> state = runner.state();
        for (int l = 0; l < keys.length; l++) {
            float[] k = Hlo.f16ToFloats(keys[l]), v = Hlo.f16ToFloats(values[l]);
            if (linearRunner && k.length != state.get(2 * l).length) {
                continue;
            }
            assertEquals(k.length, state.get(2 * l).length, "layer " + l + " key cache size");
            assertClose(k, state.get(2 * l), 2e-3, 2e-3);
            assertClose(v, state.get(2 * l + 1), 2e-3, 2e-3);
        }
    }

    @SuppressWarnings("unchecked")
    private static <S extends ContextState> float[] logits(LanguageModel<?, ?, S> model, S state) {
        return Views.toFloatArray((MemoryView<MemorySegment>) model.logits(state, 0), "logits");
    }
}
