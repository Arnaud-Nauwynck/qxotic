package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.llm.Generator.Constraints;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.Test;

/**
 * Opt-in: any supported GGUF ({@code -Djinfer.hlo.serve.gguf} / {@code JINFER_HLO_SERVE_GGUF}, else
 * {@code JINFER_QWEN35_GGUF}) loaded twice through {@code Models.load}: by its own port and through
 * {@link HloModelProvider} ({@code JINFER_HLO_BACKEND}, default {@code xla}). Greedy continuation
 * of a prompt with teacher forcing (both read the Java model's tokens): top-1 agreement ≥ 90%,
 * logit differences reported.
 */
class HloServeRealModelTest {

    private static final int STEPS = 24;

    private static String setting(String property, String env) {
        String v = System.getProperty(property);
        return v != null && !v.isBlank() ? v : System.getenv(env);
    }

    @SuppressWarnings("unchecked")
    private static float[] logits(LanguageModel<?, ?, ?> m, ContextState s) {
        return Views.toFloatArray(
                (MemoryView<MemorySegment>) ((LanguageModel<?, ?, ContextState>) m).logits(s, 0),
                "logits");
    }

    @SuppressWarnings("unchecked")
    private static void ingest(LanguageModel<?, ?, ?> m, ContextState s, Batch b) {
        ((LanguageModel<?, ?, ContextState>) m).ingest(s, b);
    }

    @Test
    void greedyContinuationAgrees() throws Exception {
        String gguf = setting("jinfer.hlo.serve.gguf", "JINFER_HLO_SERVE_GGUF");
        if (gguf == null) {
            gguf = setting("jinfer.qwen35.gguf", "JINFER_QWEN35_GGUF");
        }
        assumeTrue(gguf != null && Files.isRegularFile(Path.of(gguf)), "no GGUF given");
        String backend = setting("jinfer.hlo.backend", "JINFER_HLO_BACKEND");
        backend = backend == null ? "xla" : backend;
        int context = 128;
        Path path = Path.of(gguf);
        try (Arena arena = Arena.ofShared()) {
            System.clearProperty("jinfer.hlo.backend");
            LoadedModel<?> java = Models.load(path, arena);
            assumeTrue(
                    !(java.model() instanceof HloLanguageModel<?>),
                    "JINFER_HLO_BACKEND is set in the environment: no Java reference");
            System.setProperty("jinfer.hlo.backend", backend);
            System.setProperty("jinfer.hlo.context", String.valueOf(context));
            System.setProperty("jinfer.hlo.prefill", "16");
            LoadedModel<?> hlo;
            try {
                hlo = Models.load(path, arena);
            } finally {
                System.clearProperty("jinfer.hlo.backend");
                System.clearProperty("jinfer.hlo.context");
                System.clearProperty("jinfer.hlo.prefill");
            }
            HloLanguageModel<?> model = assertInstanceOf(HloLanguageModel.class, hlo.model());
            assertEquals(java.stopTokens(), hlo.stopTokens());
            int[] prompt = hlo.tokenizer().encodeToArray("The three primary colors are red,");
            List<Integer> generated = new ArrayList<>();
            int agree = 0;
            double maxDiff = 0;
            long javaNanos = 0, hloNanos = 0;
            try (ContextState j = java.model().newState(context, 32);
                    ContextState h = model.newState(context, 32)) {
                int[] next = prompt;
                for (int step = 0; step <= STEPS; step++) {
                    Batch b = next.length == 1 ? Batch.step(next[0]) : Batch.prefill(next);
                    long t0 = System.nanoTime();
                    ingest(java.model(), j, b);
                    float[] expected = logits(java.model(), j);
                    long t1 = System.nanoTime();
                    ingest(model, h, b);
                    float[] actual = logits(model, h);
                    long t2 = System.nanoTime();
                    javaNanos += t1 - t0;
                    hloNanos += t2 - t1;
                    int je = argmax(expected), ha = argmax(actual);
                    double diff = 0;
                    for (int i = 0; i < expected.length; i++) {
                        diff = Math.max(diff, Math.abs(expected[i] - actual[i]));
                    }
                    maxDiff = Math.max(maxDiff, diff);
                    agree += je == ha ? 1 : 0;
                    generated.add(je);
                    next = new int[] {je};
                }
            }
            String text =
                    hlo.tokenizer()
                            .decode(generated.stream().mapToInt(Integer::intValue).toArray());
            System.out.printf(
                    "served %s on %s: top-1 agreement %d/%d, max |Δlogit| %.4f, %.1f ms per call"
                            + " (java %.1f ms); text: %s%n",
                    path.getFileName(),
                    backend,
                    agree,
                    STEPS + 1,
                    maxDiff,
                    hloNanos / 1e6 / (STEPS + 1),
                    javaNanos / 1e6 / (STEPS + 1),
                    text.replace("\n", "\\n"));
            assertTrue(agree >= STEPS * 9 / 10, "top-1 agreement " + agree);
        }
    }

    /**
     * A checkpoint with a draft head (Qwen3.5's MTP layer) served with {@code jinfer.hlo.draft=3}:
     * greedy speculative decoding through the program's draft and score entries emits only the
     * target's greedy tokens (audit tap), the same as the Java model's own speculative loop (up to
     * a near tie), with drafts accepted.
     */
    @Test
    @SuppressWarnings({"unchecked", "rawtypes"})
    void speculativeDecodingAgrees() throws Exception {
        String gguf = setting("jinfer.hlo.serve.gguf", "JINFER_HLO_SERVE_GGUF");
        if (gguf == null) {
            gguf = setting("jinfer.qwen35.gguf", "JINFER_QWEN35_GGUF");
        }
        assumeTrue(gguf != null && Files.isRegularFile(Path.of(gguf)), "no GGUF given");
        String backend = setting("jinfer.hlo.backend", "JINFER_HLO_BACKEND");
        backend = backend == null ? "xla" : backend;
        int context = 128, tokens = 24;
        Path path = Path.of(gguf);
        try (Arena arena = Arena.ofShared()) {
            System.clearProperty("jinfer.hlo.backend");
            LoadedModel<?> java = Models.load(path, arena);
            assumeTrue(
                    java.model() instanceof SpeculativeDecoding<?> s && s.speculationReady(),
                    "no draft head in " + path.getFileName());
            System.setProperty("jinfer.hlo.backend", backend);
            System.setProperty("jinfer.hlo.context", String.valueOf(context));
            System.setProperty("jinfer.hlo.prefill", "16");
            System.setProperty("jinfer.hlo.draft", "3");
            LoadedModel<?> hlo;
            try {
                hlo = Models.load(path, arena);
            } finally {
                for (String k :
                        List.of(
                                "jinfer.hlo.backend",
                                "jinfer.hlo.context",
                                "jinfer.hlo.prefill",
                                "jinfer.hlo.draft")) {
                    System.clearProperty(k);
                }
            }
            HloLanguageModel<?> model = assertInstanceOf(HloLanguageModel.class, hlo.model());
            assertTrue(model.speculationReady(), "draft and score entries, checkpoints");
            int[] prompt = hlo.tokenizer().encodeToArray("Count upward: 1, 2, 3, 4,");
            Constraints limit = new Constraints(tokens, Duration.ZERO, Set.of());
            SpeculativeDecoding.SpeculationResult expected, actual, plainResult;
            long t0 = System.nanoTime();
            try (ContextState j = java.model().newState(context, 32)) {
                ingest(java.model(), j, Batch.prefill(prompt));
                expected =
                        ((SpeculativeDecoding) java.model())
                                .speculate(j, Sampler.ARGMAX, limit, 3, null, null);
            }
            long t1 = System.nanoTime();
            int[] violations = {0};
            try (HloLanguageModel.State h = model.newState(context, 32)) {
                model.ingest(h, Batch.prefill(prompt));
                actual =
                        model.speculate(
                                h,
                                Sampler.ARGMAX,
                                limit,
                                3,
                                null,
                                (token, argmax) -> {
                                    if (token != argmax) {
                                        violations[0]++;
                                    }
                                });
            }
            long t2 = System.nanoTime();
            List<Integer> plain = new ArrayList<>();
            try (HloLanguageModel.State h = model.newState(context, 32)) {
                model.ingest(h, Batch.prefill(prompt));
                for (int i = 0; i < tokens; i++) {
                    int token = argmax(logits(model, h));
                    plain.add(token);
                    model.ingest(h, Batch.step(token));
                }
            }
            long t3 = System.nanoTime();
            int[] e = expected.emitted().toArray(), a = actual.emitted().toArray();
            int same = 0;
            while (same < Math.min(e.length, a.length) && e[same] == a[same]) {
                same++;
            }
            int samePlain = 0;
            while (samePlain < a.length && a[samePlain] == plain.get(samePlain)) {
                samePlain++;
            }
            System.out.printf(
                    "speculative %s on %s: drafted %d accepted %d in %d calls (java %d / %d / %d);"
                            + " same tokens as java %d/%d, as plain greedy %d/%d; %.2f s"
                            + " (plain greedy on %s %.2f s, java speculative %.2f s); text: %s%n",
                    path.getFileName(),
                    backend,
                    actual.drafted(),
                    actual.accepted(),
                    actual.forwards(),
                    expected.drafted(),
                    expected.accepted(),
                    expected.forwards(),
                    same,
                    e.length,
                    samePlain,
                    a.length,
                    (t2 - t1) / 1e9,
                    backend,
                    (t3 - t2) / 1e9,
                    (t1 - t0) / 1e9,
                    hlo.tokenizer().decode(a).replace("\n", "\\n"));
            assertEquals(0, violations[0], "every emitted token is the program's greedy token");
            assertTrue(actual.accepted() > 0, "drafts accepted");
            assertTrue(same >= tokens / 2, "same tokens as the Java loop: " + same);
            assertTrue(samePlain >= tokens / 2, "same tokens as plain greedy: " + samePlain);
        }
    }

    /**
     * Opt-in, a Qwen3.5 GGUF with its media projector ({@code -Djinfer.hlo.serve.mmproj} / {@code
     * JINFER_HLO_SERVE_MMPROJ}): loaded with the projector by its port and through {@link
     * HloModelProvider} with {@code jinfer.hlo.media=16}. The Java projector encodes a synthetic
     * image once; both models read the prompt, the image rows (with their M-RoPE positions, split
     * over {@code embed_16} calls) and continue greedily with teacher forcing: top-1 agreement ≥
     * 90%, the first token after the image included.
     */
    @Test
    void imageThenTextAgrees() throws Exception {
        String gguf = setting("jinfer.hlo.serve.gguf", "JINFER_HLO_SERVE_GGUF");
        String mmproj = setting("jinfer.hlo.serve.mmproj", "JINFER_HLO_SERVE_MMPROJ");
        assumeTrue(
                gguf != null
                        && mmproj != null
                        && Files.isRegularFile(Path.of(gguf))
                        && Files.isRegularFile(Path.of(mmproj)),
                "no GGUF and projector given");
        String backend = setting("jinfer.hlo.backend", "JINFER_HLO_BACKEND");
        backend = backend == null ? "xla" : backend;
        int context = 256;
        Path path = Path.of(gguf);
        java.util.Map<String, Path> companions = java.util.Map.of("media", Path.of(mmproj));
        try (Arena arena = Arena.ofShared()) {
            System.clearProperty("jinfer.hlo.backend");
            LoadedModel<?> java = Models.load(path, arena, companions);
            assumeTrue(
                    !(java.model() instanceof HloLanguageModel<?>),
                    "JINFER_HLO_BACKEND is set in the environment: no Java reference");
            System.setProperty("jinfer.hlo.backend", backend);
            System.setProperty("jinfer.hlo.context", String.valueOf(context));
            System.setProperty("jinfer.hlo.prefill", "16");
            System.setProperty("jinfer.hlo.media", "16");
            LoadedModel<?> hlo;
            try {
                hlo = Models.load(path, arena, companions);
            } finally {
                System.clearProperty("jinfer.hlo.backend");
                System.clearProperty("jinfer.hlo.context");
                System.clearProperty("jinfer.hlo.prefill");
                System.clearProperty("jinfer.hlo.media");
            }
            HloLanguageModel<?> model = assertInstanceOf(HloLanguageModel.class, hlo.model());
            assertTrue(model.supports(com.qxotic.jinfer.media.Media.Image.class));
            var projector =
                    model.projector(com.qxotic.jinfer.media.Media.Image.class).orElseThrow();

            // a 112 x 112 synthetic image: four coloured quadrants and a diagonal stripe
            int side = 112;
            float[] pixels = new float[side * side * 3];
            for (int y = 0; y < side; y++) {
                for (int x = 0; x < side; x++) {
                    int i = (y * side + x) * 3;
                    boolean stripe = Math.abs(x - y) < 6;
                    pixels[i] = stripe ? 1f : (x < side / 2 ? 0.9f : 0.1f);
                    pixels[i + 1] = stripe ? 1f : (y < side / 2 ? 0.8f : 0.2f);
                    pixels[i + 2] = stripe ? 1f : ((x + y) % 32) / 31f;
                }
            }
            var image = new com.qxotic.jinfer.media.Media.Image(pixels, side, side, 3);
            int rows = projector.positions(image);
            Batch.Positions positions = projector.decoderPositions(image);
            List<float[]> chunks = new ArrayList<>();
            int[] width = {0};
            long tp = System.nanoTime();
            projector.project(
                    image,
                    rows,
                    chunk -> {
                        width[0] = Math.toIntExact(chunk.shape().flatAt(1));
                        chunks.add(
                                Views.toFloatArray(
                                        Views.castToSegmentBacked(chunk, "chunk"), "chunk"));
                    });
            long projectNanos = System.nanoTime() - tp;
            float[] all = new float[rows * width[0]];
            int at = 0;
            for (float[] c : chunks) {
                System.arraycopy(c, 0, all, at, c.length);
                at += c.length;
            }
            assertEquals(all.length, at, "projected rows");
            MemoryView<MemorySegment> view =
                    Views.allocateF32(
                            com.qxotic.jota.memory.MemoryAllocators.ofArena(arena), rows, width[0]);
            Views.copyFromArray(view, 0, all, 0, all.length, "rows");
            Batch media = Batch.embeddings(view, rows, true, null, positions);

            int[] before = hlo.tokenizer().encodeToArray("Picture:");
            int[] after = hlo.tokenizer().encodeToArray(" The picture shows");
            int agree = 0, steps = 0;
            double maxDiff = 0;
            long javaNanos = 0, hloNanos = 0;
            List<Integer> generated = new ArrayList<>();
            try (ContextState j = java.model().newState(context, 32);
                    ContextState h = model.newState(context, 32)) {
                List<Batch> batches = new ArrayList<>();
                batches.add(Batch.prefill(before));
                batches.add(media);
                batches.add(Batch.prefill(after));
                for (int step = 0; step < 16; step++) {
                    batches.add(null); // greedy step: the Java model's token
                }
                int next = -1;
                for (Batch b : batches) {
                    Batch batch = b == null ? Batch.step(next) : b;
                    long t0 = System.nanoTime();
                    ingest(java.model(), j, batch);
                    float[] expected = logits(java.model(), j);
                    long t1 = System.nanoTime();
                    ingest(model, h, batch);
                    float[] actual = logits(model, h);
                    long t2 = System.nanoTime();
                    javaNanos += t1 - t0;
                    hloNanos += t2 - t1;
                    assertEquals(j.position(), h.position());
                    double diff = 0;
                    for (int i = 0; i < expected.length; i++) {
                        diff = Math.max(diff, Math.abs(expected[i] - actual[i]));
                    }
                    maxDiff = Math.max(maxDiff, diff);
                    int je = argmax(expected), ha = argmax(actual);
                    if (b == media) {
                        System.out.printf(
                                "after the image (%d rows, position %d): top-1 java %d, hlo %d,"
                                        + " |Δlogit| %.4f%n",
                                rows, j.position(), je, ha, diff);
                    }
                    agree += je == ha ? 1 : 0;
                    steps++;
                    if (b != media && b != batches.get(0)) {
                        generated.add(je);
                    }
                    next = je;
                }
            }
            System.out.printf(
                    "served %s + projector on %s: %d image rows (projected in %.1f s), top-1"
                            + " agreement %d/%d, max |Δlogit| %.4f, hlo %.1f s, java %.1f s; text:"
                            + " %s%n",
                    path.getFileName(),
                    backend,
                    rows,
                    projectNanos / 1e9,
                    agree,
                    steps,
                    maxDiff,
                    hloNanos / 1e9,
                    javaNanos / 1e9,
                    hlo.tokenizer()
                            .decode(generated.stream().mapToInt(Integer::intValue).toArray())
                            .replace("\n", "\\n"));
            assertTrue(agree >= steps * 9 / 10, "top-1 agreement " + agree + "/" + steps);
        }
    }

    private static int argmax(float[] x) {
        int best = 0;
        for (int i = 1; i < x.length; i++) {
            if (x[i] > x[best]) {
                best = i;
            }
        }
        return best;
    }
}
