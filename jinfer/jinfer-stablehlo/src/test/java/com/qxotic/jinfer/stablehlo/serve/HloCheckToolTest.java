package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.models.gemma4.Gemma4;
import com.qxotic.jinfer.models.gemma4.Gemma4TinyModel;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.Vocabulary;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.lang.reflect.Proxy;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.OptionalInt;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@link HloCheckTool} in its token mode on the synthetic Llama GGUF: the exported package against
 * the Java model on the interpreter, the files of {@code --write}, and the usage errors.
 */
class HloCheckToolTest {

    @TempDir Path dir;
    private Path file;
    private Tokenizer tokenizer;

    @BeforeEach
    void writeModel() throws Exception {
        Llama.Configuration config = SyntheticLlamaGguf.config(2);
        file = dir.resolve("synthetic-llama.gguf");
        SyntheticLlamaGguf.write(config, 11, file);
        tokenizer = SyntheticLlamaGguf.tokenizer(config.vocabularySize());
    }

    private Path export() throws Exception {
        PrintStream quiet = new PrintStream(new ByteArrayOutputStream(), true, UTF8);
        return HloExportTool.export(
                        HloExportTool.parse(
                                new String[] {
                                    file.toString(),
                                    "--out",
                                    dir.resolve("out").toString(),
                                    "--context",
                                    "32",
                                    "--prefill",
                                    "8"
                                }),
                        quiet,
                        tokenizer)
                .dir();
    }

    private static final java.nio.charset.Charset UTF8 = StandardCharsets.UTF_8;

    /** Exit status and printed text of one run. */
    private record Run(int status, String out, String err) {}

    private Run run(String... argv) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream(), err = new ByteArrayOutputStream();
        int status =
                HloCheckTool.run(
                        argv,
                        new PrintStream(out, true, UTF8),
                        new PrintStream(err, true, UTF8),
                        tokenizer);
        return new Run(status, out.toString(UTF8), err.toString(UTF8));
    }

    @Test
    void thePackageAgreesWithTheJavaModel() throws Exception {
        Path pkg = export();
        Path written = dir.resolve("check");
        Run r =
                run(
                        pkg.toString(),
                        file.toString(),
                        "--backend",
                        "interpreter",
                        "--prompt-ids",
                        "1,5,9",
                        "--steps",
                        "3",
                        "--write",
                        written.toString());
        assertEquals(0, r.status(), r.out() + r.err());
        assertTrue(r.out().contains("interpreter vs java: top-1 4/4"), r.out());
        assertTrue(r.out().contains("batch  0 (  3 rows)"), r.out());
        // the prompt, then the three greedy tokens one by one
        String[] feed = Files.readString(written.resolve("feed.txt")).strip().split("\n");
        assertEquals(4, feed.length);
        assertEquals("--feed 1,5,9", feed[0]);
        // 4 batches of last-row logits, f32
        assertEquals(
                4L * 4 * SyntheticLlamaGguf.config(2).vocabularySize(),
                Files.size(written.resolve("java-logits.f32")));
        // the written logits compare with themselves exactly
        Run again =
                run(
                        pkg.toString(),
                        file.toString(),
                        "--backend",
                        "none",
                        "--prompt-ids",
                        "1,5,9",
                        "--steps",
                        "3",
                        "--python-logits",
                        written.resolve("java-logits.f32").toString());
        assertEquals(0, again.status(), again.out() + again.err());
        assertTrue(again.out().contains("python vs java: top-1 4/4"), again.out());
    }

    /**
     * {@code --write-state}: both sides' checkpoints after the prompt, the Java codec's layout on
     * both, so they have the same size and, here (f16 KV rows), nearly the same values.
     */
    @Test
    void writeStateWritesBothCheckpoints() throws Exception {
        Path pkg = export();
        Path written = dir.resolve("state");
        Run r =
                run(
                        pkg.toString(),
                        file.toString(),
                        "--backend",
                        "interpreter",
                        "--prompt-ids",
                        "1,5,9,2,7",
                        "--steps",
                        "2",
                        "--write",
                        written.toString(),
                        "--write-state");
        assertEquals(0, r.status(), r.out() + r.err());
        byte[] javaState = Files.readAllBytes(written.resolve("java-state.bin"));
        byte[] hloState = Files.readAllBytes(written.resolve("interpreter-state.bin"));
        Llama.Configuration c = SyntheticLlamaGguf.config(2);
        // K and V rows of the 5 prompt positions, f16, per layer
        assertEquals(
                2L * 2 * 5 * c.numberOfLayers() * c.numberOfKeyValueHeads() * c.headSize(),
                javaState.length);
        assertEquals(javaState.length, hloState.length);
        java.nio.ShortBuffer a =
                java.nio.ByteBuffer.wrap(javaState)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN)
                        .asShortBuffer();
        java.nio.ShortBuffer b =
                java.nio.ByteBuffer.wrap(hloState)
                        .order(java.nio.ByteOrder.LITTLE_ENDIAN)
                        .asShortBuffer();
        double worst = 0, largest = 0;
        for (int i = 0; i < a.capacity(); i++) {
            float x = Float.float16ToFloat(a.get(i)), y = Float.float16ToFloat(b.get(i));
            worst = Math.max(worst, Math.abs(x - y));
            largest = Math.max(largest, Math.abs(x));
        }
        assertTrue(largest > 0, "empty state");
        assertTrue(worst <= 2e-3 * Math.max(1, largest), "max |Δ| " + worst + " of " + largest);
    }

    /** {@code --speculate} on a package exported without {@code --draft}: refused, status 1. */
    @Test
    void speculateNeedsDraftEntries() throws Exception {
        Path pkg = export();
        Run r =
                run(
                        pkg.toString(),
                        file.toString(),
                        "--backend",
                        "interpreter",
                        "--prompt-ids",
                        "1,5,9",
                        "--steps",
                        "3",
                        "--speculate",
                        "2");
        assertEquals(1, r.status(), r.out() + r.err());
        assertTrue(r.out().contains("export with --draft D"), r.out());
        assertTrue(r.out().contains("interpreter vs java: top-1 4/4"), r.out());
    }

    @Test
    void theVisionWeightTypeIsReadFromExportJson() throws Exception {
        Path pkg = Files.createDirectories(dir.resolve("p.vision"));
        assertEquals(null, HloCheckTool.recordedVisionWeights(pkg));
        Files.writeString(
                pkg.resolve("export.json"),
                "{\n  \"tool\": \"HloExportTool\",\n  \"visionWeights\": \"bf16\",\n"
                        + "  \"entries\": {}\n}\n");
        assertEquals("bf16", HloCheckTool.recordedVisionWeights(pkg));
        Files.writeString(pkg.resolve("export.json"), "{\"tool\": \"HloExportTool\"}");
        assertEquals(null, HloCheckTool.recordedVisionWeights(pkg));
    }

    @Test
    void theJavaChunkDefaultsToTheLargestForwardEntry() {
        assertEquals(32, HloCheckTool.prefillRows(manifest(entry(1), entry(8), entry(32))));
        // draft / score entries are not how a prompt is read
        assertEquals(
                8,
                HloCheckTool.prefillRows(
                        manifest(
                                entry(1),
                                entry(8),
                                new EntryPoint("score_64", 64, false, EntryPoint.Kind.SCORE))));
        assertEquals(1, HloCheckTool.prefillRows(manifest(entry(1))));
    }

    private static EntryPoint entry(int rows) {
        return new EntryPoint(
                rows == 1 ? "decode" : "prefill_" + rows, rows, rows > 1, EntryPoint.Kind.FORWARD);
    }

    private static ProgramManifest manifest(EntryPoint... entries) {
        return new ProgramManifest("test", 64, List.of(), List.of(), List.of(entries));
    }

    @Test
    void usageErrors() throws Exception {
        assertEquals(2, run().status());
        assertEquals(0, run("--help").status());
        assertEquals(2, run("pkg").status());
        assertEquals(2, run("pkg", "m.gguf", "--frobnicate").status());
        Run media = run("pkg", "m.gguf", "--media", "8", "--write", "x");
        assertEquals(2, media.status());
        assertTrue(media.err().contains("--media"), media.err());
        assertEquals(2, run("pkg", "m.gguf", "--media", "-1").status());
        Run state = run("pkg", "m.gguf", "--write-state");
        assertEquals(2, state.status());
        assertTrue(state.err().contains("--write-state needs --write"), state.err());
        // --media takes --mmproj (the Java model's media companion), not the vision options
        assertEquals(
                2,
                run("pkg", "m.gguf", "--media", "8", "--mmproj", "p.gguf", "--image", "4x4")
                        .status());
        assertEquals(2, run("pkg", "m.gguf", "--image", "8x8").status());
        assertEquals(2, run("pkg", "m.gguf", "--mmproj", "p.gguf", "--backend", "none").status());
        assertEquals(
                2, run("pkg", "m.gguf", "--mmproj", "p.gguf", "--image", "no-such.png").status());
        assertEquals(2, run("pkg", "m.gguf", "--speculate", "0").status());
        assertEquals(2, run("pkg", "m.gguf", "--speculate", "9").status());
        assertEquals(2, run("pkg", "m.gguf", "--speculate", "3", "--media", "8").status());
        Run none = run("pkg", "m.gguf", "--speculate", "3", "--backend", "none");
        assertEquals(2, none.status());
        assertTrue(none.err().contains("--speculate"), none.err());
    }

    /**
     * Gemma 4 refuses media rows without a tower; {@link HloCheckTool#withMediaStandIn} gives it a
     * stand-in, so {@code --media} works without an mmproj. Other models pass through unchanged.
     */
    @Test
    void aGemma4WithoutTowersTakesMediaRowsThroughTheStandIn() {
        try (Arena arena = Arena.ofShared()) {
            Gemma4 model = Gemma4TinyModel.dense(arena);
            int dim = model.configuration().embeddingLength();
            Vocabulary vocabulary =
                    (Vocabulary)
                            Proxy.newProxyInstance(
                                    Vocabulary.class.getClassLoader(),
                                    new Class<?>[] {Vocabulary.class},
                                    (p, m, a) -> {
                                        if (m.getName().equals("findId")) {
                                            return OptionalInt.of(7);
                                        }
                                        throw new UnsupportedOperationException(m.getName());
                                    });
            Tokenizer tok =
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
            HloCheckTool.Loaded loaded = new HloCheckTool.Loaded(model, tok, dim);
            var rows = HloCheckTool.mediaRows(arena, 6, dim);
            assertThrows(UnsupportedOperationException.class, () -> media(model, rows));

            HloCheckTool.Loaded standIn = HloCheckTool.withMediaStandIn(loaded);
            assertNotSame(model, standIn.model());
            assertSame(tok, standIn.tokenizer());
            assertEquals(dim, standIn.dim());
            float[] logits = media(standIn.model(), rows);
            for (float v : logits) {
                assertTrue(Float.isFinite(v));
            }

            HloCheckTool.Loaded llama = new HloCheckTool.Loaded(null, tok, dim);
            assertSame(llama, HloCheckTool.withMediaStandIn(llama));
        }
    }

    /** The last row's logits after a prompt and {@code rows} as one bidirectional block. */
    @SuppressWarnings("unchecked")
    private static float[] media(
            LanguageModel<?, ?, ?> m,
            com.qxotic.jota.memory.MemoryView<java.lang.foreign.MemorySegment> rows) {
        var model = (LanguageModel<?, ?, ContextState>) m;
        try (ContextState s = model.newState(40, 16)) {
            model.ingest(s, Batch.prefill(new int[] {3, 1, 4}));
            model.ingest(s, Batch.embeddings(rows, 6));
            return Views.toFloatArray(
                    (com.qxotic.jota.memory.MemoryView<java.lang.foreign.MemorySegment>)
                            model.logits(s, 0),
                    "logits");
        }
    }
}
