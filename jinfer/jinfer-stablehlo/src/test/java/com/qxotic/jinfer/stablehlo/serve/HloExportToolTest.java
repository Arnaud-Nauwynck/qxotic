package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.JsonCodec;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.op.FuncOp;
import com.qxotic.jota.stablehlo.portable.PortableArtifact;
import com.qxotic.jota.stablehlo.text.MlirParser;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.verify.Verifier;
import com.qxotic.toknroll.Tokenizer;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * {@link HloExportTool}: a GGUF exported into a named package directory, readable by every package
 * reader, the same package (same key) as the provider's cache holds, with per-entry programs and
 * the sidecar; usage errors refused.
 */
class HloExportToolTest {

    private static final int CONTEXT = 32;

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

    private HloExportTool.Result export(String... extra) throws Exception {
        String[] base = {
            file.toString(),
            "--out",
            dir.resolve("out").toString(),
            "--context",
            String.valueOf(CONTEXT),
            "--prefill",
            "8"
        };
        String[] argv = new String[base.length + extra.length];
        System.arraycopy(base, 0, argv, 0, base.length);
        System.arraycopy(extra, 0, argv, base.length, extra.length);
        return HloExportTool.export(HloExportTool.parse(argv), quiet(), tokenizer);
    }

    private static PrintStream quiet() {
        return new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8);
    }

    @Test
    void writesANamedPackageEqualToTheCachedOne() throws Exception {
        HloExportTool.Result r = export("--entries");
        assertEquals(
                dir.resolve("out").resolve("synthetic-llama.ctx32.p8.f32"),
                r.dir(),
                "default name");
        assertTrue(ProgramPackage.exists(r.dir()));
        ProgramPackage read = ProgramPackage.read(r.dir());
        assertEquals(r.pkg().key(), read.key());
        assertEquals(r.pkg().model().manifest(), read.model().manifest());

        // the provider's cache key for the same settings
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            GGUF g;
            Map<String, MemoryView<MemorySegment>> tensors;
            try (FileChannel ch = FileChannel.open(file, StandardOpenOption.READ)) {
                g = ModelLoader.readGguf(ch, file.getFileName().toString());
                tensors = ModelLoader.loadTensors(ch, g, arena);
            }
            assertEquals(
                    HloPackages.key(
                            java,
                            g,
                            tensors,
                            new HloExports.Settings(
                                    CONTEXT, new int[] {1, 8}, HloExports.WeightMode.F32)),
                    read.key());
        }

        // per-entry programs: one public @main each, text and portable artifact
        for (EntryPoint e : read.model().manifest().entryPoints()) {
            Path text = r.dir().resolve("entries").resolve(e.function() + ".mlir");
            Program p = MlirParser.parse(Files.readString(text));
            assertEquals(List.of(), Verifier.verify(p), e.function());
            List<String> publics =
                    p.operations().stream()
                            .filter(op -> op.name().equals("func.func"))
                            .map(FuncOp::new)
                            .filter(f -> !f.symVisibility().orElse("").equals("private"))
                            .map(FuncOp::symName)
                            .toList();
            assertEquals(List.of("main"), publics, e.function());
            Program bc =
                    PortableArtifact.deserialize(
                            r.dir().resolve("entries").resolve(e.function() + ".vhlo.bc"));
            assertTrue(bc.function("main").isPresent());
        }

        // the sidecar
        Map<?, ?> sidecar =
                (Map<?, ?>)
                        JsonCodec.parse(
                                Files.readString(r.dir().resolve(HloExportTool.EXPORT_JSON)));
        assertEquals(read.key(), sidecar.get("key"));
        assertEquals("llama", sidecar.get("ggufArchitecture"));
        Map<?, ?> entries = (Map<?, ?>) sidecar.get("entries");
        assertEquals(List.of("decode", "prefill_8"), List.copyOf(entries.keySet()));
        assertTrue(
                ((Number) ((Map<?, ?>) entries.get("decode")).get("operations")).longValue() > 0);
    }

    /** The written package runs from the GGUF alone, like the Java model. */
    @Test
    void packageRunsLikeTheJavaModel() throws Exception {
        HloExportTool.Result r = export();
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            HloLanguageModel<HloPackages.PackagedConfiguration> model =
                    HloPackages.open(r.dir(), file, "interpreter", arena);
            int[] prompt = {3, 1, 4, 1, 5};
            try (ContextState j = java.newState(CONTEXT, 8);
                    ContextState h = model.newState(CONTEXT, 8)) {
                ingest(java, j, Batch.prefill(prompt));
                ingest(model, h, Batch.prefill(prompt));
                for (int t : new int[] {9, 2}) {
                    ingest(java, j, Batch.step(t));
                    ingest(model, h, Batch.step(t));
                    float[] a = logits(java, j), b = logits(model, h);
                    float max = 0;
                    for (int i = 0; i < a.length; i++) {
                        max = Math.max(max, Math.abs(a[i] - b[i]));
                    }
                    assertTrue(max < 3e-4, "decode " + t + ": max |Δ| " + max);
                }
            }
        }
    }

    /** {@code --only decode}: one entry, the same function as in the whole export, and it runs. */
    @Test
    void onlyKeepsTheNamedEntriesUnchanged() throws Exception {
        HloExportTool.Result whole = export();
        HloExportTool.Result only = export("--only", "decode");
        assertEquals(
                "synthetic-llama.ctx32.p8.f32.only-decode", only.dir().getFileName().toString());
        ProgramPackage read = ProgramPackage.read(only.dir());
        assertEquals(whole.pkg().key() + "+only:decode", read.key());
        ProgramManifest m = read.model().manifest();
        assertEquals(
                List.of("decode"), m.entryPoints().stream().map(EntryPoint::function).toList());
        assertEquals(whole.pkg().model().manifest().weights(), m.weights());
        assertEquals(whole.pkg().model().manifest().state(), m.state());
        assertTrue(read.model().program().function("prefill_8").isEmpty());
        assertEquals(
                MlirPrinter.print(
                        whole.pkg().model().program().function("decode").orElseThrow().operation()),
                MlirPrinter.print(
                        read.model().program().function("decode").orElseThrow().operation()),
                "decode is the same function");
        assertEquals(List.of(), Verifier.verify(read.model().program()));
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            HloLanguageModel<HloPackages.PackagedConfiguration> model =
                    HloPackages.open(only.dir(), file, "interpreter", arena);
            try (ContextState j = java.newState(CONTEXT, 8);
                    ContextState h = model.newState(CONTEXT, 8)) {
                for (int t : new int[] {3, 1, 4}) { // decode entries only: one token a call
                    ingest(java, j, Batch.step(t));
                    ingest(model, h, Batch.step(t));
                }
                float[] a = logits(java, j), b = logits(model, h);
                float max = 0;
                for (int i = 0; i < a.length; i++) {
                    max = Math.max(max, Math.abs(a[i] - b[i]));
                }
                assertTrue(max < 3e-4, "max |Δ| " + max);
            }
        }
        assertThrows(HloExportTool.UsageException.class, () -> export("--only", "nope"));
        assertThrows(
                HloExportTool.UsageException.class,
                () -> HloExportTool.parse("m.gguf", "--out", "x", "--only", "decode,"));
    }

    @Test
    void refusesToOverwriteWithoutForce() throws Exception {
        HloExportTool.Result first = export();
        assertThrows(HloExportTool.UsageException.class, this::export);
        HloExportTool.Result again = export("--force");
        assertEquals(first.dir(), again.dir());
        assertEquals(first.pkg().key(), again.pkg().key());
        // not a package: never deleted, even with --force
        Path other = dir.resolve("out").resolve("mine");
        Files.createDirectories(other);
        Files.writeString(other.resolve("notes.txt"), "keep");
        assertThrows(HloExportTool.UsageException.class, () -> export("--name", "mine", "--force"));
        assertTrue(Files.exists(other.resolve("notes.txt")));
    }

    @Test
    void warnsAboutSettingsTheModelIgnores() throws Exception {
        HloExportTool.Result r = export("--media", "4", "--draft", "2");
        assertTrue(r.warnings().stream().anyMatch(w -> w.contains("--media ignored")), "media");
        assertTrue(r.warnings().stream().anyMatch(w -> w.contains("--draft ignored")), "draft");
        assertTrue(
                r.pkg().model().manifest().entries(EntryPoint.Kind.EMBED).isEmpty(),
                "no embed entries for llama");
        assertEquals(
                "synthetic-llama.ctx32.p8.f32",
                r.dir().getFileName().toString(),
                "named after what was exported");
    }

    @Test
    void usage() {
        PrintStream q = quiet();
        assertEquals(0, HloExportTool.run(new String[] {"--help"}, q, q));
        assertEquals(2, HloExportTool.run(new String[] {}, q, q));
        assertEquals(2, HloExportTool.run(new String[] {file.toString()}, q, q), "no --out");
        assertEquals(
                2,
                HloExportTool.run(
                        new String[] {file.toString(), "--out", "x", "--weights", "f8"}, q, q));
        assertEquals(
                2,
                HloExportTool.run(
                        new String[] {file.toString(), "--out", "x", "--vision", "16"}, q, q),
                "--vision without --mmproj");
        assertEquals(
                "m.ctx4096.p32-128.raw.d3.m64",
                HloExportTool.parse(
                                "m.gguf",
                                "--out",
                                "x",
                                "--prefill",
                                "128,32",
                                "--weights",
                                "raw",
                                "--draft",
                                "3",
                                "--media",
                                "64")
                        .name());
        assertEquals(
                "m.ctx64.p1.f32",
                HloExportTool.parse("m.gguf", "--out", "x", "--context", "64", "--prefill", "1")
                        .name());
        assertFalse(HloExportTool.parse("m.gguf", "--out", "x").entries(), "entries are opt-in");
    }

    @SuppressWarnings("unchecked")
    private static void ingest(LanguageModel<?, ?, ?> m, ContextState s, Batch b) {
        ((LanguageModel<?, ?, ContextState>) m).ingest(s, b);
    }

    @SuppressWarnings("unchecked")
    private static float[] logits(LanguageModel<?, ?, ?> m, ContextState s) {
        return Views.toFloatArray(
                (MemoryView<MemorySegment>) ((LanguageModel<?, ?, ContextState>) m).logits(s, 0),
                "logits");
    }
}
