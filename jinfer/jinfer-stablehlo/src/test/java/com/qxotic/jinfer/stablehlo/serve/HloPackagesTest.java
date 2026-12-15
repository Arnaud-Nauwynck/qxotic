package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints;
import com.qxotic.jinfer.stablehlo.program.KvCheckpoints.Part;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.stablehlo.ir.StructuralEquality;
import com.qxotic.toknroll.Tokenizer;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.FileTime;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Packaging: an exported model saved as {@link ProgramPackage} reads back as the same program and
 * manifest, is found again under its key instead of exported, and runs from the package and the
 * GGUF alone (no model code) like the Java model, checkpoints included.
 */
class HloPackagesTest {

    private static final int CONTEXT = 32;
    private static final double TOL = 3e-4;
    private static final HloExports.Settings SETTINGS =
            new HloExports.Settings(CONTEXT, new int[] {1, 8}, HloExports.WeightMode.F32);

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

    @AfterEach
    void clearSettings() {
        for (String k :
                new String[] {
                    "jinfer.hlo.backend",
                    "jinfer.hlo.context",
                    "jinfer.hlo.prefill",
                    "jinfer.hlo.cache",
                    "jinfer.hlo.packages"
                }) {
            System.clearProperty(k);
        }
    }

    /** The GGUF of {@code f} and its tensors, mapped for {@code arena}. */
    private record Gguf(GGUF gguf, Map<String, MemoryView<MemorySegment>> tensors) {
        static Gguf of(Path f, Arena arena) throws Exception {
            try (FileChannel ch = FileChannel.open(f, StandardOpenOption.READ)) {
                GGUF g = ModelLoader.readGguf(ch, f.getFileName().toString());
                return new Gguf(g, ModelLoader.loadTensors(ch, g, arena));
            }
        }
    }

    @Test
    void writesAndReadsBack() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            Gguf g = Gguf.of(file, arena);
            Path cache = dir.resolve("packages");
            HloPackages.Packaged first =
                    HloPackages.exportOrRead(java, g.gguf(), g.tensors(), SETTINGS, cache);
            assertFalse(first.cached());
            assertEquals(cache.resolve(first.pkg().key()), first.dir());
            assertTrue(ProgramPackage.exists(first.dir()));
            assertTrue(
                    Files.readString(first.dir().resolve(ProgramPackage.MANIFEST))
                            .contains("\"stablehlo\": \"" + ProgramPackage.OLDEST_TARGET + "\""),
                    "artifact for the oldest StableHLO version (jaxlib reads it)");
            try (Stream<Path> files = Files.list(cache)) {
                assertEquals(List.of(first.dir()), files.toList(), "no temporary left");
            }

            first.pkg().write(first.dir()); // a writer that lost the race keeps the package
            try (Stream<Path> files = Files.list(cache)) {
                assertEquals(List.of(first.dir()), files.toList(), "still one package");
            }

            HloPackages.Packaged second =
                    HloPackages.exportOrRead(java, g.gguf(), g.tensors(), SETTINGS, cache);
            assertTrue(second.cached());
            ProgramPackage a = first.pkg(), b = second.pkg();
            assertEquals(a.key(), b.key());
            assertEquals(
                    Optional.empty(),
                    StructuralEquality.diff(a.model().program(), b.model().program()));
            assertEquals(a.model().manifest(), b.model().manifest());
            assertEquals(a.vocabularySize(), b.vocabularySize());
            assertEquals(java.configuration().maxContextLength(), b.maxContextLength());
            assertEquals(a.weightFallbacks(), b.weightFallbacks());
            assertEquals(
                    a.checkpoints().orElseThrow().parts(), b.checkpoints().orElseThrow().parts());
            assertEquals(
                    a.model().program().name(), b.model().program().name(), "module name (IREE)");
        }
    }

    @Test
    void keyFollowsWhatTheProgramDependsOn() throws Exception {
        Path other = dir.resolve("other.gguf");
        SyntheticLlamaGguf.write(SyntheticLlamaGguf.config(2), 12, other); // other weights
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            Gguf g = Gguf.of(file, arena);
            String key = HloPackages.key(java, g.gguf(), g.tensors(), SETTINGS);
            assertEquals(key, HloPackages.key(java, g.gguf(), g.tensors(), SETTINGS));
            assertEquals(
                    key, HloPackages.key(java, Gguf.of(file, arena).gguf(), g.tensors(), SETTINGS));
            for (HloExports.Settings s :
                    new HloExports.Settings[] {
                        new HloExports.Settings(
                                CONTEXT * 2, new int[] {1, 8}, HloExports.WeightMode.F32),
                        new HloExports.Settings(
                                CONTEXT, new int[] {1, 16}, HloExports.WeightMode.F32),
                        new HloExports.Settings(
                                CONTEXT, new int[] {1, 8}, HloExports.WeightMode.BF16)
                    }) {
                assertNotEquals(key, HloPackages.key(java, g.gguf(), g.tensors(), s));
            }
            // small tensors (the synthetic model's are all small) are part of the key
            Gguf o = Gguf.of(other, arena);
            assertNotEquals(key, HloPackages.key(java, o.gguf(), o.tensors(), SETTINGS));
        }
    }

    @Test
    void checkpointLayoutRoundTrips() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            Gguf g = Gguf.of(file, arena);
            ProgramPackage p =
                    HloPackages.exportOrRead(java, g.gguf(), g.tensors(), SETTINGS, null).pkg();
            List<Part> parts =
                    List.of(
                            new Part.Rows("blk.0.key_cache"),
                            new Part.ZeroRows(64),
                            new Part.Whole("blk.1.value_cache"),
                            new Part.Zeros(12, false, "an MTP hidden row"),
                            new Part.Zeros(4, true, "an M-RoPE delta"));
            ProgramPackage q =
                    new ProgramPackage(
                            p.key(),
                            p.model(),
                            p.vocabularySize(),
                            p.maxContextLength(),
                            Map.of(),
                            Optional.of(KvCheckpoints.of(parts)));
            q.write(dir.resolve("q"));
            ProgramPackage r = ProgramPackage.read(dir.resolve("q"));
            assertEquals(parts, r.checkpoints().orElseThrow().parts());
            assertEquals(Map.of(), r.weightFallbacks());
        }
    }

    /** The package and the GGUF alone: same logits and checkpoints as the Java model. */
    @Test
    @SuppressWarnings("unchecked")
    void runsWithoutModelCode() throws Exception {
        Path pkgDir;
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            Gguf g = Gguf.of(file, arena);
            pkgDir =
                    HloPackages.exportOrRead(
                                    java, g.gguf(), g.tensors(), SETTINGS, dir.resolve("p"))
                            .dir();
        }
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            HloLanguageModel<HloPackages.PackagedConfiguration> model =
                    HloPackages.open(pkgDir, file, "interpreter", arena);
            // the same model exported in memory (no package): bit-identical logits
            Gguf g = Gguf.of(file, arena);
            ExportedModel fresh = HloExports.export(java, g.gguf(), g.tensors(), SETTINGS);
            InterpreterHloRunner freshRunner = new InterpreterHloRunner(fresh);
            freshRunner.bindWeights(GgufWeights.of(g.tensors(), GgufWeights.TIED_OUTPUT));
            HloLanguageModel<?> inMemory =
                    new HloLanguageModel<>(java.configuration(), fresh, freshRunner);
            assertEquals(
                    java.configuration().vocabularySize(), model.configuration().vocabularySize());
            CheckpointCodec<ContextState> jc =
                    (CheckpointCodec<ContextState>)
                            (CheckpointCodec<?>) java.checkpointCodec().orElseThrow();
            CheckpointCodec<ContextState> hc =
                    (CheckpointCodec<ContextState>)
                            (CheckpointCodec<?>) model.checkpointCodec().orElseThrow();
            int[] prompt = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3};
            try (ContextState j = java.newState(CONTEXT, 16);
                    ContextState h = model.newState(CONTEXT, 16);
                    ContextState f = inMemory.newState(CONTEXT, 16);
                    ContextState restored = model.newState(CONTEXT, 16)) {
                ingest(java, j, Batch.prefill(prompt));
                ingest(model, h, Batch.prefill(prompt));
                ingest(inMemory, f, Batch.prefill(prompt));
                // the package is checked bit-exact against the in-memory export; against Java at
                // the decode steps below, as HloLanguageModelTest does (this 10-row prefill's last
                // row is 5.7e-4 from Java's with or without a package)
                assertArrayEquals(logits(inMemory, f), logits(model, h), 0f, "prefill vs export");
                for (int t : new int[] {5, 8, 9}) {
                    ingest(java, j, Batch.step(t));
                    ingest(model, h, Batch.step(t));
                    ingest(inMemory, f, Batch.step(t));
                    assertArrayEquals(
                            logits(inMemory, f), logits(model, h), 0f, "decode vs export");
                    assertClose(logits(java, j), logits(model, h), "decode " + t);
                }
                // Java checkpoint -> packaged model
                int n = j.position();
                assertEquals(jc.byteSize(n), hc.byteSize(n));
                MemorySegment blob = arena.allocate(jc.byteSize(n));
                jc.capture(j, 0, n, blob);
                hc.restore(restored, 0, n, blob);
                restored.resumeAt(n);
                ingest(java, j, Batch.step(7));
                ingest(model, restored, Batch.step(7));
                assertClose(logits(java, j), logits(model, restored), "restored");
            }
        }
    }

    /**
     * {@link HloPackages#open} maps the GGUF only while it binds the weights (every runner copies
     * them): once it returns, the file is no longer mapped, and the model still runs.
     */
    @Test
    void unmapsTheGgufOnceBound() throws Exception {
        Path maps = Path.of("/proc/self/maps");
        assumeTrue(Files.isReadable(maps), "no /proc/self/maps");
        Path pkgDir;
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            Gguf g = Gguf.of(file, arena);
            pkgDir =
                    HloPackages.exportOrRead(
                                    java, g.gguf(), g.tensors(), SETTINGS, dir.resolve("p"))
                            .dir();
        }
        Path only = Files.copy(file, dir.resolve("opened-only.gguf")); // mapped by open alone
        try (Arena arena = Arena.ofShared()) {
            HloLanguageModel<HloPackages.PackagedConfiguration> model =
                    HloPackages.open(pkgDir, only, "interpreter", arena);
            String name = only.getFileName().toString();
            assertTrue(
                    Files.readAllLines(maps).stream().noneMatch(l -> l.endsWith(name)),
                    "the GGUF is still mapped after open");
            try (ContextState s = model.newState(CONTEXT, 16)) {
                ingest(model, s, Batch.prefill(new int[] {3, 1, 4}));
                float[] l = logits(model, s);
                assertEquals(model.configuration().vocabularySize(), l.length);
                for (float v : l) {
                    assertTrue(Float.isFinite(v));
                }
            }
        }
    }

    /**
     * An {@code Arena.ofAuto()} load (what JinferBench passes): the runner closes with the arena,
     * so the model must keep the arena reachable, or a GC closes the runner under a live model.
     */
    @Test
    void providerModelOutlivesItsAutoArenaReferences() throws Exception {
        System.setProperty("jinfer.hlo.backend", "interpreter");
        System.setProperty("jinfer.hlo.cache", "none");
        System.setProperty("jinfer.hlo.packages", dir.resolve("auto-packages").toString());
        System.setProperty("jinfer.hlo.context", String.valueOf(CONTEXT));
        System.setProperty("jinfer.hlo.prefill", "8");
        HloLanguageModel<?> m =
                assertInstanceOf(
                        HloLanguageModel.class,
                        Models.load(file, Arena.ofAuto(), Map.of(), tokenizer).model());
        float[] before = prefill(m);
        for (int i = 0; i < 5; i++) {
            System.gc();
            Thread.sleep(20); // the arena's cleanup runs on the Cleaner thread
        }
        assertArrayEquals(before, prefill(m), 0f);
    }

    /** Through the provider: the first load writes the package, the next one reads it. */
    @Test
    void providerUsesThePackageCache() throws Exception {
        Path cache = dir.resolve("provider-packages");
        System.setProperty("jinfer.hlo.backend", "interpreter");
        System.setProperty("jinfer.hlo.cache", "none");
        System.setProperty("jinfer.hlo.packages", cache.toString());
        System.setProperty("jinfer.hlo.context", String.valueOf(CONTEXT));
        System.setProperty("jinfer.hlo.prefill", "8");
        float[] first;
        try (Arena arena = Arena.ofShared()) {
            LoadedModel<?> loaded = Models.load(file, arena, Map.of(), tokenizer);
            HloLanguageModel<?> m = assertInstanceOf(HloLanguageModel.class, loaded.model());
            assertTrue(m.checkpointCodec().isPresent());
            first = prefill(m);
        }
        Path pkg;
        try (Stream<Path> files = Files.list(cache)) {
            List<Path> all = files.toList();
            assertEquals(1, all.size(), "one package: " + all);
            pkg = all.get(0);
        }
        // the next load reads that package: same logits
        try (Arena arena = Arena.ofShared()) {
            HloLanguageModel<?> m =
                    (HloLanguageModel<?>) Models.load(file, arena, Map.of(), tokenizer).model();
            assertArrayEquals(first, prefill(m), 0f);
        }
        // proof that it is read, not exported again: a package with a larger context put under
        // the same key is what the next load runs
        try (Arena arena = Arena.ofShared()) {
            System.clearProperty("jinfer.hlo.backend"); // the Java model
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            System.setProperty("jinfer.hlo.backend", "interpreter");
            ProgramPackage p = ProgramPackage.read(pkg);
            Gguf g = Gguf.of(file, arena);
            HloExports.Settings larger =
                    new HloExports.Settings(
                            2 * CONTEXT, new int[] {1, 8}, HloExports.WeightMode.F32);
            ProgramPackage swapped =
                    new ProgramPackage(
                            p.key(),
                            HloExports.export(java, g.gguf(), g.tensors(), larger),
                            p.vocabularySize(),
                            p.maxContextLength(),
                            p.weightFallbacks(),
                            p.checkpoints());
            deleteTree(pkg);
            swapped.write(pkg);
            HloLanguageModel<?> m =
                    (HloLanguageModel<?>) Models.load(file, arena, Map.of(), tokenizer).model();
            assertEquals(2 * CONTEXT, m.runner().manifest().contextCapacity());
        }
    }

    private static float[] prefill(HloLanguageModel<?> m) {
        try (ContextState s = m.newState(CONTEXT, 8)) {
            ingest(m, s, Batch.prefill(new int[] {3, 1, 4, 1, 5}));
            return logits(m, s);
        }
    }

    private static void deleteTree(Path p) throws java.io.IOException {
        try (Stream<Path> walk = Files.walk(p)) {
            for (Path f : walk.sorted(java.util.Comparator.reverseOrder()).toList()) {
                Files.delete(f);
            }
        }
    }

    /** IREE keeps its compiled module in the package and reads it on the next open. */
    @Test
    void ireeModuleIsCachedInThePackage() throws Exception {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        Path pkgDir;
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            Gguf g = Gguf.of(file, arena);
            pkgDir =
                    HloPackages.exportOrRead(
                                    java, g.gguf(), g.tensors(), SETTINGS, dir.resolve("p"))
                            .dir();
        }
        float[][] out = new float[2][];
        for (int round = 0; round < 2; round++) {
            try (Arena arena = Arena.ofShared()) {
                HloLanguageModel<?> m = HloPackages.open(pkgDir, file, "iree", arena);
                assertInstanceOf(IreeHloRunner.class, m.runner());
                try (ContextState s = m.newState(CONTEXT, 8)) {
                    ingest(m, s, Batch.prefill(new int[] {3, 1, 4, 1, 5}));
                    out[round] = logits(m, s);
                }
            }
            try (Stream<Path> files = Files.list(pkgDir.resolve("iree"))) {
                List<Path> vmfb = files.toList();
                assertEquals(1, vmfb.size(), vmfb.toString());
                assertTrue(vmfb.get(0).toString().endsWith(".vmfb"));
                if (round == 0) { // mark it: the second open must read it, not rewrite it
                    Files.setLastModifiedTime(vmfb.get(0), FileTime.fromMillis(0));
                } else {
                    assertEquals(FileTime.fromMillis(0), Files.getLastModifiedTime(vmfb.get(0)));
                }
            }
        }
        assertArrayEquals(out[0], out[1], 0f);
    }

    @Test
    void refusesAnotherFormat() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            Llama java = (Llama) Models.load(file, arena, Map.of(), tokenizer).model();
            Gguf g = Gguf.of(file, arena);
            Path p =
                    HloPackages.exportOrRead(
                                    java, g.gguf(), g.tensors(), SETTINGS, dir.resolve("p"))
                            .dir();
            Path manifest = p.resolve(ProgramPackage.MANIFEST);
            Files.writeString(
                    manifest,
                    Files.readString(manifest)
                            .replaceFirst("\"format\"\\s*:\\s*1", "\"format\": 99"));
            assertThrows(java.io.IOException.class, () -> ProgramPackage.read(p));
            // in the cache: exported instead, the unreadable package left as it is
            HloPackages.Packaged again =
                    HloPackages.exportOrRead(
                            java, g.gguf(), g.tensors(), SETTINGS, dir.resolve("p"));
            assertFalse(again.cached());
            assertEquals(null, again.dir());
            assertTrue(Files.readString(manifest).contains("\"format\": 99"));
        }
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

    private static void assertClose(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what);
        double err = 0;
        for (int i = 0; i < expected.length; i++) {
            err = Math.max(err, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(err < TOL, what + ": max abs err " + err);
    }
}
