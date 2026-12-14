package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * Opt-in: a package run outside the JVM. {@code tools/run_package.py} reads the package directory
 * and the GGUF alone (no jinfer code: its own GGUF reader, the manifest's slots, entry selection
 * and state carried between calls) and runs the program on jaxlib's XLA CPU ({@code
 * -Dstablehlo.jax.python=…/jota-stablehlo/tools/jax-python.sh}) or on IREE's Python compiler and
 * runtime ({@code -Dstablehlo.iree.python=tools/iree-python.sh}); its logits after each batch are
 * compared with the Java model's on the same batches.
 */
class HloPackagePythonTest {

    private static final Path TOOL = Path.of("tools/run_package.py");

    /** run_package.py's backends, each with the property naming its Python. */
    enum PythonBackend {
        XLA("stablehlo.jax.python"),
        IREE("stablehlo.iree.python");

        final String property;

        PythonBackend(String property) {
            this.property = property;
        }

        String python() {
            String v = System.getProperty(property);
            assumeTrue(v != null && !v.isBlank(), "-D" + property + " not given");
            return v;
        }
    }

    @TempDir Path dir;

    static Stream<Arguments> backendsAndModes() {
        return Stream.of(PythonBackend.values())
                .flatMap(
                        b ->
                                Stream.of(HloExports.WeightMode.F32, HloExports.WeightMode.BF16)
                                        .map(m -> Arguments.of(b, m)));
    }

    /** Synthetic Llama (every bias), prefill over a full and a padded bucket, then steps. */
    @ParameterizedTest
    @MethodSource("backendsAndModes")
    void syntheticLlamaMatchesTheJavaModel(PythonBackend backend, HloExports.WeightMode mode)
            throws Exception {
        String python = backend.python();
        var config = SyntheticLlamaGguf.config(2);
        Path file = dir.resolve("synthetic-llama.gguf");
        SyntheticLlamaGguf.write(config, 11, file);
        // the program's own accuracy (f32: interpreter / XLA vs Java ≈ 3.5e-4); BF16 weights
        // round the matrices, the Java model reads f32
        double tol = mode == HloExports.WeightMode.BF16 ? 5e-2 : 1e-3;
        Result r =
                compare(
                        python,
                        backend,
                        file,
                        SyntheticLlamaGguf.tokenizer(config.vocabularySize()),
                        new HloExports.Settings(32, new int[] {1, 8}, mode),
                        List.of(new int[] {3, 14, 15, 9, 26, 5, 35, 8, 9, 7, 9}),
                        4,
                        true);
        System.out.printf(
                "python package %s on %s: max |Δlogit| %.2e vs Java, %.2e vs the interpreter%n",
                mode, backend, r.maxDiff, r.maxDiffProgram);
        assertTrue(r.maxDiffProgram < 1e-5, "vs the interpreter " + r.maxDiffProgram);
        assertTrue(r.maxDiff < tol, "vs Java " + r.maxDiff);
        assertEquals(r.batches, r.agree, "top-1");
    }

    /**
     * Every exporter's tiny package ({@link TinyExportsTest}) on random weights ({@link
     * SyntheticGguf}): run_package.py against the same package on the jota interpreter, batch by
     * batch (padded prefill, full prefill, two steps). This runs each family's exported files on an
     * outside runtime; the parity tests compare the same programs with the Java models.
     */
    @ParameterizedTest
    @EnumSource(PythonBackend.class)
    void everyTinyPackageMatchesTheInterpreter(PythonBackend backend) throws Exception {
        String python = backend.python();
        Path tiny = Files.createDirectories(dir.resolve("tiny"));
        TinyExportsTest.write(tiny, false);
        List<String> failed = new ArrayList<>();
        for (Path pkg : TinyExportsTest.packages(tiny)) {
            ProgramPackage p = ProgramPackage.read(pkg);
            Path gguf = tiny.resolve(pkg.getFileName() + ".synthetic.gguf");
            SyntheticGguf.write(p.model().manifest(), 7, gguf);
            List<int[]> batches = new ArrayList<>(SyntheticGgufTest.feed(p.vocabularySize()));
            if (pkg.getFileName().toString().startsWith("tiny-qwen4exp")) {
                // past Qwen4's dense prefix (19 positions): rows the QSA indexer selects for
                batches.add(new int[] {4, 8, 15, 16, 23, 42, 7, 1});
                batches.add(new int[] {6});
                batches.add(new int[] {9});
            }
            List<float[]> want = new ArrayList<>();
            try (Arena arena = Arena.ofShared()) {
                var runner = HloPackages.open(pkg, gguf, "interpreter", arena).runner();
                for (int[] b : batches) {
                    want.add(runner.forward(b));
                }
            }
            Path logitsFile = tiny.resolve(pkg.getFileName() + ".f32");
            run(pythonCommand(python, backend, pkg, gguf, logitsFile, batches));
            FloatBufferReader got = new FloatBufferReader(Files.readAllBytes(logitsFile));
            int vocab = p.vocabularySize();
            assertEquals((long) batches.size() * vocab * Float.BYTES, got.bytes(), pkg + " size");
            double maxDiff = 0, maxAbs = 0;
            int agree = 0;
            for (int i = 0; i < batches.size(); i++) {
                float[] row = got.row(i, vocab);
                for (int v = 0; v < vocab; v++) {
                    maxDiff = Math.max(maxDiff, Math.abs(want.get(i)[v] - row[v]));
                    maxAbs = Math.max(maxAbs, Math.abs(want.get(i)[v]));
                }
                agree += argmax(want.get(i)) == argmax(row) ? 1 : 0;
            }
            String line =
                    String.format(
                            "%s on %s: top-1 %d/%d, max |Δ| %.2e of %.2f",
                            pkg.getFileName(), backend, agree, batches.size(), maxDiff, maxAbs);
            System.out.println(line);
            // 5e-4, as the parity tests' XLA tolerance: Gemma 4's scale-1 attention amplifies
            // rounding (jaxlib 3.6e-4 of 1.42 there; every other family within 4e-5)
            if (maxDiff > 5e-4 * Math.max(1, maxAbs) || agree != batches.size()) {
                failed.add(line);
            }
        }
        assertEquals(List.of(), failed);
    }

    /**
     * Opt-in real checkpoint ({@code -Djinfer.hlo.serve.gguf} / {@code JINFER_HLO_SERVE_GGUF}, else
     * {@code JINFER_QWEN35_GGUF}): raw weights (block formats decoded in the program), teacher
     * forcing on the Java model's greedy tokens; top-1 agreement ≥ 90%.
     */
    @ParameterizedTest
    @EnumSource(PythonBackend.class)
    void realModelMatchesTheJavaModel(PythonBackend backend) throws Exception {
        String python = backend.python();
        String gguf = setting("jinfer.hlo.serve.gguf", "JINFER_HLO_SERVE_GGUF");
        if (gguf == null) {
            gguf = setting("jinfer.qwen35.gguf", "JINFER_QWEN35_GGUF");
        }
        assumeTrue(gguf != null && Files.isRegularFile(Path.of(gguf)), "no GGUF given");
        Path file = Path.of(gguf);
        int steps = 24;
        Result r =
                compare(
                        python,
                        backend,
                        file,
                        null,
                        new HloExports.Settings(128, new int[] {1, 16}, HloExports.WeightMode.RAW),
                        null,
                        steps,
                        false);
        System.out.printf(
                "python package %s on %s: top-1 %d/%d, max |Δlogit| %.4f%n",
                file.getFileName(), backend, r.agree, r.batches, r.maxDiff);
        assertTrue(r.agree >= r.batches * 9 / 10, "top-1 agreement " + r.agree);
    }

    /**
     * The IREE module is shared both ways through the package: run_package.py names it with {@link
     * IreeHloRunner}'s cache key (compiler revision, flags, program text), so a module Python
     * compiled is read by the Java backend and the other way round; on the same module both give
     * bit-identical logits. Needs the Java backend's IREE libraries too ({@code
     * JOTA_IREE_COMPILER_LIB} = the venv's {@code libIREECompiler.so}, {@code
     * JOTA_IREE_RUNTIME_LIB}).
     */
    @Test
    void ireeModuleIsSharedWithTheJavaBackend() throws Exception {
        String python = PythonBackend.IREE.python();
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), "no IREE compiler library");
        assumeTrue(config.runtimeLibrary().isPresent(), "no IREE runtime library");
        var llama = SyntheticLlamaGguf.config(2);
        Path file = dir.resolve("synthetic-llama.gguf");
        SyntheticLlamaGguf.write(llama, 11, file);
        var tokenizer = SyntheticLlamaGguf.tokenizer(llama.vocabularySize());
        var settings = new HloExports.Settings(32, new int[] {1, 8}, HloExports.WeightMode.F32);
        List<int[]> prompt = List.of(new int[] {3, 14, 15, 9, 26, 5, 35, 8, 9, 7, 9});

        // Python first: compiles, saves iree/<key>.vmfb; the Java backend reads it
        Result py =
                compare(python, PythonBackend.IREE, file, tokenizer, settings, prompt, 2, false);
        assertTrue(py.log().contains("cached as iree/"), py.log());
        Path module = onlyModule(py.pkgDir());
        Files.setLastModifiedTime(module, FileTime.fromMillis(0));
        try (Arena arena = Arena.ofShared()) {
            var runner = HloPackages.open(py.pkgDir(), file, "iree", arena).runner();
            assertInstanceOf(IreeHloRunner.class, runner);
            for (int i = 0; i < py.fed().size(); i++) {
                assertArrayEquals(py.python().get(i), runner.forward(py.fed().get(i)), 0f);
            }
        }
        assertEquals(module, onlyModule(py.pkgDir()), "the Java backend compiled another module");
        assertEquals(FileTime.fromMillis(0), Files.getLastModifiedTime(module), "rewritten");

        // Java first: the module it saves is the one Python reads
        Files.delete(module);
        try (Arena arena = Arena.ofShared()) {
            HloPackages.open(py.pkgDir(), file, "iree", arena);
        }
        assertEquals(module, onlyModule(py.pkgDir()), "keys differ");
        Result again =
                compare(python, PythonBackend.IREE, file, tokenizer, settings, prompt, 2, false);
        assertEquals(py.pkgDir(), again.pkgDir());
        assertTrue(again.log().contains("(cached)"), again.log());
        for (int i = 0; i < py.python().size(); i++) {
            assertArrayEquals(py.python().get(i), again.python().get(i), 0f);
        }
    }

    private static Path onlyModule(Path pkgDir) throws Exception {
        try (Stream<Path> files = Files.list(pkgDir.resolve("iree"))) {
            List<Path> all = files.toList();
            assertEquals(1, all.size(), all.toString());
            assertTrue(all.get(0).toString().endsWith(".vmfb"), all.toString());
            return all.get(0);
        }
    }

    /**
     * {@code maxDiff}: Python vs the Java model; {@code maxDiffProgram}: Python vs the same package
     * on the jota interpreter in this JVM (NaN when not run), which isolates the loader (weights,
     * state, entry selection) from the program's own accuracy.
     */
    private record Result(
            int batches,
            int agree,
            double maxDiff,
            double maxDiffProgram,
            Path pkgDir,
            String log,
            List<int[]> fed,
            List<float[]> python) {}

    /**
     * Exports {@code file}'s package, feeds the Java model {@code prompt} (else an encoded English
     * prompt) and then {@code steps} of its own greedy tokens, one batch each; runs the package on
     * the same batches in Python; compares the logits after each batch.
     */
    @SuppressWarnings("unchecked")
    private Result compare(
            String python,
            PythonBackend backend,
            Path file,
            com.qxotic.toknroll.Tokenizer tokenizer,
            HloExports.Settings settings,
            List<int[]> prompt,
            int steps,
            boolean interpreter)
            throws Exception {
        List<int[]> batches = new ArrayList<>();
        List<float[]> expected = new ArrayList<>();
        List<float[]> program = new ArrayList<>();
        Path pkgDir;
        try (Arena arena = Arena.ofShared()) {
            System.clearProperty("jinfer.hlo.backend");
            LoadedModel<?> loaded =
                    tokenizer == null
                            ? Models.load(file, arena)
                            : Models.load(file, arena, Map.of(), tokenizer);
            var java = (LanguageModel<?, ?, ContextState>) loaded.model();
            GGUF g;
            Map<String, MemoryView<MemorySegment>> tensors;
            try (FileChannel ch = FileChannel.open(file, StandardOpenOption.READ)) {
                g = ModelLoader.readGguf(ch, file.getFileName().toString());
                tensors = ModelLoader.loadTensors(ch, g, arena);
            }
            pkgDir =
                    HloPackages.exportOrRead(java, g, tensors, settings, dir.resolve("packages"))
                            .dir();
            List<int[]> feed =
                    prompt != null
                            ? new ArrayList<>(prompt)
                            : new ArrayList<>(
                                    List.of(
                                            loaded.tokenizer()
                                                    .encodeToArray(
                                                            "The three primary colors are red,")));
            int total = feed.size() + steps;
            try (ContextState s = java.newState(settings.contextCapacity(), 32)) {
                for (int i = 0; i < total; i++) {
                    int[] b = feed.get(i);
                    java.ingest(s, b.length == 1 ? Batch.step(b[0]) : Batch.prefill(b));
                    float[] logits =
                            Views.toFloatArray(
                                    (MemoryView<MemorySegment>) java.logits(s, 0), "logits");
                    batches.add(b);
                    expected.add(logits);
                    if (i + 1 == feed.size() && feed.size() < total) {
                        feed.add(new int[] {argmax(logits)});
                    }
                }
            }
            if (interpreter) {
                var runner = HloPackages.open(pkgDir, file, "interpreter", arena).runner();
                for (int[] b : batches) {
                    program.add(runner.forward(b));
                }
            }
        }

        Path logitsFile = dir.resolve("python-logits.f32");
        String log = run(pythonCommand(python, backend, pkgDir, file, logitsFile, batches));

        FloatBufferReader actual = new FloatBufferReader(Files.readAllBytes(logitsFile));
        int vocab = expected.get(0).length;
        assertEquals((long) batches.size() * vocab * Float.BYTES, actual.bytes(), "logits size");
        int agree = 0;
        List<float[]> got = new ArrayList<>();
        double maxDiff = 0, maxDiffProgram = interpreter ? 0 : Double.NaN;
        for (int i = 0; i < batches.size(); i++) {
            float[] want = expected.get(i);
            float[] row = actual.row(i, vocab);
            got.add(row);
            for (int v = 0; v < vocab; v++) {
                maxDiff = Math.max(maxDiff, Math.abs(want[v] - row[v]));
                if (interpreter) {
                    maxDiffProgram = Math.max(maxDiffProgram, Math.abs(program.get(i)[v] - row[v]));
                }
            }
            agree += argmax(want) == argmax(row) ? 1 : 0;
        }
        return new Result(
                batches.size(), agree, maxDiff, maxDiffProgram, pkgDir, log, batches, got);
    }

    /** run_package.py on {@code pkgDir} and {@code gguf}, one {@code --feed} per batch. */
    private static List<String> pythonCommand(
            String python,
            PythonBackend backend,
            Path pkgDir,
            Path gguf,
            Path logitsFile,
            List<int[]> batches) {
        List<String> command =
                new ArrayList<>(
                        List.of(
                                python,
                                TOOL.toAbsolutePath().toString(),
                                pkgDir.toString(),
                                gguf.toString(),
                                "--backend",
                                backend.name().toLowerCase(java.util.Locale.ROOT),
                                "--logits",
                                logitsFile.toString()));
        for (int[] b : batches) {
            command.add("--feed");
            command.add(IntStream.of(b).mapToObj(String::valueOf).collect(Collectors.joining(",")));
        }
        return command;
    }

    private static String run(List<String> command) throws Exception {
        Process p = new ProcessBuilder(command).redirectErrorStream(true).start();
        String log = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        assertEquals(0, p.waitFor(), log);
        System.out.print(log);
        return log;
    }

    /** Little-endian f32 rows of a file. */
    private record FloatBufferReader(byte[] data) {
        long bytes() {
            return data.length;
        }

        float[] row(int i, int n) {
            float[] out = new float[n];
            ByteBuffer.wrap(data, i * n * Float.BYTES, n * Float.BYTES)
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .asFloatBuffer()
                    .get(out);
            return out;
        }
    }

    private static String setting(String property, String env) {
        String v = System.getProperty(property);
        return v != null && !v.isBlank() ? v : System.getenv(env);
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
