package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.ContextConfiguration;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.models.bailingmoe3.BailingMoe3;
import com.qxotic.jinfer.models.gemma4.Gemma4;
import com.qxotic.jinfer.models.gptoss.GptOss;
import com.qxotic.jinfer.models.laguna.Laguna;
import com.qxotic.jinfer.models.lfm2.Lfm2;
import com.qxotic.jinfer.models.lfm3.Lfm3;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.models.maple.Maple;
import com.qxotic.jinfer.models.mellum.Mellum;
import com.qxotic.jinfer.models.nemotronh.NemotronH;
import com.qxotic.jinfer.models.qwen3.Qwen3;
import com.qxotic.jinfer.models.qwen35.Qwen35;
import com.qxotic.jinfer.models.qwen4exp.Qwen4Exp;
import com.qxotic.jinfer.stablehlo.models.bailingmoe3.BailingMoe3HloExporter;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4HloExporter;
import com.qxotic.jinfer.stablehlo.models.gptoss.GptOssHloExporter;
import com.qxotic.jinfer.stablehlo.models.laguna.LagunaHloExporter;
import com.qxotic.jinfer.stablehlo.models.lfm2.Lfm2HloExporter;
import com.qxotic.jinfer.stablehlo.models.lfm3.Lfm3HloExporter;
import com.qxotic.jinfer.stablehlo.models.llama.LlamaHloExporter;
import com.qxotic.jinfer.stablehlo.models.maple.MapleHloExporter;
import com.qxotic.jinfer.stablehlo.models.mellum.MellumHloExporter;
import com.qxotic.jinfer.stablehlo.models.nemotronh.NemotronHHloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen3.Qwen3HloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jota.stablehlo.verify.Verifier;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Opt-in ({@code -Dstablehlo.exportDir=DIR}): every exporter's program for the tiny random
 * configurations of its parity test (one or more variants per architecture), written as packages
 * {@code DIR/tiny-<arch>-<variant>/} (context 64, decode + prefill_8), so every exporter has a
 * program on disk, real checkpoint or not: golden files to diff when the exporters or the block
 * library change, and small inputs for {@code iree-compile} / jaxlib smoke runs. Also writes {@code
 * DIR/tiny-sha256.txt}: {@code sha256(program.mlir)} per package, and {@code
 * DIR/tiny-<arch>-<variant>.synthetic.gguf}: random weights for the package ({@link SyntheticGguf},
 * seed {@link #SEED}), so {@code tools/run_package.py} runs it end to end. {@link
 * #programsMatchTheCommittedHashes} (always on) compares the same hashes with the committed {@link
 * #GOLDEN}.
 *
 * <p>The configurations are the parity tests' (package-private, read by reflection), so what is
 * exported here is what those tests check against the Java models.
 */
class TinyExportsTest {

    private static final int CONTEXT = 64;

    /**
     * Entry rows. 16 is past {@code WeightValues.TILED_MAX_ROWS}: the smaller entries read the tiny
     * models' f32 matrices in place, so only that entry decodes through the ordering barriers that
     * {@link #everyProgramOrdersItsWeightDecodes} counts.
     */
    private static final int[] ROWS = {1, 8, 16};

    /** The committed hashes, relative to the module directory. */
    static final Path GOLDEN =
            Path.of("src/test/resources/com/qxotic/jinfer/stablehlo/serve/tiny-sha256.txt");

    @Test
    void exportsEveryArchitecture() throws Exception {
        String out = System.getProperty("stablehlo.exportDir");
        assumeTrue(out != null && !out.isBlank(), "no -Dstablehlo.exportDir");
        Path dir = Path.of(out);
        Files.createDirectories(dir);
        Files.write(dir.resolve("tiny-sha256.txt"), write(dir, true));
        for (Path pkg : packages(dir)) {
            Path gguf = dir.resolve(pkg.getFileName() + ".synthetic.gguf");
            Files.deleteIfExists(gguf); // a rerun replaces it (the GGUF writer does not)
            SyntheticGguf.write(ProgramPackage.read(pkg).model().manifest(), SEED, gguf);
        }
    }

    /** The seed of the {@code tiny-*.synthetic.gguf} files the opt-in export writes. */
    static final long SEED = 1;

    /** The {@code tiny-*} package directories in {@code dir}, sorted. */
    static List<Path> packages(Path dir) throws java.io.IOException {
        try (var list = Files.list(dir)) {
            return list.filter(p -> p.getFileName().toString().startsWith("tiny-"))
                    .filter(ProgramPackage::exists)
                    .sorted()
                    .toList();
        }
    }

    /**
     * Every tiny program hashes as committed in {@link #GOLDEN}: an exporter or block-library
     * change that alters a program shows here, by package. After an intended change, {@code
     * -Dstablehlo.tiny.update=true} rewrites the file (then review its diff).
     */
    @Test
    void programsMatchTheCommittedHashes(@TempDir Path dir) throws Exception {
        List<String> sums = write(dir, false);
        if (Boolean.getBoolean("stablehlo.tiny.update")) {
            Files.write(GOLDEN, sums);
            System.out.println("wrote " + GOLDEN.toAbsolutePath());
            return;
        }
        assertTrue(
                Files.isRegularFile(GOLDEN), "no " + GOLDEN + " (run from the module directory)");
        List<String> golden = Files.readAllLines(GOLDEN);
        List<String> changed = new ArrayList<>(sums);
        changed.removeAll(golden);
        List<String> gone = new ArrayList<>(golden);
        gone.removeAll(sums);
        assertTrue(
                changed.isEmpty() && gone.isEmpty(),
                "tiny programs differ from "
                        + GOLDEN
                        + "\n  now:      "
                        + String.join("\n            ", changed)
                        + "\n  expected: "
                        + String.join("\n            ", gone)
                        + "\n"
                        + "if intended: mvn test -Dtest=TinyExportsTest"
                        + " -Dstablehlo.tiny.update=true");
    }

    /**
     * Every tiny program orders its weight decodes: matrix weights pass through an {@code
     * optimization_barrier} with the activation before them ({@code WeightValues}). An exporter
     * that multiplies by {@code w.get(...)} directly instead of {@code w.linear} leaves its decodes
     * unordered, and XLA CPU then decodes every weight up front (gpt-oss-20b: 96 GB, 12-08).
     */
    @Test
    void everyProgramOrdersItsWeightDecodes(@TempDir Path dir) throws Exception {
        write(dir, false);
        java.util.regex.Pattern ordering =
                java.util.regex.Pattern.compile("optimization_barrier %arg[0-9]+, ");
        List<String> few = new ArrayList<>();
        for (Path pkg : packages(dir)) {
            String text = Files.readString(pkg.resolve(ProgramPackage.PROGRAM_TEXT));
            long n = ordering.matcher(text).results().count();
            if (n < 10) { // one decoding entry (16 rows); tiny-qwen3 has 2 layers × 7 matrices
                few.add(pkg.getFileName() + ": " + n);
            }
        }
        assertTrue(few.isEmpty(), "programs with fewer than 10 ordering barriers: " + few);
    }

    /**
     * Writes every tiny package into {@code dir} (each checked by the {@code Verifier}) and returns
     * the {@code sha256sum} lines of their {@code program.mlir}.
     */
    static List<String> write(Path dir, boolean verbose) throws Exception {
        Map<String, Supplier<Exported>> all = exports();
        List<String> sums = new ArrayList<>();
        for (Map.Entry<String, Supplier<Exported>> e : all.entrySet()) {
            Exported x = e.getValue().get();
            assertEquals(List.of(), Verifier.verify(x.model().program()), e.getKey() + " verifies");
            Path pkgDir = dir.resolve("tiny-" + e.getKey());
            if (Files.exists(pkgDir)) {
                deleteTree(pkgDir);
            }
            new ProgramPackage(
                            "tiny-" + e.getKey(),
                            x.model(),
                            x.config().vocabularySize(),
                            x.config().maxContextLength(),
                            Map.of(),
                            Optional.empty())
                    .write(pkgDir);
            assertTrue(ProgramPackage.exists(pkgDir));
            byte[] text = Files.readAllBytes(pkgDir.resolve(ProgramPackage.PROGRAM_TEXT));
            sums.add(
                    HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(text))
                            + "  tiny-"
                            + e.getKey()
                            + "/program.mlir");
            if (verbose) {
                System.out.printf(
                        "tiny-%s: %s, %d bytes of MLIR%n",
                        e.getKey(), x.model().manifest().architecture(), text.length);
            }
        }
        return sums;
    }

    /** A program and the configuration it came from. */
    private record Exported(ExportedModel model, ContextConfiguration config) {}

    private static Map<String, Supplier<Exported>> exports() throws Exception {
        Map<String, Supplier<Exported>> m = new LinkedHashMap<>();
        Class<?> qwen3 = test("qwen3.Qwen3HloParityTest");
        m.put(
                "qwen3",
                () -> {
                    Qwen3.Configuration c = call(qwen3, "config", 8);
                    return new Exported(
                            Qwen3HloExporter.export(c, new Qwen3HloExporter.Options(CONTEXT, ROWS)),
                            c);
                });
        Class<?> llama = test("llama.LlamaHloParityTest");
        for (String v : new String[] {"PLAIN", "MINICPM", "SMOLLM3"}) {
            m.put(
                    "llama-" + v.toLowerCase(java.util.Locale.ROOT),
                    () -> {
                        Llama.Configuration c = call(llama, "config", field(llama, v));
                        return new Exported(
                                LlamaHloExporter.export(
                                        c,
                                        new LlamaHloExporter.Options(CONTEXT, ROWS)
                                                .withRope(
                                                        RoPE.plain(
                                                                c.ropeDimensionCount(),
                                                                c.ropeTheta()))),
                                c);
                    });
        }
        Class<?> mellum = test("mellum.MellumHloParityTest");
        m.put(
                "mellum-yarn",
                () -> {
                    Mellum.Configuration c = call(mellum, "config", 4f);
                    return new Exported(
                            MellumHloExporter.export(
                                    c, new MellumHloExporter.Options(CONTEXT, ROWS)),
                            c);
                });
        Class<?> maple = test("maple.MapleHloParityTest");
        m.put(
                "maple",
                () -> {
                    Maple.Configuration c = call(maple, "config", 1f, 0.3f);
                    return new Exported(
                            MapleHloExporter.export(c, new MapleHloExporter.Options(CONTEXT, ROWS)),
                            c);
                });
        Class<?> laguna = test("laguna.LagunaHloParityTest");
        m.put(
                "laguna",
                () -> {
                    Laguna.Configuration c = call(laguna, "config");
                    return new Exported(
                            LagunaHloExporter.export(
                                    c, new LagunaHloExporter.Options(CONTEXT, ROWS)),
                            c);
                });
        Class<?> gptoss = test("gptoss.GptOssHloParityTest");
        m.put(
                "gpt-oss",
                () -> {
                    GptOss.Configuration c = call(gptoss, "config");
                    return new Exported(
                            GptOssHloExporter.export(
                                    c, new GptOssHloExporter.Options(CONTEXT, ROWS)),
                            c);
                });
        Class<?> lfm2 = test("lfm2.Lfm2HloParityTest");
        for (String v : new String[] {"DENSE", "MOE_SIGMOID_BIAS", "MOE_SOFTMAX"}) {
            m.put(
                    "lfm2-" + v.toLowerCase(java.util.Locale.ROOT).replace('_', '-'),
                    () -> {
                        Object variant = field(lfm2, v);
                        Lfm2.Configuration c = call(lfm2, "config", variant);
                        Set<String> tensors = call(lfm2, "tensors", c, variant);
                        return new Exported(
                                Lfm2HloExporter.export(
                                        c,
                                        new Lfm2HloExporter.Options(CONTEXT, ROWS)
                                                .withTensors(tensors)),
                                c);
                    });
        }
        Class<?> qwen4 = test("qwen4exp.Qwen4ExpHloParityTest");
        for (String v : new String[] {"MERGED", "SEPARATE"}) {
            m.put(
                    "qwen4exp-" + v.toLowerCase(java.util.Locale.ROOT),
                    () -> {
                        Qwen4Exp.Configuration c = call(qwen4, "config");
                        Set<String> tensors =
                                call(qwen4, "tensors", c, nested(qwen4, "Variant", v));
                        return new Exported(
                                Qwen4ExpHloExporter.export(
                                        c,
                                        new Qwen4ExpHloExporter.Options(CONTEXT, ROWS)
                                                .withTensors(tensors)),
                                c);
                    });
        }
        Class<?> lfm3 = test("lfm3.Lfm3HloParityTest");
        m.put(
                "lfm3",
                () -> {
                    Lfm3.Configuration c = call(lfm3, "config");
                    Set<String> tensors = call(lfm3, "tensors", c, true);
                    return new Exported(
                            Lfm3HloExporter.export(
                                    c,
                                    new Lfm3HloExporter.Options(CONTEXT, ROWS)
                                            .withTensors(tensors)),
                            c);
                });
        Class<?> nemotron = test("nemotronh.NemotronHHloParityTest");
        for (String v : new String[] {"PLAIN", "FULL"}) {
            m.put(
                    "nemotron-h-" + v.toLowerCase(java.util.Locale.ROOT),
                    () -> {
                        Object variant = field(nemotron, v);
                        NemotronH.Configuration c = call(nemotron, "config", variant);
                        Set<String> tensors = call(nemotron, "tensors", c, variant);
                        return new Exported(
                                NemotronHHloExporter.export(
                                        c,
                                        new NemotronHHloExporter.Options(CONTEXT, ROWS)
                                                .withTensors(tensors)),
                                c);
                    });
        }
        Class<?> bailing = test("bailingmoe3.BailingMoe3HloParityTest");
        for (String v : new String[] {"PLAIN", "FULL"}) {
            m.put(
                    "bailingmoe3-" + v.toLowerCase(java.util.Locale.ROOT),
                    () -> {
                        Object variant = field(bailing, v);
                        BailingMoe3.Configuration c = call(bailing, "config", variant);
                        RoPE.Schedule rope = call(bailing, "rope", variant);
                        return new Exported(
                                BailingMoe3HloExporter.export(
                                        c,
                                        new BailingMoe3HloExporter.Options(CONTEXT, ROWS)
                                                .withRope(rope)),
                                c);
                    });
        }
        Class<?> gemma4 = test("gemma4.Gemma4HloParityTest");
        for (boolean moe : new boolean[] {false, true}) {
            m.put(
                    moe ? "gemma4-moe" : "gemma4-dense",
                    () -> {
                        Gemma4.Configuration c = call(gemma4, "config", moe);
                        Set<String> tensors = call(gemma4, "tensors", c, moe);
                        return new Exported(
                                Gemma4HloExporter.export(
                                        c,
                                        new Gemma4HloExporter.Options(CONTEXT, ROWS)
                                                .withTensors(tensors)),
                                c);
                    });
        }
        Class<?> qwen35 = test("qwen35.Qwen35HloParityTest");
        m.put(
                "qwen35-dense",
                () -> {
                    Qwen35.Configuration c = call(qwen35, "config");
                    return new Exported(
                            Qwen35HloExporter.export(
                                    c, new Qwen35HloExporter.Options(CONTEXT, ROWS)),
                            c);
                });
        m.put(
                "qwen35-moe",
                () -> {
                    Qwen35.Configuration c = call(qwen35, "config", 8, 2, 12, 10);
                    return new Exported(
                            Qwen35HloExporter.export(
                                    c, new Qwen35HloExporter.Options(CONTEXT, ROWS)),
                            c);
                });
        return m;
    }

    private static Class<?> test(String name) throws ClassNotFoundException {
        return Class.forName("com.qxotic.jinfer.models." + name);
    }

    /** The static method {@code name} of {@code c} taking {@code args.length} arguments. */
    @SuppressWarnings("unchecked")
    private static <T> T call(Class<?> c, String name, Object... args) {
        try {
            for (Method m : c.getDeclaredMethods()) {
                if (m.getName().equals(name) && m.getParameterCount() == args.length) {
                    Class<?>[] p = m.getParameterTypes();
                    boolean fits = true;
                    for (int i = 0; i < p.length; i++) {
                        fits &= box(p[i]).isInstance(args[i]);
                    }
                    if (fits) {
                        m.setAccessible(true);
                        return (T) m.invoke(null, args);
                    }
                }
            }
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(c.getSimpleName() + "." + name, e);
        }
        throw new IllegalStateException(
                "no " + c.getSimpleName() + "." + name + " for " + List.of(args));
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    private static Object nested(Class<?> c, String enumName, String constant) {
        try {
            Class e = Class.forName(c.getName() + "$" + enumName);
            return Enum.valueOf(e, constant);
        } catch (ClassNotFoundException ex) {
            throw new IllegalStateException(c.getSimpleName() + "." + enumName, ex);
        }
    }

    private static Object field(Class<?> c, String name) {
        try {
            Field f = c.getDeclaredField(name);
            f.setAccessible(true);
            return f.get(null);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(c.getSimpleName() + "." + name, e);
        }
    }

    private static Class<?> box(Class<?> t) {
        if (!t.isPrimitive()) {
            return t;
        }
        return switch (t.getName()) {
            case "int" -> Integer.class;
            case "float" -> Float.class;
            case "boolean" -> Boolean.class;
            case "long" -> Long.class;
            case "double" -> Double.class;
            default -> throw new IllegalArgumentException(t.getName());
        };
    }

    private static void deleteTree(Path p) throws java.io.IOException {
        try (var walk = Files.walk(p)) {
            for (Path f : walk.sorted(java.util.Comparator.reverseOrder()).toList()) {
                Files.delete(f);
            }
        }
    }
}
