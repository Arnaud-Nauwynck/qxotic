package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** {@link SyntheticGguf}: random weights from a package's manifest, on every tiny package. */
class SyntheticGgufTest {

    @TempDir Path dir;

    /**
     * Every tiny package runs on the interpreter from its synthetic GGUF alone: a padded prefill, a
     * full one, then two steps; every logit finite, and not all equal.
     */
    @Test
    void everyTinyPackageRunsFromItsSyntheticGguf() throws Exception {
        TinyExportsTest.write(dir, false);
        List<Path> packages = TinyExportsTest.packages(dir);
        assertEquals(20, packages.size(), packages.toString());
        for (Path pkg : packages) {
            ProgramPackage p = ProgramPackage.read(pkg);
            Path gguf = dir.resolve(pkg.getFileName() + ".synthetic.gguf");
            SyntheticGguf.write(p.model().manifest(), 7, gguf);
            int vocab = p.vocabularySize();
            try (Arena arena = Arena.ofShared()) {
                var runner = HloPackages.open(pkg, gguf, "interpreter", arena).runner();
                for (int[] batch : feed(vocab)) {
                    float[] logits = runner.forward(batch);
                    assertEquals(vocab, logits.length, pkg.toString());
                    float min = Float.MAX_VALUE, max = -Float.MAX_VALUE;
                    for (float v : logits) {
                        assertTrue(Float.isFinite(v), pkg + ": " + v);
                        min = Math.min(min, v);
                        max = Math.max(max, v);
                    }
                    assertTrue(max > min, pkg + ": constant logits");
                }
            }
        }
    }

    /** The batches the tests feed: 5 tokens (padded), 8 (full), then two steps. */
    static List<int[]> feed(int vocab) {
        List<int[]> batches = new ArrayList<>();
        batches.add(new int[] {3 % vocab, 14 % vocab, 15 % vocab, 9 % vocab, 26 % vocab});
        int[] full = new int[8];
        for (int i = 0; i < full.length; i++) {
            full[i] = (5 + 7 * i) % vocab;
        }
        batches.add(full);
        batches.add(new int[] {11 % vocab});
        batches.add(new int[] {2 % vocab});
        return batches;
    }

    /** One tensor per slot, F32, GGUF-order dimensions; same seed, same bytes; seeds differ. */
    @Test
    void writesOneF32TensorPerSlotReproducibly() throws Exception {
        ProgramManifest m =
                manifest(
                        new Slot("w", TensorType.of(FloatType.F32, 3, 5)),
                        new Slot("blk.0.attn_norm.weight", TensorType.of(FloatType.BF16, 5)),
                        new Slot("s", TensorType.of(FloatType.F32)));
        Path a = dir.resolve("a.gguf"), b = dir.resolve("b.gguf"), c = dir.resolve("c.gguf");
        SyntheticGguf.write(m, 3, a);
        SyntheticGguf.write(m, 3, b);
        SyntheticGguf.write(m, 4, c);
        assertArrayEquals(Files.readAllBytes(a), Files.readAllBytes(b));
        assertFalse(java.util.Arrays.equals(Files.readAllBytes(a), Files.readAllBytes(c)));
        GGUF g = GGUF.read(a);
        assertEquals("arch", g.getValue(String.class, "general.architecture"));
        List<TensorEntry> t = List.copyOf(g.getTensors());
        assertEquals(
                List.of("w", "blk.0.attn_norm.weight", "s"),
                t.stream().map(TensorEntry::name).toList());
        assertArrayEquals(new long[] {5, 3}, t.get(0).shape());
        assertArrayEquals(new long[] {5}, t.get(1).shape());
        assertArrayEquals(new long[] {1}, t.get(2).shape());
    }

    @Test
    void refusesIntegerSlots() {
        ProgramManifest m =
                manifest(new Slot("blk.0.ffn_up.weight", TensorType.of(IntegerType.I8, 34)));
        var e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> SyntheticGguf.write(m, 1, dir.resolve("x.gguf")));
        assertTrue(e.getMessage().contains("blk.0.ffn_up.weight"), e.getMessage());
    }

    @Test
    void commandLine() throws Exception {
        TinyExportsTest.write(dir, false);
        Path pkg = dir.resolve("tiny-qwen3");
        assertEquals(0, run(pkg.toString()));
        assertTrue(Files.isRegularFile(dir.resolve("tiny-qwen3.synthetic.gguf")));
        Path out = dir.resolve("sub/x.gguf");
        assertEquals(0, run(pkg.toString(), "--out", out.toString(), "--seed", "9"));
        assertTrue(Files.isRegularFile(out));
        assertEquals(2, run());
        assertEquals(2, run(dir.resolve("none").toString()));
        assertEquals(2, run(pkg.toString(), "--seed"));
        assertEquals(2, run(pkg.toString(), "--bogus"));
        assertEquals(2, run(pkg.toString(), "--seed", "x"));
    }

    private static int run(String... argv) {
        var out = new ByteArrayOutputStream();
        var err = new ByteArrayOutputStream();
        int status =
                SyntheticGguf.run(
                        argv,
                        new PrintStream(out, true, StandardCharsets.UTF_8),
                        new PrintStream(err, true, StandardCharsets.UTF_8));
        System.out.print(out.toString(StandardCharsets.UTF_8));
        System.out.print(err.toString(StandardCharsets.UTF_8));
        return status;
    }

    private static ProgramManifest manifest(Slot... weights) {
        return new ProgramManifest(
                "arch",
                8,
                List.of(weights),
                List.of(),
                List.of(new EntryPoint("decode", 1, false, EntryPoint.Kind.FORWARD)));
    }
}
