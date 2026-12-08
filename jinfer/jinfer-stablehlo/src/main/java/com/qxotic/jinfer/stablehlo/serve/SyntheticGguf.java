package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGMLType;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.SplittableRandom;

/**
 * A GGUF of random F32 weights for a package, made from its manifest alone: one tensor per weight
 * slot, named and shaped as the slot. With it a package runs end to end without a checkpoint, in
 * this JVM ({@link HloPackages#open}) or outside it ({@code tools/run_package.py}), e.g. the tiny
 * packages of every exporter. The file holds no model metadata beyond {@code general.architecture}
 * (the manifest's) and no tokenizer: the Java ports cannot load it, only packages can.
 *
 * <p>Values, uniform: a norm weight (name ending {@code norm.weight}) {@code 1 ± 0.1}, another
 * vector {@code ± 0.1}, a matrix {@code ± 1/√(last dimension)}. The same package and seed give the
 * same bytes. Only float slots (f32, bf16, f16) can be filled: a package with raw block weights
 * (integer slots) is refused.
 *
 * <p>Command line: {@code tools/export.sh synthetic PACKAGE [--out FILE] [--seed N]}; the default
 * file is {@code PACKAGE.synthetic.gguf} next to the package directory. Exit 0 done, 1 I/O failure,
 * 2 bad usage or a package with integer slots.
 */
public final class SyntheticGguf {

    static final String USAGE = "usage: SyntheticGguf PACKAGE [--out FILE.gguf] [--seed 1]";

    /** Tensor data alignment (the GGUF default). */
    private static final int ALIGNMENT = 32;

    private SyntheticGguf() {}

    public static void main(String[] argv) {
        System.exit(run(argv, System.out, System.err));
    }

    public static int run(String[] argv, PrintStream out, PrintStream err) {
        if (argv.length == 0 || argv[0].equals("--help") || argv[0].equals("-h")) {
            out.println(USAGE);
            return argv.length == 0 ? 2 : 0;
        }
        Path pkgDir = null, file = null;
        long seed = 1;
        try {
            for (int i = 0; i < argv.length; i++) {
                switch (argv[i]) {
                    case "--out" -> file = Path.of(argv[++i]);
                    case "--seed" -> seed = Long.parseLong(argv[++i]);
                    default -> {
                        if (argv[i].startsWith("-") || pkgDir != null) {
                            throw new IllegalArgumentException("unexpected " + argv[i]);
                        }
                        pkgDir = Path.of(argv[i]);
                    }
                }
            }
        } catch (ArrayIndexOutOfBoundsException | IllegalArgumentException e) {
            err.println(
                    (e instanceof ArrayIndexOutOfBoundsException ? "missing value" : e.getMessage())
                            + "\n"
                            + USAGE);
            return 2;
        }
        if (pkgDir == null || !ProgramPackage.exists(pkgDir)) {
            err.println("no package " + pkgDir + "\n" + USAGE);
            return 2;
        }
        if (file == null) {
            Path abs = pkgDir.toAbsolutePath().normalize();
            file = abs.resolveSibling(abs.getFileName() + ".synthetic.gguf");
        }
        try {
            ProgramManifest manifest = ProgramPackage.read(pkgDir).model().manifest();
            write(manifest, seed, file);
            out.printf(
                    "%s: %d random f32 tensors for %s (seed %d), %d bytes%n",
                    file, manifest.weights().size(), pkgDir, seed, Files.size(file));
            return 0;
        } catch (IllegalArgumentException e) {
            err.println(e.getMessage());
            return 2;
        } catch (IOException e) {
            err.println(file + ": " + e);
            return 1;
        }
    }

    /**
     * Writes {@code file}: one random F32 tensor per weight slot of {@code manifest}, drawn from
     * {@code seed}.
     *
     * @throws IllegalArgumentException a slot is not a float tensor of static shape
     */
    public static void write(ProgramManifest manifest, long seed, Path file) throws IOException {
        List<Slot> slots = manifest.weights();
        Builder b =
                Builder.newBuilder()
                        .putString("general.architecture", manifest.architecture())
                        .putString("general.name", "synthetic")
                        .putLong("jinfer.synthetic.seed", seed);
        long offset = 0;
        long[] offsets = new long[slots.size()];
        for (int k = 0; k < slots.size(); k++) {
            Slot s = slots.get(k);
            TensorType t = s.type();
            if (!(t.elementType() instanceof FloatType)) {
                throw new IllegalArgumentException(
                        "slot "
                                + s.name()
                                + " is "
                                + t.elementType()
                                + ": only float slots can be filled (export with --weights f32 or"
                                + " bf16)");
            }
            long[] dims = new long[t.rank()];
            for (int i = 0; i < dims.length; i++) {
                long d = t.dim(t.rank() - 1 - i); // GGUF order: innermost first
                if (d == TensorType.DYNAMIC) {
                    throw new IllegalArgumentException("slot " + s.name() + ": dynamic shape");
                }
                dims[i] = d;
            }
            if (dims.length == 0) {
                dims = new long[] {1};
            }
            b.putTensor(TensorEntry.create(s.name(), dims, GGMLType.F32, offset));
            offsets[k] = offset;
            offset += (elements(t) * Float.BYTES + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
        }
        GGUF gguf = b.build();
        Path parent = file.toAbsolutePath().getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        GGUF.write(gguf, file);
        SplittableRandom random = new SplittableRandom(seed);
        try (FileChannel ch = FileChannel.open(file, StandardOpenOption.WRITE)) {
            long base = GGUF.read(file).getTensorDataOffset();
            for (int k = 0; k < slots.size(); k++) {
                Slot s = slots.get(k);
                TensorType t = s.type();
                long n = elements(t);
                double scale = t.rank() >= 2 ? 1 / Math.sqrt(t.dim(t.rank() - 1)) : 0.1;
                double center = t.rank() < 2 && s.name().endsWith("norm.weight") ? 1 : 0;
                long at = base + offsets[k];
                ByteBuffer buf = ByteBuffer.allocate(1 << 16).order(ByteOrder.LITTLE_ENDIAN);
                for (long i = 0; i < n; i++) {
                    buf.putFloat((float) (center + (random.nextDouble() * 2 - 1) * scale));
                    if (!buf.hasRemaining() || i == n - 1) {
                        buf.flip();
                        while (buf.hasRemaining()) {
                            at += ch.write(buf, at);
                        }
                        buf.clear();
                    }
                }
            }
        }
    }

    private static long elements(TensorType t) {
        long n = 1;
        for (int i = 0; i < t.rank(); i++) {
            n = Math.multiplyExact(n, t.dim(i));
        }
        return n;
    }
}
