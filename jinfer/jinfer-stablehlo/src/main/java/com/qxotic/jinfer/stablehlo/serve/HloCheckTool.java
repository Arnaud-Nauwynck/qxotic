package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.models.qwen3.Qwen3;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Checks an exported package ({@link HloExportTool}) against the Java model it came from:
 *
 * <pre>
 * HloCheckTool PACKAGE MODEL.gguf [--backend xla|iree|interpreter|none] [--prompt TEXT]
 *              [--steps 16] [--min-agree 0.9] [--write DIR] [--python-logits FILE]
 * </pre>
 *
 * The Java model reads the encoded prompt as one batch, then {@code steps} of its own greedy tokens
 * one at a time (teacher forcing); the package, opened on {@code backend} with the GGUF's weights
 * and no model code ({@link HloPackages#open}), reads the same batches. Per batch it prints both
 * top-1 tokens and the max |Δlogit|; the exit status is 0 when the top-1 tokens agree on at least
 * {@code min-agree} of the batches, 1 otherwise.
 *
 * <p>{@code --write DIR}: {@code feed.txt} (the batches as {@code --feed} arguments of {@code
 * tools/run_package.py}) and {@code java-logits.f32} (each batch's last-row logits, f32 little
 * endian, what {@code run_package.py --logits} writes). {@code --python-logits FILE}: compares such
 * a file with the Java model as well (agreement and max |Δ| reported the same way). {@code
 * --backend none}: only the Java side (to write the files).
 */
public final class HloCheckTool {

    private HloCheckTool() {}

    static final String USAGE =
            """
            usage: HloCheckTool PACKAGE MODEL.gguf [--backend xla|iree|interpreter|none]
                     [--prompt TEXT] [--steps 16] [--min-agree 0.9] [--write DIR]
                     [--python-logits FILE]\
            """;

    public static void main(String[] argv) throws Exception {
        System.exit(run(argv, System.out, System.err));
    }

    /** Agreement of one comparison. */
    public record Agreement(int batches, int agree, double maxDiff) {
        double fraction() {
            return batches == 0 ? 0 : agree / (double) batches;
        }
    }

    public static int run(String[] argv, PrintStream out, PrintStream err) throws Exception {
        if (argv.length == 0 || argv[0].equals("--help") || argv[0].equals("-h")) {
            out.println(USAGE);
            return argv.length == 0 ? 2 : 0;
        }
        Path pkgDir = null, gguf = null, write = null, pythonLogits = null;
        String backend = "xla", prompt = "The three primary colors are red,";
        int steps = 16;
        double minAgree = 0.9;
        try {
            for (int i = 0; i < argv.length; i++) {
                String a = argv[i];
                switch (a) {
                    case "--backend" -> backend = argv[++i];
                    case "--prompt" -> prompt = argv[++i];
                    case "--steps" -> steps = Integer.parseInt(argv[++i]);
                    case "--min-agree" -> minAgree = Double.parseDouble(argv[++i]);
                    case "--write" -> write = Path.of(argv[++i]);
                    case "--python-logits" -> pythonLogits = Path.of(argv[++i]);
                    default -> {
                        if (a.startsWith("-")) {
                            throw new IllegalArgumentException("unexpected argument " + a);
                        } else if (pkgDir == null) {
                            pkgDir = Path.of(a);
                        } else if (gguf == null) {
                            gguf = Path.of(a);
                        } else {
                            throw new IllegalArgumentException("unexpected argument " + a);
                        }
                    }
                }
            }
            if (pkgDir == null || gguf == null) {
                throw new IllegalArgumentException("needs PACKAGE and MODEL.gguf");
            }
        } catch (RuntimeException e) {
            err.println("HloCheckTool: " + e.getMessage());
            err.println(USAGE);
            return 2;
        }
        ProgramPackage pkg = ProgramPackage.read(pkgDir);
        int ctx = pkg.model().manifest().contextCapacity();

        List<int[]> batches = new ArrayList<>();
        List<float[]> java = new ArrayList<>();
        List<float[]> hlo = new ArrayList<>();
        try (Arena arena = Arena.ofShared()) {
            Loaded loaded = load(gguf, arena);
            int[] encoded = loaded.tokenizer().encodeToArray(prompt);
            if (encoded.length + steps > ctx) {
                throw new IllegalArgumentException(
                        "prompt + steps " + (encoded.length + steps) + " > context " + ctx);
            }
            batches.add(encoded);
            long t0 = System.nanoTime();
            try (ContextState s = loaded.model().newState(ctx, Math.max(32, encoded.length))) {
                for (int i = 0; i <= steps; i++) {
                    int[] b = batches.get(i);
                    ingest(loaded.model(), s, b);
                    float[] l = logits(loaded.model(), s);
                    java.add(l);
                    if (i < steps) {
                        batches.add(new int[] {argmax(l)});
                    }
                }
            }
            long t1 = System.nanoTime();
            out.printf(
                    Locale.ROOT,
                    "java: %d batches (prompt %d tokens) in %.1f s%n",
                    batches.size(),
                    encoded.length,
                    (t1 - t0) / 1e9);
            if (!backend.equals("none")) {
                HloLanguageModel<HloPackages.PackagedConfiguration> m =
                        HloPackages.open(pkgDir, gguf, backend, arena);
                long t2 = System.nanoTime();
                try (ContextState s = m.newState(ctx, Math.max(32, encoded.length))) {
                    for (int[] b : batches) {
                        ingest(m, s, b);
                        hlo.add(logits(m, s));
                    }
                }
                long t3 = System.nanoTime();
                out.printf(
                        Locale.ROOT,
                        "%s: opened in %.1f s, %d batches in %.1f s%n",
                        backend,
                        (t2 - t1) / 1e9,
                        batches.size(),
                        (t3 - t2) / 1e9);
            }
            if (write != null) {
                Files.createDirectories(write);
                Files.writeString(
                        write.resolve("feed.txt"),
                        batches.stream()
                                        .map(
                                                b ->
                                                        "--feed "
                                                                + IntStream.of(b)
                                                                        .mapToObj(String::valueOf)
                                                                        .collect(
                                                                                Collectors.joining(
                                                                                        ",")))
                                        .collect(Collectors.joining("\n"))
                                + "\n");
                writeLogits(write.resolve("java-logits.f32"), java);
                out.println("wrote " + write.resolve("feed.txt") + ", java-logits.f32");
            }
        }
        boolean ok = true;
        if (!hlo.isEmpty()) {
            Agreement a = compare(java, hlo, batches, out, backend);
            ok &= a.fraction() >= minAgree;
        }
        if (pythonLogits != null) {
            List<float[]> py = readLogits(pythonLogits, java.get(0).length);
            if (py.size() != java.size()) {
                err.printf("python logits: %d batches, expected %d%n", py.size(), java.size());
                return 1;
            }
            Agreement a = compare(java, py, batches, out, "python");
            ok &= a.fraction() >= minAgree;
        }
        return ok ? 0 : 1;
    }

    private static Agreement compare(
            List<float[]> java,
            List<float[]> other,
            List<int[]> batches,
            PrintStream out,
            String what) {
        int agree = 0;
        double max = 0;
        for (int i = 0; i < java.size(); i++) {
            float[] a = java.get(i), b = other.get(i);
            double d = 0;
            for (int v = 0; v < a.length; v++) {
                d = Math.max(d, Math.abs(a[v] - b[v]));
            }
            max = Math.max(max, d);
            int ta = argmax(a), tb = argmax(b);
            agree += ta == tb ? 1 : 0;
            out.printf(
                    Locale.ROOT,
                    "  %s batch %2d (%3d rows): java %6d, %s %6d%s, max |Δ| %.4f%n",
                    what,
                    i,
                    batches.get(i).length,
                    ta,
                    what,
                    tb,
                    ta == tb ? "" : " DIFFERS",
                    d);
        }
        Agreement r = new Agreement(java.size(), agree, max);
        out.printf(
                Locale.ROOT,
                "%s vs java: top-1 %d/%d, max |Δlogit| %.4f%n",
                what,
                agree,
                java.size(),
                max);
        return r;
    }

    /** The Java model and its tokenizer, as the port loads them. */
    record Loaded(LanguageModel<?, ?, ?> model, Tokenizer tokenizer) {}

    static Loaded load(Path gguf, Arena arena) throws IOException {
        try (FileChannel channel = FileChannel.open(gguf, StandardOpenOption.READ)) {
            GGUF g = ModelLoader.readGguf(channel, gguf.getFileName().toString());
            String arch = g.getString("general.architecture");
            if (arch.equals("qwen3")) {
                Qwen3 m = Qwen3.loadModel(channel, g, arena, null);
                return new Loaded(m, m.tokenizer());
            }
            LoadedModel<?> l =
                    HloModelProvider.port(arch)
                            .loadLanguage(channel, g, gguf, arena, Map.of(), null);
            return new Loaded(l.model(), l.tokenizer());
        }
    }

    @SuppressWarnings("unchecked")
    private static void ingest(LanguageModel<?, ?, ?> m, ContextState s, int[] b) {
        ((LanguageModel<?, ?, ContextState>) m)
                .ingest(s, b.length == 1 ? Batch.step(b[0]) : Batch.prefill(b));
    }

    @SuppressWarnings("unchecked")
    private static float[] logits(LanguageModel<?, ?, ?> m, ContextState s) {
        return Views.toFloatArray(
                (MemoryView<MemorySegment>) ((LanguageModel<?, ?, ContextState>) m).logits(s, 0),
                "logits");
    }

    static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) {
                best = i;
            }
        }
        return best;
    }

    private static void writeLogits(Path file, List<float[]> rows) throws IOException {
        int n = rows.get(0).length;
        ByteBuffer b = ByteBuffer.allocate(rows.size() * n * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float[] r : rows) {
            for (float f : r) {
                b.putFloat(f);
            }
        }
        Files.write(file, b.array());
    }

    private static List<float[]> readLogits(Path file, int vocab) throws IOException {
        ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        List<float[]> out = new ArrayList<>();
        while (b.remaining() >= vocab * 4) {
            float[] r = new float[vocab];
            for (int i = 0; i < vocab; i++) {
                r[i] = b.getFloat();
            }
            out.add(r);
        }
        return out;
    }
}
