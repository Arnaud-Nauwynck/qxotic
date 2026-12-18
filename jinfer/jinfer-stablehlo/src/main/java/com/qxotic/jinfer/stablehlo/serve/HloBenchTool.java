package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Locale;

/**
 * Times the forward entries of an exported package on a backend, with the GGUF's weights: the
 * one-time open (compile or cache read, reported apart, then the weight bind), then {@code
 * --prefill N} calls of the largest forward entry and {@code --decode N} single-token calls, each
 * timed, at {@code --position P} (default: the context capacity minus what the calls read, so
 * attention reads a nearly full cache). Peak {@code RssAnon} / {@code RssFile} of this process is
 * sampled every 50 ms and reported per phase.
 *
 * <pre>
 * HloBenchTool PACKAGE MODEL.gguf [--mtp MTP.gguf] [--backend xla|iree|interpreter]
 *              [--prefill N] [--decode N] [--warmup N] [--position P] [--fill F]
 * </pre>
 *
 * By default the state is not filled: the calls jump to {@code P} ({@link HloRunner#resumeAt}) over
 * zero caches. Fine for timing dense work, but selection programs (QSA) then see all-tied scores,
 * their worst case (Qwen4's top-512 tie-break loop runs ~760 iterations a layer). {@code --fill F}
 * first reads {@code F} tokens ending at {@code P} (one {@link HloRunner#forward}, timed apart), so
 * the timed calls see caches written by distinct tokens. Token ids are arbitrary (1000 + i). XLA:
 * {@code -Djinfer.hlo.cache=none} forces a compile, so {@code XLA_FLAGS=--xla_dump_to=DIR} dumps
 * the optimized HLO and buffer assignment.
 */
public final class HloBenchTool {

    private static final String USAGE =
            """
            usage: HloBenchTool PACKAGE MODEL.gguf [--mtp MTP.gguf] [--backend xla|iree|interpreter]
                                [--prefill N] [--decode N] [--warmup N] [--position P]\
                                [--fill F]\
            """;

    private HloBenchTool() {}

    public static void main(String[] argv) throws Exception {
        System.exit(run(argv, System.out, System.err));
    }

    public static int run(String[] argv, PrintStream out, PrintStream err) throws Exception {
        if (argv.length == 0 || argv[0].equals("--help") || argv[0].equals("-h")) {
            out.println(USAGE);
            return argv.length == 0 ? 2 : 0;
        }
        Path pkgDir = null, gguf = null, mtp = null;
        String backend = "xla";
        int prefill = 3, decode = 10, warmup = 1, position = -1, fill = 0;
        try {
            for (int i = 0; i < argv.length; i++) {
                String a = argv[i];
                switch (a) {
                    case "--backend" -> backend = argv[++i];
                    case "--mtp" -> mtp = Path.of(argv[++i]);
                    case "--prefill" -> prefill = Integer.parseInt(argv[++i]);
                    case "--decode" -> decode = Integer.parseInt(argv[++i]);
                    case "--warmup" -> warmup = Integer.parseInt(argv[++i]);
                    case "--position" -> position = Integer.parseInt(argv[++i]);
                    case "--fill" -> fill = Integer.parseInt(argv[++i]);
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
                throw new IllegalArgumentException("PACKAGE and MODEL.gguf are required");
            }
            if (prefill < 0 || decode < 0 || warmup < 0 || fill < 0) {
                throw new IllegalArgumentException("negative count");
            }
        } catch (IllegalArgumentException | ArrayIndexOutOfBoundsException e) {
            err.println(e.getMessage() == null ? e.toString() : e.getMessage());
            err.println(USAGE);
            return 2;
        }

        RssSampler rss = new RssSampler();
        rss.start();
        try (Arena arena = Arena.ofShared()) {
            rss.phase("open");
            long t0 = System.nanoTime();
            HloRunner runner = HloPackages.open(pkgDir, gguf, mtp, backend, arena).runner();
            double open = (System.nanoTime() - t0) / 1e9;
            out.printf(
                    Locale.ROOT,
                    "%s: opened in %.1f s (%s; the rest is the weight bind)%n",
                    backend,
                    open,
                    runner.compileSummary());
            out.println("  " + rss.end());

            int rows =
                    runner.manifest().entries(EntryPoint.Kind.FORWARD).stream()
                            .mapToInt(EntryPoint::rows)
                            .max()
                            .orElse(1);
            int capacity = runner.manifest().contextCapacity();
            int calls = (warmup + prefill) * rows + warmup + decode;
            int start = position >= 0 ? position : Math.max(0, capacity - calls);
            if (start + calls > capacity) {
                err.printf(
                        "position %d + %d tokens exceeds the capacity %d%n",
                        start, calls, capacity);
                return 2;
            }
            if (fill > start) {
                err.printf("--fill %d exceeds the start position %d%n", fill, start);
                return 2;
            }
            int[] next = {1000};
            if (fill > 0) {
                rss.phase("fill");
                runner.resumeAt(start - fill);
                int[] tokens = new int[fill];
                for (int j = 0; j < fill; j++) {
                    tokens[j] = next[0]++;
                }
                long f0 = System.nanoTime();
                runner.forward(tokens);
                out.printf(
                        Locale.ROOT,
                        "fill: %d tokens from position %d in %.1f s%n",
                        fill,
                        start - fill,
                        (System.nanoTime() - f0) / 1e9);
                out.println("  " + rss.end());
            } else {
                runner.resumeAt(start);
            }
            out.printf(
                    Locale.ROOT,
                    "context %d, starting at position %d (%s)%n",
                    capacity,
                    start,
                    fill > 0 ? "caches filled by " + fill + " tokens" : "zero caches");
            if (prefill > 0 && rows > 1) {
                time(out, rss, "prefill_" + rows, runner, rows, warmup, prefill, next);
            }
            if (decode > 0) {
                time(out, rss, "decode", runner, 1, warmup, decode, next);
            }
        } finally {
            rss.stopSampling();
        }
        return 0;
    }

    private static void time(
            PrintStream out,
            RssSampler rss,
            String name,
            HloRunner runner,
            int rows,
            int warmup,
            int count,
            int[] next) {
        rss.phase(name);
        double[] t = new double[warmup + count];
        for (int i = 0; i < t.length; i++) {
            int[] tokens = new int[rows];
            for (int j = 0; j < rows; j++) {
                tokens[j] = next[0]++;
            }
            long t0 = System.nanoTime();
            runner.forward(tokens);
            t[i] = (System.nanoTime() - t0) / 1e3;
        }
        double[] timed = Arrays.copyOfRange(t, warmup, t.length);
        double[] sorted = timed.clone();
        Arrays.sort(sorted);
        StringBuilder all = new StringBuilder();
        for (double v : t) {
            all.append(all.isEmpty() ? "" : " ")
                    .append(String.format(Locale.ROOT, "%.0f", v / 1e3));
        }
        out.printf(
                Locale.ROOT,
                "%s: %d calls after %d warm-up: median %.1f ms, min %.1f ms, max %.1f ms"
                        + " (%.1f ms/token); all ms: %s%n",
                name,
                count,
                warmup,
                sorted[sorted.length / 2] / 1e3,
                sorted[0] / 1e3,
                sorted[sorted.length - 1] / 1e3,
                sorted[sorted.length / 2] / 1e3 / rows,
                all);
        out.println("  " + rss.end());
    }
}
