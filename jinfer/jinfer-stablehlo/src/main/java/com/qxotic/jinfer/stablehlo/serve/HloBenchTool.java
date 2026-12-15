package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import java.io.IOException;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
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
 *              [--prefill N] [--decode N] [--warmup N] [--position P]
 * </pre>
 *
 * The state is not filled first: the calls jump to {@code P} ({@link HloRunner#resumeAt}) over zero
 * caches. Fine for timing dense work; selection programs (QSA) then see all-tied scores, their
 * worst case. Token ids are arbitrary (1000 + i). XLA: {@code -Djinfer.hlo.cache=none} forces a
 * compile, so {@code XLA_FLAGS=--xla_dump_to=DIR} dumps the optimized HLO and buffer assignment.
 */
public final class HloBenchTool {

    private static final String USAGE =
            """
            usage: HloBenchTool PACKAGE MODEL.gguf [--mtp MTP.gguf] [--backend xla|iree|interpreter]
                                [--prefill N] [--decode N] [--warmup N] [--position P]\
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
        int prefill = 3, decode = 10, warmup = 1, position = -1;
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
            if (prefill < 0 || decode < 0 || warmup < 0) {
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
            runner.resumeAt(start);
            out.printf(
                    Locale.ROOT,
                    "context %d, starting at position %d (zero caches)%n",
                    capacity,
                    start);
            int[] next = {1000};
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

    /** Peak RssAnon / RssFile of this process ({@code /proc/self/status}) per phase. */
    private static final class RssSampler extends Thread {
        private volatile boolean running = true;
        private volatile String phase = "";
        private long startAnon, maxAnon, maxFile;

        RssSampler() {
            super("rss-sampler");
            setDaemon(true);
        }

        synchronized void phase(String name) {
            long[] now = read();
            phase = name;
            startAnon = now[0];
            maxAnon = now[0];
            maxFile = now[1];
        }

        synchronized String end() {
            long[] now = read();
            sample(now);
            return String.format(
                    Locale.ROOT,
                    "%s RssAnon: start %.1f GB, peak %.1f GB, end %.1f GB; peak RssFile %.1f GB",
                    phase,
                    startAnon / 1e6,
                    maxAnon / 1e6,
                    now[0] / 1e6,
                    maxFile / 1e6);
        }

        private synchronized void sample(long[] v) {
            maxAnon = Math.max(maxAnon, v[0]);
            maxFile = Math.max(maxFile, v[1]);
        }

        @Override
        public void run() {
            while (running) {
                sample(read());
                try {
                    Thread.sleep(50);
                } catch (InterruptedException e) {
                    return;
                }
            }
        }

        void stopSampling() {
            running = false;
        }

        /** {RssAnon, RssFile} in kB; zeros where /proc is not available. */
        private static long[] read() {
            long[] v = new long[2];
            try {
                List<String> lines = Files.readAllLines(Path.of("/proc/self/status"));
                for (String l : lines) {
                    if (l.startsWith("RssAnon:")) {
                        v[0] = kb(l);
                    } else if (l.startsWith("RssFile:")) {
                        v[1] = kb(l);
                    }
                }
            } catch (IOException e) {
                // not Linux
            }
            return v;
        }

        private static long kb(String line) {
            return Long.parseLong(line.replaceAll("[^0-9]", ""));
        }
    }
}
