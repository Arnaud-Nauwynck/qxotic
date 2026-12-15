package com.qxotic.jinfer.stablehlo.serve;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

/**
 * Peak RssAnon / RssFile of this process ({@code /proc/self/status}) per phase, sampled every 50 ms
 * by a daemon thread ({@link HloBenchTool}, {@link HloCheckTool}). Anonymous memory is what the
 * backends and the Java side allocate; file pages are the mapped GGUFs.
 */
final class RssSampler extends Thread {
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
                "%s RssAnon: start %.1f GB, peak %.1f GB, end %.1f GB;"
                        + " RssFile: peak %.1f GB, end %.1f GB",
                phase,
                startAnon / 1e6,
                maxAnon / 1e6,
                now[0] / 1e6,
                maxFile / 1e6,
                now[1] / 1e6);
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
