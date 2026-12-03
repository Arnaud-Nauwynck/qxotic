package com.qxotic.jinfer.bench;

import com.qxotic.format.json.Json;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * The machine-readable report of a {@link JinferBench} run ({@code --json <file>}): one JSON
 * document with the runtime, the parameters, the settings that choose a backend, and one entry per
 * model holding the raw per-repetition throughputs beside their mean and standard deviation.
 *
 * <p>The file is rewritten after every model, through a temporary file and a move, so a run that
 * dies on a later model still leaves the earlier ones readable. Doubles that are not finite (a
 * measurement that did not happen) are written as {@code null}; JSON has no NaN.
 *
 * <p>The {@value #SCHEMA} layout:
 *
 * <pre>{@code
 * { "schema": "jinfer-bench/1",
 *   "runtime":  { "version", "runtime", "java", "vm", "jam": [...], "threads", "threads_requested",
 *                 "os", "arch", "cpu", "processors" },
 *   "params":   { "n_prompt", "n_gen", "n_depth", "repetitions", "warmup", "no_warmup", "ctx",
 *                 "capabilities" },
 *   "settings": { "<jinfer.*|jam.*|jota.* property>": "...", "env:<JINFER_*|JAM_*|JOTA_*>": "..." },
 *   "models": [ { "name", "path", "file_bytes", "architecture", "model_class", "decision",
 *                 "load_ms", "peak_rss_mb",
 *                 "tests": [ { "test", "kind", "tokens", "depth", "ctx", "batch",
 *                              "warmup_passes", "tps": [...], "mean_tps", "stddev_tps" } ],
 *                 "capabilities": { "state_ms", "ttft_ms", "cache_hit_ms", "cache_full_ms",
 *                                   "cache_restored", "mtp_accepted_pct", "mtp_speedup",
 *                                   "media_cold_ms", "media_warm_ms" } | null } ] }
 * }</pre>
 */
final class BenchJson {

    static final String SCHEMA = "jinfer-bench/1";

    /** Property and environment prefixes that select or tune a compute backend. */
    private static final List<String> PROPERTY_PREFIXES = List.of("jinfer.", "jam.", "jota.");

    private static final List<String> ENV_PREFIXES = List.of("JINFER_", "JAM_", "JOTA_");

    private final Map<String, Object> root = new java.util.LinkedHashMap<>();
    private final List<Object> models = new ArrayList<>();

    BenchJson(Map<String, Object> runtime, Map<String, Object> params) {
        this(runtime, params, settings(System.getProperties(), System.getenv()));
    }

    BenchJson(Map<String, Object> runtime, Map<String, Object> params, Map<String, ?> settings) {
        root.put("schema", SCHEMA);
        root.put("runtime", runtime);
        root.put("params", params);
        root.put("settings", settings);
        root.put("models", models);
    }

    void addModel(Map<String, Object> model) {
        models.add(model);
    }

    String render() {
        return Json.stringify(root, true) + "\n";
    }

    /** Writes the whole report, replacing {@code file} in one move. */
    void write(Path file) throws IOException {
        Path dir = file.toAbsolutePath().getParent();
        if (dir != null) Files.createDirectories(dir);
        Path tmp = Files.createTempFile(dir, file.getFileName().toString(), ".tmp");
        try {
            Files.writeString(tmp, render(), StandardCharsets.UTF_8);
            try {
                Files.move(
                        tmp,
                        file,
                        StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE);
            } catch (java.nio.file.AtomicMoveNotSupportedException e) {
                Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    /**
     * The settings that decide which backend runs and how: system properties under {@code jinfer.},
     * {@code jam.} and {@code jota.}, and environment variables under {@code JINFER_}, {@code JAM_}
     * and {@code JOTA_} (keyed {@code env:NAME}), sorted.
     */
    static Map<String, Object> settings(java.util.Properties properties, Map<String, String> env) {
        Map<String, Object> out = new TreeMap<>();
        for (String key : properties.stringPropertyNames()) {
            if (PROPERTY_PREFIXES.stream().anyMatch(key::startsWith)) {
                out.put(key, properties.getProperty(key));
            }
        }
        env.forEach(
                (key, value) -> {
                    if (ENV_PREFIXES.stream().anyMatch(key::startsWith)) {
                        out.put("env:" + key, value);
                    }
                });
        return out;
    }

    /** A JSON number, or {@code null} for NaN and infinities. */
    static Object number(double value) {
        return Double.isFinite(value) ? (Object) value : Json.NULL;
    }

    /** A JSON array of numbers. */
    static List<Object> numbers(double[] values) {
        List<Object> out = new ArrayList<>(values.length);
        for (double v : values) out.add(number(v));
        return out;
    }

    /** A JSON array of integers (token ids). */
    static List<Object> ints(int[] values) {
        List<Object> out = new ArrayList<>(values.length);
        for (int v : values) out.add(v);
        return out;
    }

    /** {@code value}, or JSON {@code null} for Java null. */
    static Object orNull(Object value) {
        return value == null ? Json.NULL : value;
    }

    /** The CPU model name from {@code /proc/cpuinfo}, or null where it cannot be read. */
    static String cpuModel() {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/cpuinfo"))) {
                if (line.startsWith("model name") || line.startsWith("Model")) {
                    int colon = line.indexOf(':');
                    if (colon > 0) return line.substring(colon + 1).trim();
                }
            }
        } catch (Exception unreadable) {
            // not Linux, or /proc restricted
        }
        return null;
    }
}
