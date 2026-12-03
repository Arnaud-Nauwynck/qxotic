package com.qxotic.jota.runtime.isolated.device;

import java.io.IOException;
import java.io.Reader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Properties;

/**
 * The {@code jota.isolated.*} settings of the parent, looked up like the other backends' settings;
 * first match wins:
 *
 * <ol>
 *   <li>the system property ({@code -Djota.isolated.target=xla});
 *   <li>the environment variable, upper case with {@code _} for every other character ({@code
 *       JOTA_ISOLATED_TARGET});
 *   <li>{@code ./config/jota.properties}, relative to the working directory;
 *   <li>{@code ~/jota/jota.properties}.
 * </ol>
 *
 * <p>Blank values count as unset. {@code jota.isolated.env.<NAME>=value} entries (system properties
 * and files only: environment variable names cannot round-trip) give the child's extra environment,
 * e.g. {@code jota.isolated.env.CUDA_VISIBLE_DEVICES=1}.
 *
 * <p>{@link #forDevice(int)} gives the view of one {@code isolated:<i>} device: a key {@code
 * jota.isolated.<i>.<name>} (at any level) wins over {@code jota.isolated.<name>}, and its {@code
 * jota.isolated.<i>.env.*} entries are added to (and override) the common ones.
 *
 * <p>The child runs in the parent's working directory and inherits its environment, so the target
 * backend in the child reads the same files and variables by itself; only system properties need
 * passing on.
 */
final class IsolatedSettings {

    static final String PREFIX = "jota.isolated.";
    static final String ENV_PREFIX = PREFIX + "env.";

    private final Properties systemProperties;
    private final Map<String, String> environment;
    private final List<Properties> files;

    /** The device index whose {@code jota.isolated.<i>.*} keys win, or -1 for the common view. */
    private final int device;

    private IsolatedSettings(
            Properties systemProperties,
            Map<String, String> environment,
            List<Properties> files,
            int device) {
        this.systemProperties = systemProperties;
        this.environment = environment;
        this.files = files;
        this.device = device;
    }

    /** The settings of device {@code isolated:<index>}. */
    IsolatedSettings forDevice(int index) {
        if (index < 0) {
            throw new IllegalArgumentException("index < 0: " + index);
        }
        return new IsolatedSettings(systemProperties, environment, files, index);
    }

    /** From this process: system properties, environment, the two files. */
    static IsolatedSettings fromProcess() {
        List<Path> files = new ArrayList<>(2);
        String userDir = System.getProperty("user.dir");
        if (userDir != null && !userDir.isBlank()) {
            files.add(Path.of(userDir, "config", "jota.properties"));
        }
        String home = System.getProperty("user.home");
        if (home != null && !home.isBlank()) {
            files.add(Path.of(home, "jota", "jota.properties"));
        }
        return of(System.getProperties(), System.getenv(), files);
    }

    /** Explicit layers, for tests; missing files are skipped. */
    static IsolatedSettings of(
            Properties systemProperties, Map<String, String> environment, List<Path> files) {
        List<Properties> loaded = new ArrayList<>();
        for (Path file : files) {
            if (Files.isRegularFile(file)) {
                Properties p = new Properties();
                try (Reader r = Files.newBufferedReader(file, StandardCharsets.UTF_8)) {
                    p.load(r);
                } catch (IOException e) {
                    throw new UncheckedIOException("Cannot read jota configuration " + file, e);
                }
                loaded.add(p);
            }
        }
        return new IsolatedSettings(
                Objects.requireNonNull(systemProperties),
                Map.copyOf(environment),
                List.copyOf(loaded),
                -1);
    }

    static String envName(String key) {
        return key.replaceAll("[^A-Za-z0-9]", "_").toUpperCase(Locale.ROOT);
    }

    Optional<String> get(String key) {
        if (device >= 0 && key.startsWith(PREFIX)) {
            Optional<String> specific =
                    lookup(PREFIX + device + "." + key.substring(PREFIX.length()));
            if (specific.isPresent()) {
                return specific;
            }
        }
        return lookup(key);
    }

    private Optional<String> lookup(String key) {
        String v = blankToNull(systemProperties.getProperty(key));
        if (v == null) {
            v = blankToNull(environment.get(envName(key)));
        }
        for (int i = 0; v == null && i < files.size(); i++) {
            v = blankToNull(files.get(i).getProperty(key));
        }
        return Optional.ofNullable(v);
    }

    String get(String key, String defaultValue) {
        return get(key).orElse(defaultValue);
    }

    int getInt(String key, int defaultValue) {
        return get(key).map(v -> parseInt(key, v)).orElse(defaultValue);
    }

    /** The device targets: the comma-separated {@code jota.isolated.target} ({@code panama}). */
    List<String> targets() {
        List<String> targets = new ArrayList<>();
        for (String t : lookup(DeviceService.TARGET_PROPERTY).orElse("panama").split(",")) {
            if (!t.isBlank()) {
                targets.add(t.strip());
            }
        }
        return targets.isEmpty() ? List.of("panama") : List.copyOf(targets);
    }

    /**
     * The target of this device: {@code jota.isolated.<i>.target}, else entry {@code i} of {@link
     * #targets()} (the first one in the common view).
     */
    String target() {
        List<String> targets = targets();
        if (device < 0) {
            return targets.getFirst();
        }
        return lookup(PREFIX + device + ".target")
                .orElse(device < targets.size() ? targets.get(device) : targets.getLast());
    }

    /**
     * The child's extra environment from the {@code jota.isolated.env.*} entries, then this
     * device's {@code jota.isolated.<i>.env.*} entries.
     */
    Map<String, String> childEnvironment() {
        Map<String, String> env = new LinkedHashMap<>();
        collectEnvLayers(ENV_PREFIX, env);
        if (device >= 0) {
            collectEnvLayers(PREFIX + device + ".env.", env);
        }
        return env;
    }

    private void collectEnvLayers(String prefix, Map<String, String> env) {
        // lowest precedence first, so higher layers overwrite
        for (int i = files.size() - 1; i >= 0; i--) {
            collectEnv(files.get(i), prefix, env);
        }
        collectEnv(systemProperties, prefix, env);
    }

    private static void collectEnv(Properties p, String prefix, Map<String, String> env) {
        for (String key : p.stringPropertyNames()) {
            if (key.startsWith(prefix) && key.length() > prefix.length()) {
                String name = key.substring(prefix.length());
                String value = p.getProperty(key);
                if (value == null || value.isBlank()) {
                    env.remove(name);
                } else {
                    env.put(name, value.strip());
                }
            }
        }
    }

    private static int parseInt(String key, String value) {
        try {
            return Integer.parseInt(value.strip());
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(key + " is not an integer: " + value, e);
        }
    }

    private static String blankToNull(String v) {
        return v == null || v.isBlank() ? null : v.strip();
    }
}
