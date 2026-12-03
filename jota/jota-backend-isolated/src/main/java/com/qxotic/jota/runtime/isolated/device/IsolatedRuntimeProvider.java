package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.Device;
import com.qxotic.jota.DeviceType;
import com.qxotic.jota.runtime.DeviceRuntime;
import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import com.qxotic.jota.runtime.isolated.IsolationConfig;
import com.qxotic.jota.runtime.isolated.server.IsolatedServerMain;
import com.qxotic.jota.runtime.spi.DeviceRuntimeProvider;
import com.qxotic.jota.runtime.spi.RuntimeProbe;
import java.nio.file.Path;
import java.time.Duration;
import java.util.Arrays;
import java.util.Map;
import java.util.Set;

/**
 * Provides the {@code isolated} device: a proxy that runs every graph in a child JVM on the target
 * device named by {@value DeviceService#TARGET_PROPERTY} (default {@code panama}), so a native
 * crash of the target fails the execution instead of killing this JVM.
 *
 * <p>Its priority is the lowest: it is used only when asked for ({@code isolated:0}). The child
 * starts on the first execution, not when the runtime is created.
 *
 * <p>Settings, from {@code -D}, the environment ({@code JOTA_ISOLATED_TARGET}...), {@code
 * ./config/jota.properties} or {@code ~/jota/jota.properties} (see {@link IsolatedSettings}):
 *
 * <ul>
 *   <li>{@value DeviceService#TARGET_PROPERTY}: the device the child runs on ({@code panama});
 *   <li>{@value #JVM_OPTIONS_PROPERTY}: extra child JVM options, separated by spaces ({@code
 *       -Xmx8g});
 *   <li>{@value #CALL_TIMEOUT_PROPERTY}: seconds after which an execution is abandoned and the
 *       child killed (none);
 *   <li>{@value #MAX_RESTARTS_PROPERTY} / {@value #RESTART_WINDOW_PROPERTY}: crashes tolerated
 *       within a window before the device gives up (3 within 300 s);
 *   <li>{@value #LOG_DIR_PROPERTY}: directory of the child's per-start logs and fatal error logs
 *       (none: a private temp directory per child); {@value #MAX_LOG_FILES_PROPERTY}: starts whose
 *       logs are kept there (10);
 *   <li>{@value #WARM_SPARE_PROPERTY}: keep a second child started, to take over at once after a
 *       crash ({@code false}; costs a second process);
 *   <li>{@value #INLINE_LIMIT_PROPERTY}: data regions up to this size travel inside the message,
 *       larger ones through a shared memory file (65536; 0: always shared memory);
 *   <li>{@code jota.isolated.env.<NAME>}: an environment variable of the child, e.g. {@code
 *       jota.isolated.env.CUDA_VISIBLE_DEVICES=1} or {@code LD_LIBRARY_PATH}.
 * </ul>
 *
 * <p>Every other {@code jota.*} system property is passed on to the child, so the target's own
 * settings (e.g. {@code jota.xla.plugin}) reach it; the child also runs in this JVM's working
 * directory and inherits its environment, so it reads the same configuration files and variables.
 */
public final class IsolatedRuntimeProvider extends DeviceRuntimeProvider {

    /** The {@code isolated} device type. */
    public static final DeviceType ISOLATED = DeviceType.fromId("isolated");

    public static final String JVM_OPTIONS_PROPERTY = "jota.isolated.jvmOptions";
    public static final String CALL_TIMEOUT_PROPERTY = "jota.isolated.callTimeoutSeconds";
    public static final String MAX_RESTARTS_PROPERTY = "jota.isolated.maxRestarts";
    public static final String RESTART_WINDOW_PROPERTY = "jota.isolated.restartWindowSeconds";
    public static final String LOG_DIR_PROPERTY = "jota.isolated.logDir";
    public static final String MAX_LOG_FILES_PROPERTY = "jota.isolated.maxLogFiles";
    public static final String INLINE_LIMIT_PROPERTY = "jota.isolated.inlineLimitBytes";
    public static final String WARM_SPARE_PROPERTY = "jota.isolated.warmSpare";

    /**
     * {@code true} (default): results stay in the child until read and uploaded inputs are kept
     * there (phase B); {@code false}: every execution copies its inputs and its result (phase A).
     */
    public static final String RESIDENT_PROPERTY = "jota.isolated.resident";

    static final Set<String> CAPABILITIES = Set.of("graph.compilation", "process.isolation");

    @Override
    public DeviceType deviceType() {
        return ISOLATED;
    }

    @Override
    public int priority() {
        return -1000;
    }

    @Override
    public RuntimeProbe probe() {
        if (Boolean.getBoolean(IsolatedServerMain.CHILD_PROPERTY)) {
            return RuntimeProbe.missingSoftware(
                    "Not available inside an isolated child JVM",
                    "The child runs the target device directly");
        }
        return RuntimeProbe.available(
                "Isolated child JVMs running "
                        + String.join(", ", IsolatedSettings.fromProcess().targets())
                        + " (started on first use)");
    }

    /** One device per entry of {@value DeviceService#TARGET_PROPERTY}, each with its own child. */
    @Override
    public int deviceCount() {
        return IsolatedSettings.fromProcess().targets().size();
    }

    @Override
    public Map<String, String> properties(int deviceIndex) {
        String target = target(deviceIndex);
        return Map.of(
                "device.name",
                "isolated:" + target,
                "device.vendor",
                "jota",
                "isolated.target",
                target);
    }

    @Override
    public Set<String> capabilities(int deviceIndex) {
        return CAPABILITIES;
    }

    @Override
    protected DeviceRuntime createForDevice(Device device) {
        int index = Math.toIntExact(device.index());
        IsolatedSettings all = IsolatedSettings.fromProcess();
        if (index >= all.targets().size()) {
            throw new IllegalArgumentException(
                    device
                            + " does not exist: "
                            + DeviceService.TARGET_PROPERTY
                            + " lists "
                            + all.targets().size()
                            + " target(s)");
        }
        IsolatedSettings settings = all.forDevice(index);
        IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                        childConfig(settings, all.targets().size() > 1 ? index : -1),
                        settings.getInt(MAX_RESTARTS_PROPERTY, 3),
                        Duration.ofSeconds(settings.getInt(RESTART_WINDOW_PROPERTY, 300)));
        if (Boolean.parseBoolean(settings.get(WARM_SPARE_PROPERTY, "false"))) {
            supervisor.enableWarmSpare();
        }
        IsolatedDeviceRuntime runtime =
                new IsolatedDeviceRuntime(
                        device,
                        supervisor,
                        properties(index),
                        inlineLimit(settings),
                        Boolean.parseBoolean(settings.get(RESIDENT_PROPERTY, "true")));
        Runtime.getRuntime()
                .addShutdownHook(new Thread(runtime::close, "isolated-device-shutdown"));
        return runtime;
    }

    /** {@value #INLINE_LIMIT_PROPERTY}, at most a quarter of the frame size. */
    static long inlineLimit(IsolatedSettings settings) {
        long limit =
                settings.getInt(
                        INLINE_LIMIT_PROPERTY, (int) IsolatedComputeEngine.DEFAULT_INLINE_LIMIT);
        long max = IsolationConfig.defaults().maxFrameBytes() / 4;
        if (limit < 0 || limit > max) {
            throw new IllegalArgumentException(
                    INLINE_LIMIT_PROPERTY + " must be in [0, " + max + "]: " + limit);
        }
        return limit;
    }

    /** The target of {@code isolated:<index>}. */
    static String target(int index) {
        return IsolatedSettings.fromProcess().forDevice(index).target();
    }

    /**
     * The child configuration from the settings of one device.
     *
     * @param logIndex when {@code >= 0}, the logs go to {@code isolated-<logIndex>} under the log
     *     directory, so several devices sharing it do not rotate each other's logs
     */
    static IsolationConfig childConfig(IsolatedSettings settings, int logIndex) {
        IsolationConfig.Builder b =
                IsolationConfig.builder().heartbeat(Duration.ofSeconds(2), Duration.ofSeconds(30));
        System.getProperties()
                .stringPropertyNames()
                .forEach(
                        key -> {
                            if (key.startsWith("jota.")
                                    && !key.equals(IsolatedServerMain.CHILD_PROPERTY)) {
                                b.systemProperty(key, System.getProperty(key));
                            }
                        });
        b.systemProperty(DeviceService.TARGET_PROPERTY, settings.target());
        settings.childEnvironment().forEach(b::environment);
        String options = settings.get(JVM_OPTIONS_PROPERTY, "");
        if (!options.isEmpty()) {
            Arrays.stream(options.split("\\s+")).forEach(b::addJvmOption);
        }
        settings.get(CALL_TIMEOUT_PROPERTY)
                .ifPresent(
                        t ->
                                b.callTimeout(Duration.ofSeconds(Long.parseLong(t)))
                                        .timeoutAction(IsolationConfig.TimeoutAction.KILL));
        settings.get(LOG_DIR_PROPERTY)
                .ifPresent(
                        dir -> {
                            Path logs = expandHome(dir).toAbsolutePath();
                            b.logDirectory(
                                    logIndex >= 0 ? logs.resolve("isolated-" + logIndex) : logs);
                        });
        b.maxLogFiles(settings.getInt(MAX_LOG_FILES_PROPERTY, 10));
        return b.build();
    }

    private static Path expandHome(String path) {
        if (path.equals("~") || path.startsWith("~/")) {
            return Path.of(
                    System.getProperty("user.home"), path.substring(1).replaceFirst("^/", ""));
        }
        return Path.of(path);
    }
}
