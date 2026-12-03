package com.qxotic.jota.runtime.isolated.device;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.runtime.isolated.IsolationConfig;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class IsolatedSettingsTest {

    @TempDir Path dir;

    private Path file(String name, String content) throws Exception {
        Path f = dir.resolve(name);
        Files.writeString(f, content);
        return f;
    }

    private static Properties props(String... kv) {
        Properties p = new Properties();
        for (int i = 0; i < kv.length; i += 2) {
            p.setProperty(kv[i], kv[i + 1]);
        }
        return p;
    }

    @Test
    void firstMatchWinsAndBlankFallsThrough() throws Exception {
        Path project =
                file(
                        "project.properties",
                        "jota.isolated.target=iree\njota.isolated.maxRestarts=7\n");
        Path user =
                file(
                        "user.properties",
                        "jota.isolated.target=cuda\njota.isolated.logDir=/var/log/j\n");
        IsolatedSettings s =
                IsolatedSettings.of(
                        props("jota.isolated.target", " "), // as Maven passes an unset property
                        Map.of("JOTA_ISOLATED_TARGET", "xla"),
                        List.of(project, user, dir.resolve("missing.properties")));
        assertEquals("xla", s.get("jota.isolated.target").orElseThrow());
        assertEquals(7, s.getInt("jota.isolated.maxRestarts", 3));
        assertEquals("/var/log/j", s.get("jota.isolated.logDir").orElseThrow());
        assertEquals(10, s.getInt("jota.isolated.maxLogFiles", 10));

        IsolatedSettings noEnv =
                IsolatedSettings.of(new Properties(), Map.of(), List.of(project, user));
        assertEquals("iree", noEnv.get("jota.isolated.target").orElseThrow());
        IsolatedSettings sysProp =
                IsolatedSettings.of(
                        props("jota.isolated.target", "panama"),
                        Map.of("JOTA_ISOLATED_TARGET", "xla"),
                        List.of(project));
        assertEquals("panama", sysProp.get("jota.isolated.target").orElseThrow());
    }

    @Test
    void childEnvironmentMergesLayers() throws Exception {
        Path project =
                file(
                        "p.properties",
                        "jota.isolated.env.CUDA_VISIBLE_DEVICES=1\n"
                                + "jota.isolated.env.LD_LIBRARY_PATH=/opt/a\n");
        Path user =
                file(
                        "u.properties",
                        "jota.isolated.env.CUDA_VISIBLE_DEVICES=0\n"
                                + "jota.isolated.env.OMP_NUM_THREADS=4\n");
        IsolatedSettings s =
                IsolatedSettings.of(
                        props("jota.isolated.env.LD_LIBRARY_PATH", "/opt/b"),
                        Map.of(),
                        List.of(project, user));
        assertEquals(
                Map.of(
                        "CUDA_VISIBLE_DEVICES",
                        "1",
                        "LD_LIBRARY_PATH",
                        "/opt/b",
                        "OMP_NUM_THREADS",
                        "4"),
                s.childEnvironment());
    }

    @Test
    void childConfigUsesTheSettings() throws Exception {
        Path project =
                file(
                        "p.properties",
                        String.join(
                                "\n",
                                "jota.isolated.target=xla",
                                "jota.isolated.jvmOptions=-Xmx1g  -Dfoo=bar",
                                "jota.isolated.callTimeoutSeconds=30",
                                "jota.isolated.logDir=" + dir.resolve("logs"),
                                "jota.isolated.maxLogFiles=4",
                                "jota.isolated.env.CUDA_VISIBLE_DEVICES=2"));
        IsolationConfig config =
                IsolatedRuntimeProvider.childConfig(
                        IsolatedSettings.of(new Properties(), Map.of(), List.of(project))
                                .forDevice(0),
                        -1);
        assertEquals("xla", config.systemProperties().get(DeviceService.TARGET_PROPERTY));
        assertTrue(config.jvmOptions().containsAll(List.of("-Xmx1g", "-Dfoo=bar")));
        assertEquals(30, config.callTimeout().toSeconds());
        assertEquals(IsolationConfig.TimeoutAction.KILL, config.timeoutAction());
        assertEquals(dir.resolve("logs"), config.logDirectory());
        assertEquals(4, config.maxLogFiles());
        assertEquals("2", config.environment().get("CUDA_VISIBLE_DEVICES"));
    }

    @Test
    void oneDevicePerTargetWithPerDeviceOverrides() throws Exception {
        Path project =
                file(
                        "p.properties",
                        String.join(
                                "\n",
                                "jota.isolated.target=cuda:0, cuda:0 ,",
                                "jota.isolated.jvmOptions=-Xmx4g",
                                "jota.isolated.1.jvmOptions=-Xmx8g",
                                "jota.isolated.logDir=" + dir.resolve("logs"),
                                "jota.isolated.env.OMP_NUM_THREADS=4",
                                "jota.isolated.env.CUDA_VISIBLE_DEVICES=0",
                                "jota.isolated.1.env.CUDA_VISIBLE_DEVICES=1"));
        IsolatedSettings all =
                IsolatedSettings.of(
                        props("jota.isolated.2.target", "ignored: no third entry"),
                        Map.of(),
                        List.of(project));
        assertEquals(List.of("cuda:0", "cuda:0"), all.targets());

        IsolationConfig first = IsolatedRuntimeProvider.childConfig(all.forDevice(0), 0);
        IsolationConfig second = IsolatedRuntimeProvider.childConfig(all.forDevice(1), 1);
        assertEquals("cuda:0", second.systemProperties().get(DeviceService.TARGET_PROPERTY));
        assertTrue(first.jvmOptions().contains("-Xmx4g"));
        assertTrue(second.jvmOptions().contains("-Xmx8g"));
        assertTrue(!second.jvmOptions().contains("-Xmx4g"));
        assertEquals(
                Map.of("OMP_NUM_THREADS", "4", "CUDA_VISIBLE_DEVICES", "0"), first.environment());
        assertEquals(
                Map.of("OMP_NUM_THREADS", "4", "CUDA_VISIBLE_DEVICES", "1"), second.environment());
        // separate log directories: one device's rotation never deletes the other's logs
        assertEquals(dir.resolve("logs").resolve("isolated-0"), first.logDirectory());
        assertEquals(dir.resolve("logs").resolve("isolated-1"), second.logDirectory());

        // a per-device target wins over the list entry
        IsolatedSettings override =
                IsolatedSettings.of(
                        props(
                                "jota.isolated.target",
                                "panama,panama",
                                "jota.isolated.1.target",
                                "xla"),
                        Map.of(),
                        List.of());
        assertEquals("panama", override.forDevice(0).target());
        assertEquals("xla", override.forDevice(1).target());
        assertEquals(
                List.of("panama"),
                IsolatedSettings.of(new Properties(), Map.of(), List.of()).targets());
    }

    @Test
    void inlineLimitIsBounded() {
        assertEquals(
                65536,
                IsolatedRuntimeProvider.inlineLimit(
                        IsolatedSettings.of(new Properties(), Map.of(), List.of())));
        assertEquals(
                0,
                IsolatedRuntimeProvider.inlineLimit(
                        IsolatedSettings.of(
                                props("jota.isolated.inlineLimitBytes", "0"),
                                Map.of(),
                                List.of())));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        IsolatedRuntimeProvider.inlineLimit(
                                IsolatedSettings.of(
                                        props("jota.isolated.inlineLimitBytes", "1000000000"),
                                        Map.of(),
                                        List.of())));
    }

    @Test
    void badIntegersAreReported() {
        IsolatedSettings s =
                IsolatedSettings.of(
                        props("jota.isolated.maxRestarts", "three"), Map.of(), List.of());
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> s.getInt("jota.isolated.maxRestarts", 3));
        assertTrue(e.getMessage().contains("jota.isolated.maxRestarts"));
    }

    @Test
    void envNames() {
        assertEquals(
                "JOTA_ISOLATED_CALLTIMEOUTSECONDS",
                IsolatedSettings.envName("jota.isolated.callTimeoutSeconds"));
    }
}
