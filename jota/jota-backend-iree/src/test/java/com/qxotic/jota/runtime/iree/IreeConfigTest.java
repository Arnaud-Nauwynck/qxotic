package com.qxotic.jota.runtime.iree;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class IreeConfigTest {

    @TempDir Path tmp;

    private IreeConfig config(Properties props, Map<String, String> env) {
        return IreeConfig.from(JotaConfig.of(props, env, null, null));
    }

    @Test
    void defaultsTargetHostCpu() {
        var config = config(new Properties(), Map.of());
        assertTrue(config.compilerLibrary().isEmpty());
        assertEquals(
                List.of(
                        "--iree-hal-target-device=local",
                        "--iree-hal-local-target-device-backends=llvm-cpu",
                        "--iree-llvmcpu-target-cpu=host",
                        "--iree-llvmcpu-link-embedded=false",
                        "--iree-input-demote-f64-to-f32=false",
                        "--iree-input-demote-i64-to-i32=false"),
                config.compilerFlags());
    }

    @Test
    void vmvxHasNoCpuFlag() {
        var props = new Properties();
        props.setProperty(IreeConfig.TARGET_BACKENDS, "vmvx");
        assertEquals(
                List.of(
                        "--iree-hal-target-device=local",
                        "--iree-hal-local-target-device-backends=vmvx",
                        "--iree-input-demote-f64-to-f32=false",
                        "--iree-input-demote-i64-to-i32=false"),
                config(props, Map.of()).compilerFlags());
    }

    @Test
    void gpuDeviceAndExtraFlagsFromEnvironment() {
        var config =
                config(
                        new Properties(),
                        Map.of(
                                "JOTA_IREE_TARGET_DEVICE", "cuda",
                                "JOTA_IREE_COMPILER_FLAGS",
                                        "--iree-cuda-target=sm_80 \"--a=b c\""));
        assertEquals(
                List.of(
                        "--iree-hal-target-device=cuda",
                        "--iree-input-demote-f64-to-f32=false",
                        "--iree-input-demote-i64-to-i32=false",
                        "--iree-cuda-target=sm_80",
                        "--a=b c"),
                config.compilerFlags());
    }

    @Test
    void globalCompilerFlagsAreSeparateFromSessionFlags() {
        var config =
                config(
                        new Properties(),
                        Map.of(
                                "JOTA_IREE_COMPILER_GLOBAL_FLAGS",
                                "--iree-hal-memoization=false \"--a=b c\""));
        assertEquals(List.of("--iree-hal-memoization=false", "--a=b c"), config.compilerGlobalFlags());
        assertEquals(
                List.of(
                        "--iree-hal-target-device=local",
                        "--iree-hal-local-target-device-backends=llvm-cpu",
                        "--iree-llvmcpu-target-cpu=host",
                        "--iree-llvmcpu-link-embedded=false",
                        "--iree-input-demote-f64-to-f32=false",
                        "--iree-input-demote-i64-to-i32=false"),
                config.compilerFlags());
        assertEquals(List.of(), config(new Properties(), Map.of()).compilerGlobalFlags());
    }

    @Test
    void firstFlagsPrecedeUserFlags() {
        var props = new Properties();
        props.setProperty(IreeConfig.COMPILER_FLAGS, "--iree-llvmcpu-enable-ukernels=default");
        var config =
                config(props, Map.of())
                        .withFirstFlags(List.of("--iree-llvmcpu-enable-ukernels=none"));
        List<String> flags = config.compilerFlags();
        assertEquals(
                List.of(
                        "--iree-llvmcpu-enable-ukernels=none",
                        "--iree-llvmcpu-enable-ukernels=default"),
                flags.subList(flags.size() - 2, flags.size()));
    }

    @Test
    void splitFlags() {
        assertEquals(List.of(), IreeConfig.splitFlags("   "));
        assertEquals(List.of("a", "b"), IreeConfig.splitFlags(" a  b "));
        assertEquals(List.of("x y", "z\"w", ""), IreeConfig.splitFlags("\"x y\" z\\\"w \"\""));
        assertThrows(IllegalArgumentException.class, () -> IreeConfig.splitFlags("\"open"));
    }

    @Test
    void libraryDirectoryIsSearched() throws IOException {
        Path lib = Files.createFile(tmp.resolve("libIREECompiler.so"));
        var props = new Properties();
        props.setProperty(IreeConfig.COMPILER_LIB, tmp.toString());
        assertEquals(lib, config(props, Map.of()).compilerLibrary().orElseThrow());
    }

    @Test
    void taskWorkersIsUnsetOrAPositiveInteger() {
        var props = new Properties();
        JotaConfig config = JotaConfig.of(props, Map.of(), null, null);
        assertTrue(IreeConfig.taskWorkers(config).isEmpty());
        props.setProperty(IreeConfig.TASK_WORKERS, " 4 ");
        assertEquals(4, IreeConfig.taskWorkers(config).getAsInt());
        for (String bad : new String[] {"0", "-1", "four", "4 --x=1"}) {
            props.setProperty(IreeConfig.TASK_WORKERS, bad);
            assertThrows(IllegalArgumentException.class, () -> IreeConfig.taskWorkers(config));
        }
    }
}
