package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.iree.JotaConfig;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import org.junit.jupiter.api.Test;

/** A raw_fused package compiles with the mmt4d ukernels off, unless the user says otherwise. */
class FusedDecodeConfigTest {

    private static final String UKERNELS_OFF = "--iree-llvmcpu-enable-ukernels=none";

    private static IreeConfig config(Map<String, String> env) {
        return IreeConfig.from(JotaConfig.of(new Properties(), env, null, null));
    }

    @Test
    void llvmCpuGetsUkernelsOffFirst() {
        List<String> flags = HloModelProvider.fusedDecode(config(Map.of())).compilerFlags();
        assertTrue(flags.contains(UKERNELS_OFF));
        assertEquals(UKERNELS_OFF, flags.get(flags.indexOf(UKERNELS_OFF)));
        assertEquals(
                config(Map.of()).compilerFlags().size() + 1,
                flags.size(),
                "exactly one flag added");
    }

    @Test
    void userFlagComesAfterAndOverrides() {
        List<String> flags =
                HloModelProvider.fusedDecode(
                                config(
                                        Map.of(
                                                "JOTA_IREE_COMPILER_FLAGS",
                                                "--iree-llvmcpu-enable-ukernels=default")))
                        .compilerFlags();
        assertTrue(
                flags.indexOf(UKERNELS_OFF)
                        < flags.indexOf("--iree-llvmcpu-enable-ukernels=default"));
    }

    @Test
    void otherTargetsUnchanged() {
        IreeConfig vmvx =
                IreeConfig.from(
                        JotaConfig.of(
                                props("jota.iree.target.backends", "vmvx"), Map.of(), null, null));
        assertFalse(HloModelProvider.fusedDecode(vmvx).compilerFlags().contains(UKERNELS_OFF));
        IreeConfig cuda =
                IreeConfig.from(
                        JotaConfig.of(
                                props("jota.iree.target.device", "cuda"), Map.of(), null, null));
        assertFalse(HloModelProvider.fusedDecode(cuda).compilerFlags().contains(UKERNELS_OFF));
    }

    private static Properties props(String key, String value) {
        Properties p = new Properties();
        p.setProperty(key, value);
        return p;
    }
}
