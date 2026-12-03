package com.qxotic.jinfer.bench;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.json.Json;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class BenchJsonTest {

    @Test
    void settingsKeepOnlyBackendPropertiesAndEnvironment() {
        Properties props = new Properties();
        props.setProperty("jinfer.hlo.backend", "xla");
        props.setProperty("jam.native.disabled", "true");
        props.setProperty("jota.xla.plugin", "/p.so");
        props.setProperty("java.version", "25");
        Map<String, Object> s =
                BenchJson.settings(
                        props, Map.of("JAM_NATIVE_ISA", "avx2", "HOME", "/home/x", "JOTA_X", "1"));
        assertEquals(
                List.of(
                        "env:JAM_NATIVE_ISA",
                        "env:JOTA_X",
                        "jam.native.disabled",
                        "jinfer.hlo.backend",
                        "jota.xla.plugin"),
                List.copyOf(s.keySet()));
    }

    @Test
    void nonFiniteNumbersBecomeNull() {
        assertEquals(Json.NULL, BenchJson.number(Double.NaN));
        assertEquals(Json.NULL, BenchJson.number(Double.POSITIVE_INFINITY));
        assertEquals(1.5, BenchJson.number(1.5));
        assertEquals(List.of(1.0, Json.NULL), BenchJson.numbers(new double[] {1, Double.NaN}));
    }

    @Test
    void writeRoundTripsAndReplacesTheFile(@TempDir Path dir) throws Exception {
        Map<String, Object> model = new LinkedHashMap<>();
        model.put("name", "m");
        model.put(
                "tests",
                List.of(Map.of("test", "pp512", "tps", BenchJson.numbers(new double[] {10, 12}))));
        BenchJson report =
                new BenchJson(Map.of("runtime", "C2"), Map.of("n_prompt", 512), Map.of());
        Path file = dir.resolve("sub/report.json");
        report.write(file);
        assertEquals(0, ((List<?>) Json.parseMap(Files.readString(file)).get("models")).size());

        report.addModel(model);
        report.write(file);
        Map<String, Object> parsed = Json.parseMap(Files.readString(file));
        assertEquals(BenchJson.SCHEMA, parsed.get("schema"));
        List<?> models = (List<?>) parsed.get("models");
        assertEquals("m", ((Map<?, ?>) models.get(0)).get("name"));
        assertTrue(Json.isValid(Files.readString(file)));
        try (var files = Files.list(file.getParent())) {
            assertFalse(files.anyMatch(f -> f.toString().endsWith(".tmp")), "temp file left");
        }
    }
}
