package com.qxotic.jinfer.bench;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class BackendDescriptionTest {

    /** Stands in for HloLanguageModel: describes itself by name, no compile-time link. */
    static final class SelfDescribed {
        public Map<String, Object> backendDescription() {
            return Map.of("route", "hlo", "backend", "xla", "compile_ms", 12.5);
        }
    }

    @Test
    void aSelfDescribedModelIsIdentifiedByItsBackend() {
        Map<String, Object> d = JinferBench.backendDescription(new SelfDescribed());
        assertEquals("hlo-xla", d.get("id"));
        assertEquals(12.5, d.get("compile_ms"));
    }

    @Test
    void anyOtherModelIsAJavaPortOnTheFirstJamProvider() {
        Map<String, Object> d = JinferBench.backendDescription(new Object());
        assertEquals("java", d.get("route"));
        List<?> jam = (List<?>) d.get("jam");
        assertEquals(jam.isEmpty() ? "java" : "jam-" + jam.get(0), d.get("id"));
        assertTrue(d.containsKey("jam"));
    }
}
