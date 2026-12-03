package com.qxotic.jinfer.distributed;

import static com.qxotic.jinfer.distributed.DistributedLlamaTest.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.models.llama.Llama;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** {@link Models#load} picks the distributed provider only when it is switched on. */
class DistributedLlamaProviderTest {

    @Test
    void offByDefaultThenTakesOverInProcess(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("model.gguf");
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(4), false, true, 9);
                Arena weights = Arena.ofShared()) {
            synthetic.writeGguf(file);
            LoadedModel<?> bundled = Models.load(file, weights, Map.of(), synthetic.tokenizer());
            Llama reference = assertInstanceOf(Llama.class, bundled.model());

            LoadedModel<?> loaded;
            System.setProperty(DistributedSettings.MODE, "inproc");
            System.setProperty(DistributedSettings.WORKERS, "3");
            System.setProperty(DistributedSettings.CONTEXT, "64");
            System.setProperty(DistributedSettings.MAX_TOKENS, "8");
            try {
                loaded = Models.load(file, weights, Map.of(), synthetic.tokenizer());
            } finally {
                System.clearProperty(DistributedSettings.MODE);
                System.clearProperty(DistributedSettings.WORKERS);
                System.clearProperty(DistributedSettings.CONTEXT);
                System.clearProperty(DistributedSettings.MAX_TOKENS);
            }
            DistributedLlama model = assertInstanceOf(DistributedLlama.class, loaded.model());
            try {
                assertEquals(4, model.session().program().worldSize());
                assertEquals(bundled.stopTokens(), loaded.stopTokens());
                assertEquals(bundled.seed(), loaded.seed());
                assertThrows(IllegalArgumentException.class, () -> model.newState(65, 8));
                int[] prompt = {1, 2, 3, 5, 8, 13, 21, 34, 55, 0, 1, 1};
                try (Llama.State e = reference.newState(64, 16);
                        DistributedLlama.State a = model.newState(64, 16)) {
                    reference.ingest(e, Batch.prefill(java.util.Arrays.copyOf(prompt, 8)));
                    reference.ingest(e, Batch.prefill(java.util.Arrays.copyOfRange(prompt, 8, 12)));
                    model.ingest(a, Batch.prefill(prompt)); // 8 + 4 on the ring
                    assertClose(floats(reference.logits(e, 0)), floats(model.logits(a, 0)), "");
                }
            } finally {
                model.session().close();
            }
        }
    }

    @Test
    void settingsReadPropertiesThenEnvironmentNames() {
        DistributedSettings s =
                DistributedSettings.from(
                        name ->
                                switch (name) {
                                    case DistributedSettings.MODE -> "Kubernetes";
                                    case DistributedSettings.CONTEXT -> "8192";
                                    case DistributedSettings.OBJECTIVE -> "min_stages";
                                    default -> null;
                                });
        assertEquals("kubernetes", s.mode());
        assertEquals(8192, s.contextCapacity());
        assertEquals(4096, s.planOptions(4096).contextCapacity()); // capped by the model
        assertEquals(
                com.qxotic.jota.distributed.plan.Objective.MIN_STAGES,
                s.planOptions(1).objective());
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        DistributedSettings.from(
                                n -> n.equals(DistributedSettings.MODE) ? "yes" : null));
    }

    @Test
    void theTokenComesFromAFileAndIsNeverPrinted(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("ring-token");
        java.nio.file.Files.writeString(file, "s3cret\n"); // as a mounted Secret may end
        DistributedSettings s =
                DistributedSettings.from(
                        n -> n.equals(DistributedSettings.TOKEN_FILE) ? file.toString() : null);
        assertEquals("s3cret", s.sharedToken());
        assertEquals("s3cret", s.transportOptions().sharedToken());
        assertFalse(s.toString().contains("s3cret"), s.toString());
        assertFalse(s.transportOptions().toString().contains("s3cret"));

        IllegalArgumentException both =
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                DistributedSettings.from(
                                        n ->
                                                switch (n) {
                                                    case DistributedSettings.TOKEN -> "x";
                                                    case DistributedSettings.TOKEN_FILE ->
                                                            file.toString();
                                                    default -> null;
                                                }));
        assertTrue(both.getMessage().contains("not both"), both.getMessage());

        Path missing = dir.resolve("missing");
        IllegalArgumentException unreadable =
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                DistributedSettings.from(
                                        n ->
                                                n.equals(DistributedSettings.TOKEN_FILE)
                                                        ? missing.toString()
                                                        : null));
        assertTrue(unreadable.getMessage().contains("cannot read"), unreadable.getMessage());

        Path empty = dir.resolve("empty");
        java.nio.file.Files.writeString(empty, " \n");
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        DistributedSettings.from(
                                n ->
                                        n.equals(DistributedSettings.TOKEN_FILE)
                                                ? empty.toString()
                                                : null));
    }

    private static float[] floats(com.qxotic.jota.memory.MemoryView<?> view) {
        return Views.toFloatArray(Views.castToSegmentBacked(view, "logits"), "logits");
    }
}
