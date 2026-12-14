package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.MetadataValueType;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.Vocabulary;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.Proxy;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The Java port against llama.cpp itself, with no quantization in the way: the tiny qwen4exp
 * checkpoint of the parity tests (8 layers: DeltaNet, full attention with QSA past the dense
 * prefix, PLE, hyper-connections, MoE with a shared expert) written as an F32 GGUF, fed the same
 * token batches by {@code dump_logits} (the llama.cpp driver of the Qwen4 drift checks) and by
 * {@link Qwen4Exp}. Both keep an F16 cache. Every last-row logit vector is compared.
 *
 * <p>Opt-in: skips unless the {@code dump_logits} binary exists ({@code -Dqwen4exp.dumpLogits=...};
 * the default is the qwen4 run directory next to this repository, built by its {@code build.sh}).
 */
@Tag("integration")
final class Qwen4ExpLlamaCppTinyTest {

    private static final Path DUMP_LOGITS =
            Path.of(
                    System.getProperty(
                            "qwen4exp.dumpLogits",
                            "../../../models/stablehlo-exports/qwen4/llamadump/dump_logits"));

    private static final int VOCAB = 64;

    @TempDir Path dir;

    @Test
    void javaPortMatchesLlamaCppOnF32Weights() throws Exception {
        assumeTrue(Files.isExecutable(DUMP_LOGITS), "no dump_logits at " + DUMP_LOGITS);
        Builder metadata =
                Qwen4ExpTestGgufs.metadata()
                        // a vocabulary-less model: llama.cpp takes the size from this key
                        .putString("tokenizer.ggml.model", "none")
                        .putInteger("qwen4exp.vocab_size", VOCAB);
        // llama.cpp reads its scalar hyperparameters as u32 and the hash constants as u64 arrays,
        // and refuses i32 / i64 (as the converter writes them)
        for (String key : List.copyOf(metadata.getMetadataKeys())) {
            MetadataValueType type = metadata.getType(key);
            if (type == MetadataValueType.INT32) {
                metadata.putUnsignedInteger(key, metadata.getValue(Integer.class, key));
            } else if (type == MetadataValueType.ARRAY
                    && metadata.getComponentType(key) == MetadataValueType.INT64) {
                metadata.putArrayOfUnsignedLong(key, metadata.getValue(long[].class, key));
            }
        }
        Qwen4Exp.Configuration c = Qwen4ExpTestGgufs.config(metadata);
        ExportedModel slots = Qwen4ExpHloExporter.export(c, new Qwen4ExpHloExporter.Options(16, 1));
        Path gguf = dir.resolve("qwen4-tiny-f32.gguf");
        try (Arena arena = Arena.ofShared()) {
            Map<String, MemoryView<MemorySegment>> t =
                    Qwen4ExpTestGgufs.tensors(c, slots, false, arena);
            Qwen4ExpTestGgufs.writeTrunk(metadata, c, t, gguf);
        }

        // a 30-token prompt (past QSA's dense prefix of topK + pool - 1 = 19), a short batch,
        // then single tokens: prefill, the batched kernels and the gemv path all show
        List<int[]> batches = new ArrayList<>();
        java.util.Random r = new java.util.Random(11);
        for (int size : new int[] {30, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}) {
            int[] b = new int[size];
            for (int i = 0; i < size; i++) b[i] = r.nextInt(VOCAB - 8); // not PLE's eos/image ids
            batches.add(b);
        }
        StringBuilder feed = new StringBuilder();
        for (int[] b : batches) {
            feed.append("--feed ");
            for (int i = 0; i < b.length; i++) feed.append(i == 0 ? "" : ",").append(b[i]);
            feed.append('\n');
        }
        Files.writeString(dir.resolve("feed.txt"), feed, StandardCharsets.UTF_8);

        Path llamaOut = dir.resolve("llama-logits.f32");
        Process p =
                new ProcessBuilder(
                                DUMP_LOGITS.toString(),
                                gguf.toString(),
                                dir.resolve("feed.txt").toString(),
                                llamaOut.toString(),
                                "4",
                                "128")
                        .redirectErrorStream(true)
                        .start();
        String log = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        assertEquals(0, p.waitFor(), log);
        float[] llama = floats(llamaOut);
        assertEquals(batches.size() * VOCAB, llama.length, log);

        float[] java = new float[llama.length];
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model = Qwen4Exp.loadModel(gguf, GGUF.read(gguf), arena, tokenizer(VOCAB));
            // warm the Vector API code: cold code reduces in another order
            for (int warm = 0; warm < 3; warm++) run(model, batches, new float[java.length]);
            run(model, batches, java);
        }

        double worst = 0, worstRel = 0;
        int flips = 0;
        StringBuilder rows = new StringBuilder();
        for (int b = 0; b < batches.size(); b++) {
            double d = 0, m = 0;
            int ja = 0, la = 0;
            for (int v = 0; v < VOCAB; v++) {
                int i = b * VOCAB + v;
                d = Math.max(d, Math.abs(java[i] - llama[i]));
                m = Math.max(m, Math.abs(llama[i]));
                if (java[i] > java[b * VOCAB + ja]) ja = v;
                if (llama[i] > llama[b * VOCAB + la]) la = v;
            }
            if (ja != la) flips++;
            worst = Math.max(worst, d);
            worstRel = Math.max(worstRel, d / m);
            rows.append(
                    String.format(
                            "row %2d (%2d tokens): max |dlogit| %.3e  (max |logit| %.3f)%n",
                            b, batches.get(b).length, d, m));
        }
        System.out.print(rows);
        System.out.printf(
                "tiny F32 Java vs llama.cpp: max |dlogit| %.3e, max rel %.3e, %d argmaxes differ%n",
                worst, worstRel, flips);
        assertEquals(0, flips, rows.toString());
        assertTrue(worstRel < 1e-3, "max rel " + worstRel + "\n" + rows);
    }

    private static void run(Qwen4Exp model, List<int[]> batches, float[] out) {
        int total = batches.stream().mapToInt(b -> b.length).sum();
        try (Qwen4Exp.State state = model.newState(total, 32)) {
            for (int b = 0; b < batches.size(); b++) {
                int[] tokens = batches.get(b);
                model.ingest(state, Batch.score(tokens));
                Views.copyToArray(
                        Views.castToSegmentBacked(model.logits(state, tokens.length - 1), "logits"),
                        0,
                        out,
                        b * VOCAB,
                        VOCAB,
                        "logits");
            }
        }
    }

    private static float[] floats(Path file) throws java.io.IOException {
        ByteBuffer bytes = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        float[] data = new float[bytes.remaining() / Float.BYTES];
        bytes.asFloatBuffer().get(data);
        return data;
    }

    /** A vocabulary of {@code size} plain tokens; the model reads nothing else of the tokenizer. */
    private static Tokenizer tokenizer(int size) {
        Vocabulary vocabulary =
                (Vocabulary)
                        Proxy.newProxyInstance(
                                Qwen4ExpLlamaCppTinyTest.class.getClassLoader(),
                                new Class<?>[] {Vocabulary.class},
                                (proxy, method, args) ->
                                        switch (method.getName()) {
                                            case "size" -> size;
                                            case "token" -> "t" + args[0];
                                            case "id" -> -1;
                                            case "contains" -> false;
                                            default ->
                                                    throw new UnsupportedOperationException(
                                                            method.getName());
                                        });
        return (Tokenizer)
                Proxy.newProxyInstance(
                        Qwen4ExpLlamaCppTinyTest.class.getClassLoader(),
                        new Class<?>[] {Tokenizer.class},
                        (proxy, method, args) -> {
                            if (method.getName().equals("vocabulary")) return vocabulary;
                            throw new UnsupportedOperationException(method.getName());
                        });
    }
}
