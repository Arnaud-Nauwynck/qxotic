package com.qxotic.jinfer.stablehlo.serve;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGMLType;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.Vocabulary;
import java.io.IOException;
import java.lang.reflect.Proxy;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.OptionalInt;
import java.util.SplittableRandom;

/**
 * A tiny Llama GGUF with random F32 weights (and every optional bias), written to disk so the whole
 * {@code Models.load} path runs on it; plus a tokenizer that only knows its vocabulary size.
 */
final class SyntheticLlamaGguf {

    private SyntheticLlamaGguf() {}

    /** dim 32, {@code layers} layers, 4 heads / 2 KV heads of 8, vocabulary 61, hidden 96. */
    static Llama.Configuration config(int layers) {
        return new Llama.Configuration(
                32, layers, 4, 2, 8, 61, 96, 1e-5f, 10_000f, 8, 64, 1f, 1f, 1f, 0f, 0, 0f, 0);
    }

    static void write(Llama.Configuration c, long seed, Path file) throws IOException {
        Map<String, float[]> tensors = new LinkedHashMap<>();
        Map<String, long[]> shapes = new LinkedHashMap<>();
        SplittableRandom random = new SplittableRandom(seed);
        int dim = c.embeddingLength(), q = c.queryDim(), kv = c.kvDim(), hidden = c.hiddenDim();
        put(tensors, shapes, random, "token_embd.weight", 1f, c.vocabularySize(), dim);
        put(tensors, shapes, random, "output_norm.weight", 0.2f, dim);
        put(tensors, shapes, random, "output.weight", 0.3f, c.vocabularySize(), dim);
        for (int l = 0; l < c.numberOfLayers(); l++) {
            String p = "blk." + l + ".";
            put(tensors, shapes, random, p + "attn_norm.weight", 0.2f, dim);
            put(tensors, shapes, random, p + "attn_q.weight", 0.3f, q, dim);
            put(tensors, shapes, random, p + "attn_k.weight", 0.3f, kv, dim);
            put(tensors, shapes, random, p + "attn_v.weight", 0.3f, kv, dim);
            put(tensors, shapes, random, p + "attn_output.weight", 0.3f, dim, q);
            put(tensors, shapes, random, p + "ffn_norm.weight", 0.2f, dim);
            put(tensors, shapes, random, p + "ffn_gate.weight", 0.3f, hidden, dim);
            put(tensors, shapes, random, p + "ffn_up.weight", 0.3f, hidden, dim);
            put(tensors, shapes, random, p + "ffn_down.weight", 0.3f, dim, hidden);
            put(tensors, shapes, random, p + "attn_q.bias", 0.1f, q);
            put(tensors, shapes, random, p + "attn_v.bias", 0.1f, kv);
            put(tensors, shapes, random, p + "ffn_down.bias", 0.1f, dim);
        }
        Builder b =
                Builder.newBuilder()
                        .putString("general.architecture", "llama")
                        .putString("general.name", "synthetic")
                        .putUnsignedInteger("llama.context_length", c.maxContextLength())
                        .putUnsignedInteger("llama.embedding_length", dim)
                        .putUnsignedInteger("llama.block_count", c.numberOfLayers())
                        .putUnsignedInteger("llama.attention.head_count", c.numberOfHeads())
                        .putUnsignedInteger(
                                "llama.attention.head_count_kv", c.numberOfKeyValueHeads())
                        .putUnsignedInteger("llama.feed_forward_length", hidden)
                        .putUnsignedInteger("llama.rope.dimension_count", c.ropeDimensionCount())
                        .putFloat("llama.rope.freq_base", c.ropeTheta())
                        .putFloat("llama.attention.layer_norm_rms_epsilon", c.rmsNormEps());
        long offset = 0;
        for (var e : shapes.entrySet()) {
            long[] dims = e.getValue();
            long[] gguf = new long[dims.length];
            for (int i = 0; i < dims.length; i++) {
                gguf[i] = dims[dims.length - 1 - i];
            }
            b.putTensor(TensorEntry.create(e.getKey(), gguf, GGMLType.F32, offset));
            long bytes = (long) tensors.get(e.getKey()).length * Float.BYTES;
            offset += (bytes + 31) / 32 * 32;
        }
        GGUF gguf = b.build();
        GGUF.write(gguf, file);
        try (FileChannel out = FileChannel.open(file, StandardOpenOption.WRITE)) {
            long base = GGUF.read(file).getTensorDataOffset();
            for (TensorEntry t : gguf.getTensors()) {
                float[] values = tensors.get(t.name());
                ByteBuffer bytes =
                        ByteBuffer.allocate(values.length * Float.BYTES)
                                .order(ByteOrder.LITTLE_ENDIAN);
                bytes.asFloatBuffer().put(values);
                long at = base + t.offset();
                while (bytes.hasRemaining()) {
                    at += out.write(bytes, at);
                }
            }
        }
    }

    private static void put(
            Map<String, float[]> tensors,
            Map<String, long[]> shapes,
            SplittableRandom random,
            String name,
            float scale,
            long... dims) {
        int n = 1;
        for (long d : dims) {
            n *= (int) d;
        }
        float[] values = new float[n];
        boolean norm = name.endsWith("norm.weight");
        for (int i = 0; i < n; i++) {
            float r = (float) (random.nextDouble() * 2 - 1) * scale;
            values[i] = norm ? 1f + r : r;
        }
        tensors.put(name, values);
        shapes.put(name, dims);
    }

    /** A tokenizer that only knows its vocabulary size (all the model loaders read). */
    static Tokenizer tokenizer(int size) {
        Vocabulary vocabulary =
                (Vocabulary)
                        Proxy.newProxyInstance(
                                SyntheticLlamaGguf.class.getClassLoader(),
                                new Class<?>[] {Vocabulary.class},
                                (proxy, method, args) -> {
                                    if (method.getName().equals("size")) return size;
                                    if (method.getName().equals("findId")) {
                                        return OptionalInt.empty();
                                    }
                                    throw new UnsupportedOperationException(method.getName());
                                });
        return (Tokenizer)
                Proxy.newProxyInstance(
                        SyntheticLlamaGguf.class.getClassLoader(),
                        new Class<?>[] {Tokenizer.class},
                        (proxy, method, args) -> {
                            if (method.getName().equals("vocabulary")) return vocabulary;
                            throw new UnsupportedOperationException(method.getName());
                        });
    }
}
