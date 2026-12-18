package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.models.llama.Llama;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** {@link HloBenchTool} on the synthetic Llama package, on the interpreter. */
class HloBenchToolTest {

    @TempDir Path dir;

    private record Run(int status, String out, String err) {}

    private static Run run(String... argv) throws Exception {
        ByteArrayOutputStream out = new ByteArrayOutputStream(), err = new ByteArrayOutputStream();
        int status =
                HloBenchTool.run(
                        argv,
                        new PrintStream(out, true, StandardCharsets.UTF_8),
                        new PrintStream(err, true, StandardCharsets.UTF_8));
        return new Run(
                status, out.toString(StandardCharsets.UTF_8), err.toString(StandardCharsets.UTF_8));
    }

    @Test
    void timesPrefillAndDecodeNearTheEndOfTheContext() throws Exception {
        Llama.Configuration config = SyntheticLlamaGguf.config(2);
        Path gguf = dir.resolve("synthetic-llama.gguf");
        SyntheticLlamaGguf.write(config, 11, gguf);
        PrintStream quiet = new PrintStream(new ByteArrayOutputStream(), true);
        Path pkg =
                HloExportTool.export(
                                HloExportTool.parse(
                                        new String[] {
                                            gguf.toString(),
                                            "--out",
                                            dir.resolve("out").toString(),
                                            "--context",
                                            "32",
                                            "--prefill",
                                            "8"
                                        }),
                                quiet,
                                SyntheticLlamaGguf.tokenizer(config.vocabularySize()))
                        .dir();

        Run r =
                run(
                        pkg.toString(),
                        gguf.toString(),
                        "--backend",
                        "interpreter",
                        "--prefill",
                        "1",
                        "--decode",
                        "2",
                        "--warmup",
                        "1");
        assertEquals(0, r.status(), r.err());
        // (1 + 1) prefill calls of 8 + (1 + 2) decodes = 19 tokens: starts at 32 - 19
        assertTrue(r.out().contains("starting at position 13"), r.out());
        assertTrue(r.out().contains("prefill_8: 1 calls after 1 warm-up"), r.out());
        assertTrue(r.out().contains("decode: 2 calls after 1 warm-up"), r.out());

        Run filled =
                run(
                        pkg.toString(),
                        gguf.toString(),
                        "--backend",
                        "interpreter",
                        "--prefill",
                        "0",
                        "--decode",
                        "2",
                        "--position",
                        "20",
                        "--fill",
                        "12");
        assertEquals(0, filled.status(), filled.err());
        assertTrue(filled.out().contains("fill: 12 tokens from position 8 in"), filled.out());
        assertTrue(
                filled.out().contains("starting at position 20 (caches filled by 12 tokens)"),
                filled.out());
        assertTrue(filled.out().contains("decode: 2 calls after 1 warm-up"), filled.out());

        Run overfill =
                run(
                        pkg.toString(),
                        gguf.toString(),
                        "--backend",
                        "interpreter",
                        "--prefill",
                        "0",
                        "--decode",
                        "1",
                        "--position",
                        "4",
                        "--fill",
                        "5");
        assertEquals(2, overfill.status());
        assertTrue(overfill.err().contains("exceeds the start position 4"), overfill.err());

        Run tooFar =
                run(
                        pkg.toString(),
                        gguf.toString(),
                        "--backend",
                        "interpreter",
                        "--position",
                        "30");
        assertEquals(2, tooFar.status());
        assertTrue(tooFar.err().contains("exceeds the capacity 32"), tooFar.err());
    }

    @Test
    void usageErrors() throws Exception {
        assertEquals(2, run().status());
        assertEquals(0, run("--help").status());
        Run missing = run("pkg-only");
        assertEquals(2, missing.status());
        assertTrue(missing.err().contains("required"), missing.err());
        assertEquals(2, run("a", "b", "--decode", "-1").status());
        assertEquals(2, run("a", "b", "--bogus").status());
        assertEquals(2, run("a", "b", "--fill", "-1").status());
    }
}
