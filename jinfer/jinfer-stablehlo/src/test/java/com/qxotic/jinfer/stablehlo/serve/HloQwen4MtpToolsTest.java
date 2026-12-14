package com.qxotic.jinfer.stablehlo.serve;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.jinfer.models.qwen4exp.Qwen4Exp;
import com.qxotic.jinfer.models.qwen4exp.Qwen4ExpTestGgufs;
import com.qxotic.jinfer.stablehlo.models.qwen4exp.Qwen4ExpHloExporter;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * TODO-qwen4exp P3.1 / P3.2: a Qwen4 whose draft block ships apart ({@code mtp-*.gguf}) through the
 * tools. {@code HloExportTool --draft 3 --mtp} exports the block (its {@code mtp:} slots read the
 * sidecar); {@link HloPackages#open} refuses the package without the sidecar; {@code HloCheckTool
 * --speculate 3 --mtp} compares it with the Java model, the sidecar attached as its {@code
 * speculation} companion; {@code run_package.py --mtp} runs it on jaxlib (opt-in, {@code
 * -Dstablehlo.jax.python}).
 */
class HloQwen4MtpToolsTest {

    private static final int CONTEXT = 24;

    @TempDir Path dir;
    private Path trunk, sidecar;
    private long pleRows;
    private Tokenizer tokenizer;

    @BeforeEach
    void writeModel() throws Exception {
        Builder metadata = Qwen4ExpTestGgufs.metadata();
        Qwen4Exp.Configuration c = Qwen4ExpTestGgufs.config(metadata);
        ExportedModel slots =
                Qwen4ExpHloExporter.export(
                        c,
                        new Qwen4ExpHloExporter.Options(CONTEXT, 1)
                                .withMtp(new Qwen4ExpHloExporter.Mtp(false), 1));
        pleRows = pleRows(slots.manifest());
        trunk = dir.resolve("qwen4-tiny.gguf");
        sidecar = dir.resolve("mtp-qwen4-tiny.gguf");
        try (Arena arena = Arena.ofShared()) {
            Map<String, MemoryView<MemorySegment>> t =
                    Qwen4ExpTestGgufs.tensors(c, slots, false, arena);
            Qwen4ExpTestGgufs.writeTrunk(metadata, c, t, trunk);
            Qwen4ExpTestGgufs.writeSidecar(metadata, c, false, t, sidecar);
        }
        tokenizer = tokenizer(c.vocabularySize());
    }

    private static long pleRows(ProgramManifest m) {
        return m.weights().stream()
                .filter(w -> w.name().equals("per_layer_token_embd.weight"))
                .findFirst()
                .orElseThrow()
                .type()
                .dims()[0];
    }

    /**
     * A tokenizer whose vocabulary is {@code t0…} plus Qwen's chat specials in its last ids (the
     * Qwen4 provider looks them up); nothing else is read (no prompt text in these tests).
     */
    private static Tokenizer tokenizer(int size) {
        String[] tokens = new String[size];
        for (int i = 0; i < size; i++) {
            tokens[i] = "t" + i;
        }
        List<String> specials =
                List.of(
                        "<|im_start|>",
                        "<|im_end|>",
                        "<|endoftext|>",
                        "<think>",
                        "</think>",
                        "<|vision_start|>",
                        "<|vision_end|>");
        for (int i = 0; i < specials.size(); i++) {
            tokens[size - specials.size() + i] = specials.get(i);
        }
        List<String> all = List.of(tokens);
        com.qxotic.toknroll.Vocabulary vocabulary =
                new com.qxotic.toknroll.Vocabulary() {
                    @Override
                    public int size() {
                        return size;
                    }

                    @Override
                    public String token(int id) {
                        return tokens[id];
                    }

                    @Override
                    public int id(String text) {
                        return all.indexOf(text);
                    }

                    @Override
                    public boolean contains(int id) {
                        return id >= 0 && id < size;
                    }

                    @Override
                    public boolean contains(String text) {
                        return all.contains(text);
                    }

                    @Override
                    public java.util.Iterator<java.util.Map.Entry<String, Integer>> iterator() {
                        java.util.List<java.util.Map.Entry<String, Integer>> entries =
                                new java.util.ArrayList<>();
                        for (int i = 0; i < size; i++) {
                            entries.add(java.util.Map.entry(tokens[i], i));
                        }
                        return entries.iterator();
                    }

                    @Override
                    public boolean isTokenOfType(int id, com.qxotic.toknroll.TokenType type) {
                        boolean special = specials.contains(tokens[id]);
                        return type
                                == (special
                                        ? com.qxotic.toknroll.StandardTokenType.CONTROL
                                        : com.qxotic.toknroll.StandardTokenType.NORMAL);
                    }
                };
        return (Tokenizer)
                java.lang.reflect.Proxy.newProxyInstance(
                        HloQwen4MtpToolsTest.class.getClassLoader(),
                        new Class<?>[] {Tokenizer.class},
                        (proxy, method, args) -> {
                            if (method.getName().equals("vocabulary")) return vocabulary;
                            throw new UnsupportedOperationException(method.getName());
                        });
    }

    private HloExportTool.Result export(String... extra) throws Exception {
        List<String> argv =
                new java.util.ArrayList<>(
                        List.of(
                                trunk.toString(),
                                "--out",
                                dir.resolve("out").toString(),
                                "--context",
                                String.valueOf(CONTEXT),
                                "--prefill",
                                "8"));
        argv.addAll(List.of(extra));
        PrintStream quiet =
                new PrintStream(new ByteArrayOutputStream(), true, StandardCharsets.UTF_8);
        return HloExportTool.export(
                HloExportTool.parse(argv.toArray(String[]::new)), quiet, tokenizer);
    }

    @Test
    void exportOpenAndCheckWithTheSidecar() throws Exception {
        assertThrows(
                HloExportTool.UsageException.class,
                () -> HloExportTool.parse(trunk.toString(), "--out", "x", "--mtp", "m.gguf"));
        HloExportTool.Result r = export("--draft", "3", "--mtp", sidecar.toString());
        ProgramManifest m = r.pkg().model().manifest();
        assertEquals(1, m.entries(EntryPoint.Kind.DRAFT).size(), "draft_3");
        assertEquals(1, m.entries(EntryPoint.Kind.SCORE).size(), "score_4");
        assertTrue(
                m.weights().stream()
                        .anyMatch(w -> w.name().equals(Qwen4ExpHloExporter.MTP_TOKEN_EMBD)));
        assertEquals(
                Qwen4ExpHloExporter.MTP_TOKEN_EMBD,
                r.pkg().weightFallbacks().get(Qwen4ExpHloExporter.MTP_OUTPUT),
                "the sidecar's tied head");
        assertTrue(r.pkg().checkpoints().isPresent());
        assertTrue(r.warnings().isEmpty(), r.warnings().toString());
        String json = Files.readString(r.dir().resolve(HloExportTool.EXPORT_JSON));
        assertTrue(json.contains(sidecar.toAbsolutePath().toString()), json);

        try (Arena arena = Arena.ofShared()) {
            IllegalArgumentException e =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> HloPackages.open(r.dir(), trunk, "interpreter", arena));
            assertTrue(e.getMessage().contains("mtp-*.gguf"), e.getMessage());
        }

        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        PrintStream out = new PrintStream(bytes, true, StandardCharsets.UTF_8);
        int status =
                HloCheckTool.run(
                        new String[] {
                            r.dir().toString(),
                            trunk.toString(),
                            "--backend",
                            "interpreter",
                            "--prompt-ids",
                            "3,1,4,1,5,9,2,6,5,3",
                            "--steps",
                            "6",
                            "--speculate",
                            "3",
                            "--mtp",
                            sidecar.toString()
                        },
                        out,
                        out,
                        tokenizer);
        String log = bytes.toString(StandardCharsets.UTF_8);
        System.out.print(log);
        assertEquals(0, status, log);
        assertTrue(log.contains("tokens not its own greedy token: 0"), log);
    }

    /**
     * TODO-qwen4exp P4.3: {@code HloExportTool --media 4} adds {@code embed_4} and the media state;
     * {@code HloCheckTool --media 4} feeds seeded rows after the prompt on both sides (the Java
     * model reads embedding rows without a tower) and decodes past them.
     */
    @Test
    void checkToolWithMediaRows() throws Exception {
        HloExportTool.Result r =
                export("--media", "4", "--draft", "3", "--mtp", sidecar.toString());
        ProgramManifest m = r.pkg().model().manifest();
        assertEquals(1, m.entries(EntryPoint.Kind.EMBED).size(), "embed_4");
        assertTrue(
                m.state().stream().anyMatch(x -> x.name().equals(Qwen4ExpHloExporter.ROPE_DELTA)));
        // the padded PLE table keeps its stored rows (the real GGUF's case)
        assertEquals(
                pleRows + Qwen4ExpTestGgufs.PLE_PADDING_ROWS, pleRows(m), "per_layer_token_embd");
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        PrintStream out = new PrintStream(bytes, true, StandardCharsets.UTF_8);
        int status =
                HloCheckTool.run(
                        new String[] {
                            r.dir().toString(),
                            trunk.toString(),
                            "--backend",
                            "interpreter",
                            "--prompt-ids",
                            "3,1,4,1,5,9,2,6",
                            "--steps",
                            "6",
                            "--media",
                            "6",
                            "--mtp",
                            sidecar.toString()
                        },
                        out,
                        out,
                        tokenizer);
        String log = bytes.toString(StandardCharsets.UTF_8);
        System.out.print(log);
        assertEquals(0, status, log);
        assertTrue(log.contains("top-1 8/8"), log);
    }

    /** run_package.py binds the {@code mtp:} slots from {@code --mtp}, else refuses. */
    @Test
    void runPackageReadsTheSidecar() throws Exception {
        String python = System.getProperty("stablehlo.jax.python");
        assumeTrue(python != null && !python.isBlank(), "-Dstablehlo.jax.python not given");
        HloExportTool.Result r = export("--draft", "3", "--mtp", sidecar.toString());
        String tool = Path.of("tools/run_package.py").toAbsolutePath().toString();
        List<String> base =
                List.of(python, tool, r.dir().toString(), trunk.toString(), "--feed", "3,1,4");
        Process refused = new ProcessBuilder(base).redirectErrorStream(true).start();
        String log = new String(refused.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        assertTrue(refused.waitFor() != 0 && log.contains("--mtp"), log);

        List<String> command = new java.util.ArrayList<>(base);
        command.addAll(List.of("--feed", "1", "--generate", "3", "--mtp", sidecar.toString()));
        Process p = new ProcessBuilder(command).redirectErrorStream(true).start();
        log = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        System.out.print(log);
        assertEquals(0, p.waitFor(), log);
    }
}
