package com.qxotic.jinfer.models.gemma4;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4VisionHloExporter;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramPackage;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HostArgument;
import com.qxotic.jinfer.stablehlo.runtime.HostData;
import com.qxotic.jinfer.stablehlo.runtime.InterpreterHloRunner;
import com.qxotic.jinfer.stablehlo.serve.HloVision;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * A vision program saved as a package ({@code HloExportTool --mmproj}) runs from the package and
 * the mmproj's own tensors: the 4-D patch kernel bound to its {@code [out, in]} slot by {@link
 * GgufWeights} (no flattening by the caller), bit-identical to the in-memory export {@link
 * HloVision#wrap} runs.
 */
class Gemma4VisionPackageTest {

    private static final int PATCHES = 16;

    @Test
    void packageRunsFromTheMmprojTensors(@TempDir Path dir) throws Exception {
        Path mmproj = dir.resolve("mmproj-gemma4v.gguf");
        Gemma4VisionWrapTest.write(mmproj);
        try (Arena arena = Arena.ofShared()) {
            HloVision.Exported e =
                    HloVision.export(mmproj, new int[] {PATCHES}, FloatType.F32, arena);
            assertEquals(Gemma4VisionHloExporter.ARCHITECTURE, e.projectorType());
            assertNotEquals(
                    e.key(),
                    HloVision.export(mmproj, new int[] {PATCHES, 32}, FloatType.F32, arena).key(),
                    "the key follows the entries");
            Path pkgDir = dir.resolve("vision");
            new ProgramPackage(e.key(), e.model(), 0, 0, Map.of(), Optional.empty()).write(pkgDir);
            ProgramPackage read = ProgramPackage.read(pkgDir);
            assertEquals(e.key(), read.key());
            assertEquals(List.of(), read.model().manifest().state());

            Map<String, MemoryView<MemorySegment>> raw;
            try (FileChannel ch = FileChannel.open(mmproj, StandardOpenOption.READ)) {
                GGUF g = ModelLoader.readGguf(ch, mmproj.toString());
                raw = ModelLoader.loadTensors(ch, g, arena);
            }
            assertEquals(4, raw.get("v.patch_embd.weight").shape().rank(), "stored 4-D");
            Map<String, MemoryView<MemorySegment>> flat = new HashMap<>(raw);
            Gemma4VisionHloExporter.Config c = (Gemma4VisionHloExporter.Config) e.config();
            flat.put(
                    "v.patch_embd.weight",
                    raw.get("v.patch_embd.weight")
                            .view(Shape.flat(c.visionDim(), c.patchVector())));

            InterpreterHloRunner fromPackage = new InterpreterHloRunner(read.model());
            fromPackage.bindWeights(GgufWeights.of(raw, Map.of()));
            InterpreterHloRunner inMemory = new InterpreterHloRunner(e.model());
            inMemory.bindWeights(GgufWeights.of(flat, Map.of()));

            EntryPoint entry = fromPackage.visionEntry(PATCHES);
            List<HostArgument> inputs = inputs(arena, c.patchVector(), 12);
            assertArrayEquals(
                    inMemory.encode(entry, inputs), fromPackage.encode(entry, inputs), 0f);
        }
    }

    /** Random patches in [−1, 1] on a 4×4 grid, {@code count} of them real. */
    private static List<HostArgument> inputs(Arena arena, int patchVector, int count) {
        Random r = new Random(5);
        float[] patches = new float[PATCHES * patchVector];
        for (int i = 0; i < patches.length; i++) {
            patches[i] = r.nextFloat() * 2 - 1;
        }
        int[] coords = new int[PATCHES * 2];
        for (int i = 0; i < PATCHES; i++) {
            coords[2 * i] = i % 4;
            coords[2 * i + 1] = i / 4;
        }
        return List.of(
                new HostArgument(
                        TensorType.of(FloatType.F32, PATCHES, patchVector),
                        HostData.fromFloats(arena, FloatType.F32, patches)),
                HostArgument.i32(arena, coords, PATCHES, 2),
                HostArgument.scalar(arena, count));
    }
}
