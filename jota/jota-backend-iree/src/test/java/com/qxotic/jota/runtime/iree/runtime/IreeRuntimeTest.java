package com.qxotic.jota.runtime.iree.runtime;

import static java.lang.foreign.ValueLayout.JAVA_INT;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.iree.compiler.IreeCompiler;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.List;
import java.util.Optional;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Compiles a hand-written StableHLO program and runs it on the IREE runtime through FFM. */
class IreeRuntimeTest {

    private static final String ADD_MUL =
            """
            func.func @main(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<i32>) {
              %0 = stablehlo.add %a, %b : tensor<2x3xf32>
              %1 = stablehlo.multiply %0, %b : tensor<2x3xf32>
              %c = stablehlo.constant dense<42> : tensor<i32>
              return %1, %c : tensor<2x3xf32>, tensor<i32>
            }
            """;

    private static IreeConfig config() {
        IreeConfig config = IreeConfig.load();
        assumeTrue(config.compilerLibrary().isPresent(), IreeConfig.installHint());
        assumeTrue(config.runtimeLibrary().isPresent(), IreeConfig.runtimeInstallHint());
        return config;
    }

    @ParameterizedTest
    @ValueSource(strings = {"local-sync", "local-task"})
    void runsCompiledProgram(String driver) {
        IreeConfig config = config();
        byte[] vmfb =
                new IreeCompiler(
                                com.qxotic.jota.runtime.iree.compiler.IreeCompilerLibrary.open(
                                        config.compilerLibrary().get()),
                                config.compilerFlags(),
                                Optional.empty())
                        .compileText(ADD_MUL)
                        .vmfb();
        IreeRuntimeLibrary lib = IreeRuntimeLibrary.open(config.runtimeLibrary().get());
        try (IreeDevice device = IreeDevice.create(lib, driver);
                IreeModule module = device.load(vmfb);
                Arena arena = Arena.ofConfined()) {
            MemorySegment a = arena.allocateFrom(ValueLayout.JAVA_FLOAT, 1, 2, 3, 4, 5, 6);
            MemorySegment b = arena.allocateFrom(ValueLayout.JAVA_FLOAT, 1, 1, 1, 2, 2, 2);
            List<HostTensor> out =
                    module.call(
                            IreeModule.MAIN,
                            List.of(
                                    new HostTensor(IreeElementType.FLOAT_32, new long[] {2, 3}, a),
                                    new HostTensor(
                                            IreeElementType.FLOAT_32, new long[] {2, 3}, b)));
            assertEquals(2, out.size());
            assertArrayEquals(new long[] {2, 3}, out.get(0).shape());
            assertEquals(IreeElementType.FLOAT_32, out.get(0).elementType());
            assertArrayEquals(
                    new float[] {2, 3, 4, 12, 14, 16},
                    out.get(0).data().toArray(ValueLayout.JAVA_FLOAT));
            assertArrayEquals(new long[0], out.get(1).shape());
            assertEquals(42, out.get(1).data().get(ValueLayout.JAVA_INT, 0));
        }
    }

    /** A resident (imported) tensor gives the same results as a copied one, call after call. */
    @ParameterizedTest
    @ValueSource(strings = {"local-sync", "local-task"})
    void runsWithResidentInputs(String driver) {
        IreeConfig config = config();
        IreeRuntimeLibrary lib = IreeRuntimeLibrary.open(config.runtimeLibrary().get());
        assumeTrue(lib.supportsImport(), "runtime library predates shim ABI 2");
        byte[] vmfb =
                new IreeCompiler(
                                com.qxotic.jota.runtime.iree.compiler.IreeCompilerLibrary.open(
                                        config.compilerLibrary().get()),
                                config.compilerFlags(),
                                Optional.empty())
                        .compileText(ADD_MUL)
                        .vmfb();
        try (IreeDevice device = IreeDevice.create(lib, driver);
                IreeModule module = device.load(vmfb);
                Arena arena = Arena.ofConfined()) {
            MemorySegment a = arena.allocate(6 * 4, 64);
            a.copyFrom(MemorySegment.ofArray(new float[] {1, 2, 3, 4, 5, 6}));
            HostTensor host = new HostTensor(IreeElementType.FLOAT_32, new long[] {2, 3}, a);
            try (DeviceTensor resident = device.importHost(host)) {
                for (float k = 1; k <= 3; k++) {
                    MemorySegment b = arena.allocateFrom(ValueLayout.JAVA_FLOAT, k, k, k, k, k, k);
                    List<HostTensor> out =
                            module.call(
                                    IreeModule.MAIN,
                                    List.of(resident),
                                    List.of(
                                            new HostTensor(
                                                    IreeElementType.FLOAT_32,
                                                    new long[] {2, 3},
                                                    b)));
                    float[] expected = new float[6];
                    for (int i = 0; i < 6; i++) {
                        expected[i] = (i + 1 + k) * k;
                    }
                    assertArrayEquals(expected, out.get(0).data().toArray(ValueLayout.JAVA_FLOAT));
                }
            }
            MemorySegment unaligned = arena.allocate(6 * 4 + 4, 64).asSlice(4, 6 * 4);
            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            device.importHost(
                                    new HostTensor(
                                            IreeElementType.FLOAT_32,
                                            new long[] {2, 3},
                                            unaligned)));
        }
    }

    private static final String PASS_THROUGH =
            """
            func.func @main(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
              return %a : tensor<2x3xf32>
            }
            """;

    private static byte[] compile(IreeConfig config, String program) {
        return new IreeCompiler(
                        com.qxotic.jota.runtime.iree.compiler.IreeCompilerLibrary.open(
                                config.compilerLibrary().get()),
                        config.compilerFlags(),
                        Optional.empty())
                .compileText(program)
                .vmfb();
    }

    @ParameterizedTest
    @ValueSource(strings = {"local-sync", "local-task"})
    void chainsOutputsKeptOnTheDevice(String driver) {
        IreeConfig config = config();
        IreeRuntimeLibrary lib = IreeRuntimeLibrary.open(config.runtimeLibrary().get());
        assumeTrue(lib.supportsResidentOutputs(), "runtime library predates shim ABI 3");
        try (IreeDevice device = IreeDevice.create(lib, driver);
                IreeModule module = device.load(compile(config, ADD_MUL));
                Arena arena = Arena.ofConfined()) {
            float[] expected = {1, 2, 3, 4, 5, 6};
            DeviceTensor x;
            try (Arena upload = Arena.ofConfined()) {
                MemorySegment a = upload.allocateFrom(ValueLayout.JAVA_FLOAT, expected);
                x = device.upload(new HostTensor(IreeElementType.FLOAT_32, new long[] {2, 3}, a));
            } // the host copy is gone: the device buffer is IREE's
            for (float k = 1; k <= 3; k++) {
                MemorySegment b = arena.allocateFrom(ValueLayout.JAVA_FLOAT, k, k, k, k, k, k);
                IreeModule.Outputs out =
                        module.call(
                                IreeModule.MAIN,
                                List.of(x),
                                List.of(
                                        new HostTensor(
                                                IreeElementType.FLOAT_32, new long[] {2, 3}, b)),
                                k == 3 ? 1 : 0);
                x.close();
                for (int i = 0; i < 6; i++) {
                    expected[i] = (expected[i] + k) * k;
                }
                if (k < 3) {
                    assertEquals(0, out.read().size());
                    assertEquals(2, out.kept().size());
                    x = out.kept().get(0);
                    assertArrayEquals(new long[] {2, 3}, x.shape());
                    assertEquals(24, x.byteSize());
                    assertEquals(42, out.kept().get(1).read(arena).data().get(JAVA_INT, 0));
                    out.kept().get(1).close();
                } else {
                    assertEquals(1, out.read().size());
                    assertEquals(1, out.kept().size());
                    assertArrayEquals(
                            expected, out.read().get(0).data().toArray(ValueLayout.JAVA_FLOAT));
                    assertEquals(42, out.kept().get(0).read(arena).data().get(JAVA_INT, 0));
                    out.kept().get(0).close();
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"local-sync", "local-task"})
    void keepsAnUploadReturnedAsIs(String driver) {
        IreeConfig config = config();
        IreeRuntimeLibrary lib = IreeRuntimeLibrary.open(config.runtimeLibrary().get());
        assumeTrue(lib.supportsResidentOutputs(), "runtime library predates shim ABI 3");
        float[] values = {1, 2, 3, 4, 5, 6};
        try (IreeDevice device = IreeDevice.create(lib, driver);
                IreeModule module = device.load(compile(config, PASS_THROUGH));
                Arena arena = Arena.ofConfined()) {
            DeviceTensor in;
            try (Arena upload = Arena.ofConfined()) {
                MemorySegment a = upload.allocateFrom(ValueLayout.JAVA_FLOAT, values);
                in = device.upload(new HostTensor(IreeElementType.FLOAT_32, new long[] {2, 3}, a));
                a.fill((byte) 0); // the upload copied: this must not show through
            }
            IreeModule.Outputs out = module.call(IreeModule.MAIN, List.of(in), List.of(), 0);
            in.close();
            try (DeviceTensor kept = out.kept().get(0)) {
                assertArrayEquals(values, kept.read(arena).data().toArray(ValueLayout.JAVA_FLOAT));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"local-sync", "local-task"})
    void callsReleaseWhatTheyAllocate(String driver) {
        IreeConfig config = config();
        IreeRuntimeLibrary lib = IreeRuntimeLibrary.open(config.runtimeLibrary().get());
        assumeTrue(lib.supportsStatistics(), "runtime library predates shim ABI 3");
        byte[] vmfb =
                new IreeCompiler(
                                com.qxotic.jota.runtime.iree.compiler.IreeCompilerLibrary.open(
                                        config.compilerLibrary().get()),
                                config.compilerFlags(),
                                Optional.empty())
                        .compileText(ADD_MUL)
                        .vmfb();
        try (IreeDevice device = IreeDevice.create(lib, driver);
                IreeModule module = device.load(vmfb);
                Arena arena = Arena.ofConfined()) {
            MemorySegment a = arena.allocateFrom(ValueLayout.JAVA_FLOAT, 1, 2, 3, 4, 5, 6);
            HostTensor t = new HostTensor(IreeElementType.FLOAT_32, new long[] {2, 3}, a);
            module.call(IreeModule.MAIN, List.of(t, t));
            IreeDevice.Statistics first = device.statistics();
            for (int i = 0; i < 50; i++) {
                module.call(IreeModule.MAIN, List.of(t, t));
            }
            IreeDevice.Statistics last = device.statistics();
            assertTrue(
                    last.hostAllocated() + last.deviceAllocated()
                            > first.hostAllocated() + first.deviceAllocated(),
                    last.toString());
            assertEquals(first.live(), last.live(), last.toString());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"local-sync"})
    void reportsRuntimeErrors(String driver) {
        IreeConfig config = config();
        IreeRuntimeLibrary lib = IreeRuntimeLibrary.open(config.runtimeLibrary().get());
        assertThrows(IreeRuntimeException.class, () -> IreeDevice.create(lib, "no-such-driver"));
        try (IreeDevice device = IreeDevice.create(lib, driver)) {
            var e =
                    assertThrows(
                            IreeRuntimeException.class,
                            () -> device.load(new byte[] {1, 2, 3, 4, 5, 6, 7, 8}));
            assertEquals(true, e.getMessage().contains("IREE module load"), e.getMessage());
        }
    }
}
