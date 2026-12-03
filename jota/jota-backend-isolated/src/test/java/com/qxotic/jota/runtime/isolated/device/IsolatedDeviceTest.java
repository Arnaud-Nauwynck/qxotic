package com.qxotic.jota.runtime.isolated.device;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Device;
import com.qxotic.jota.DeviceType;
import com.qxotic.jota.Environment;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.isolated.IsolatedCrashException;
import com.qxotic.jota.runtime.isolated.IsolatedJvm;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.tir.TirConversion;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.TensorType;
import com.qxotic.jota.tensor.Tensor;
import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/** The {@code isolated} device through jota's runtime registry, with {@code panama} as target. */
@Timeout(value = 120, unit = TimeUnit.SECONDS)
class IsolatedDeviceTest {

    private static final Device ISOLATED = IsolatedRuntimeProvider.ISOLATED.deviceIndex(0);
    private static final Device PANAMA = DeviceType.PANAMA.deviceIndex(0);

    private static IsolatedDeviceRuntime runtime() {
        return (IsolatedDeviceRuntime) Environment.runtimeFor(ISOLATED);
    }

    private static IsolatedJvm child() {
        return runtime().supervisor().get();
    }

    @Test
    void isRegisteredButNeverTheDefault() {
        assertTrue(
                Environment.hasRuntimeFor(ISOLATED),
                () -> Environment.runtimeDiagnostics().toString());
        assertNotEquals(ISOLATED, Environment.current().defaultDevice());
        String target = IsolatedRuntimeProvider.target(0);
        assertEquals(
                target.contains(":") ? target : target + ":0",
                Wire.reader(child().invoke(DeviceService.NAME, "target", null)).string());
        assertNotEquals(ProcessHandle.current().pid(), child().pid());
    }

    @Test
    void runsTensorProgramsInTheChild() {
        Tensor x = Tensor.of(new float[] {-3f, -0.5f, 0f, 0.75f, 4f, 1.25f}, Shape.of(2, 3));
        Tensor w = Tensor.of(new float[] {0.5f, 1f, -1f, 2f, 1.5f, -0.5f}, Shape.of(3, 2));
        agree(List.of(x, w), t -> t.get(0).matmul(t.get(1)).tanh());
        agree(List.of(x), t -> t.get(0).gelu().add(t.get(0).silu()).multiply(Tensor.scalar(2f)));
        agree(List.of(x), t -> t.get(0).sum(DataType.FP32, 1).add(t.get(0).max(1)));
        agree(List.of(x.transpose(0, 1)), t -> t.get(0).exp());
        agree(List.of(x, w), t -> t.get(0).matmul(t.get(1)).matmul(t.get(0)).sqrt().abs());
    }

    @Test
    void largeTensorsGoThroughSharedMemory() {
        int n = 256 * 1024;
        float[] data = new float[n];
        for (int i = 0; i < n; i++) {
            data[i] = (i % 1000) / 100f;
        }
        long shm = IsolatedComputeEngine.SHARED_MEMORY_CALLS.get();
        agree(List.of(Tensor.of(data, Shape.of(256, 1024))), t -> t.get(0).sqrt().add(t.get(0)));
        assertTrue(IsolatedComputeEngine.SHARED_MEMORY_CALLS.get() > shm);
        // the next large call reuses a pooled file instead of creating one
        var pool = ((IsolatedComputeEngine) runtime().computeEngine()).sharedMemory();
        long created = pool.created();
        long reused = pool.reused();
        agree(List.of(Tensor.of(data, Shape.of(256, 1024))), t -> t.get(0).exp().add(t.get(0)));
        assertEquals(created, pool.created());
        assertTrue(pool.reused() > reused);
    }

    @Test
    void programsAreExportedAndSentOncePerChild() {
        Tensor x = Tensor.of(new float[] {1f, 2f, 3f, 4f}, Shape.of(2, 2));
        Function<List<Tensor>, Tensor> fn = t -> t.get(0).log().negate();
        agree(List.of(x), fn);
        long sent = IsolatedComputeEngine.PROGRAMS_SENT.get();
        long executions = IsolatedComputeEngine.EXECUTIONS.get();
        long exports = IsolatedComputeEngine.EXPORTS.get();
        agree(List.of(x), fn);
        assertTrue(IsolatedComputeEngine.EXECUTIONS.get() > executions);
        assertEquals(sent, IsolatedComputeEngine.PROGRAMS_SENT.get());
        // a graph seen before skips the StableHLO export (parent-side graph-key cache)
        assertEquals(exports, IsolatedComputeEngine.EXPORTS.get());
    }

    @Test
    void aCrashedChildFailsTheCallAndIsRestarted() {
        Tensor x = Tensor.of(new float[] {1f, 2f, 3f, 4f}, Shape.of(2, 2));
        Function<List<Tensor>, Tensor> fn = t -> t.get(0).exp().add(t.get(0));
        agree(List.of(x), fn);
        IsolatedJvm first = child();
        int crashes = runtime().supervisor().health().crashes();
        // a native crash of the target, as a SIGSEGV in a driver would do
        assertThrows(
                IsolatedCrashException.class,
                () -> first.invoke("system", "halt", Wire.writer().i32(134).toByteArray()));
        // the next execution runs in a new child, which gets the program again
        long sent = IsolatedComputeEngine.PROGRAMS_SENT.get();
        agree(List.of(x), fn);
        // a new child (restarted, or the warm spare with -Djota.isolated.warmSpare=true)
        assertEquals(crashes + 1, runtime().supervisor().health().crashes());
        assertNotEquals(first.pid(), child().pid());
        assertTrue(IsolatedComputeEngine.PROGRAMS_SENT.get() > sent);
    }

    @Test
    void eachTargetIsADeviceWithItsOwnChild() {
        String key = DeviceService.TARGET_PROPERTY;
        String saved = System.getProperty(key);
        System.setProperty(key, "panama, panama");
        IsolatedDeviceRuntime first = null;
        IsolatedDeviceRuntime second = null;
        try {
            IsolatedRuntimeProvider provider = new IsolatedRuntimeProvider();
            assertEquals(2, provider.deviceCount());
            assertEquals(2, provider.availableDevices().size());
            first =
                    (IsolatedDeviceRuntime)
                            provider.create(IsolatedRuntimeProvider.ISOLATED.deviceIndex(0));
            second =
                    (IsolatedDeviceRuntime)
                            provider.create(IsolatedRuntimeProvider.ISOLATED.deviceIndex(1));
            IsolatedJvm a = first.supervisor().get();
            IsolatedJvm b = second.supervisor().get();
            assertNotEquals(a.pid(), b.pid());
            for (IsolatedJvm jvm : List.of(a, b)) {
                assertEquals(
                        "panama:0",
                        Wire.reader(jvm.invoke(DeviceService.NAME, "target", null)).string());
            }
            assertThrows(
                    IllegalArgumentException.class,
                    () -> provider.create(IsolatedRuntimeProvider.ISOLATED.deviceIndex(2)));
        } finally {
            if (saved == null) {
                System.clearProperty(key);
            } else {
                System.setProperty(key, saved);
            }
            if (first != null) {
                first.close();
            }
            if (second != null) {
                second.close();
            }
        }
    }

    @Test
    void resultsStayInTheChildUntilRead() {
        assumeResident();
        Tensor x =
                onDevice(ISOLATED, List.of(Tensor.of(new float[] {1f, 2f, 3f, 4f})), t -> t.get(0));
        Tensor a = onDevice(ISOLATED, List.of(x), t -> t.get(0).exp());
        IsolatedMemory aMemory = (IsolatedMemory) a.materialize().memory();
        assertTrue(aMemory.isHostStale(), "a result is not copied back by its execution");
        assertTrue(((IsolatedMemory) x.materialize().memory()).hasChildMirror(), "x is kept");
        long fetches = ChildBuffers.FETCHES.get();
        long reuses = ChildBuffers.REUSES.get();
        Tensor b = onDevice(ISOLATED, List.of(a, x), t -> t.get(0).add(t.get(1)));
        // a and x went by handle, nothing was fetched
        assertTrue(ChildBuffers.REUSES.get() >= reuses + 2);
        assertEquals(fetches, ChildBuffers.FETCHES.get());
        assertArrayEquals(
                new float[] {
                    (float) Math.exp(1) + 1,
                    (float) Math.exp(2) + 2,
                    (float) Math.exp(3) + 3,
                    (float) Math.exp(4) + 4
                },
                floats(b),
                1e-4f);
        assertEquals(fetches + 1, ChildBuffers.FETCHES.get());
        assertTrue(aMemory.isHostStale(), "the intermediate result was never read");
        // a read keeps the mirror; a write through base() drops it
        floats(a);
        assertTrue(aMemory.hasChildMirror() && !aMemory.isHostStale());
        aMemory.base();
        assertTrue(!aMemory.hasChildMirror());
    }

    @Test
    void unreachableMemoriesReleaseTheirChildBuffers() throws InterruptedException {
        assumeResident();
        Tensor x = onDevice(ISOLATED, List.of(Tensor.of(new float[] {1f, 2f})), t -> t.get(0));
        for (int i = 0; i < 200; i++) {
            onDevice(ISOLATED, List.of(x), t -> t.get(0).add(Tensor.scalar(1f)));
        }
        int peak = childBuffers();
        assertTrue(peak >= 100, "results are kept by the child: " + peak);
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
        int now = peak;
        while (now > peak / 2 && System.nanoTime() < deadline) {
            System.gc();
            Thread.sleep(50);
            // releases travel with the next call
            floats(onDevice(ISOLATED, List.of(x), t -> t.get(0).negate()));
            now = childBuffers();
        }
        assertTrue(now <= peak / 2, "buffers still held by the child: " + now + " of " + peak);
    }

    @Test
    void aCrashLosesOnlyTheResultsNotReadYet() {
        assumeResident();
        Tensor x = onDevice(ISOLATED, List.of(Tensor.of(new float[] {1f, 4f})), t -> t.get(0));
        Tensor unread = onDevice(ISOLATED, List.of(x), t -> t.get(0).sqrt());
        Tensor read = onDevice(ISOLATED, List.of(x), t -> t.get(0).negate());
        assertArrayEquals(new float[] {-1f, -4f}, floats(read), 0f);
        IsolatedJvm first = child();
        assertThrows(
                IsolatedCrashException.class,
                () -> first.invoke("system", "halt", Wire.writer().i32(134).toByteArray()));
        IsolatedResultLostException lost =
                assertThrows(IsolatedResultLostException.class, () -> floats(unread));
        assertEquals(first.pid(), lost.childPid());
        // inputs and results read before the crash are uploaded again to the new child
        assertArrayEquals(
                new float[] {0f, 0f},
                floats(onDevice(ISOLATED, List.of(x, read), t -> t.get(0).add(t.get(1)))),
                0f);
        assertNotEquals(first.pid(), child().pid());
    }

    /** Phase B tests are skipped with {@code -Djota.isolated.resident=false}. */
    private static void assumeResident() {
        assumeTrue(((IsolatedMemoryDomain) runtime().memoryDomain()).buffers().resident());
    }

    private static int childBuffers() {
        return Wire.reader(child().invoke(DeviceService.NAME, "buffers", null)).i32();
    }

    /** Runs {@code fn} on panama and on the isolated device with the same inputs, and compares. */
    private static void agree(List<Tensor> inputs, Function<List<Tensor>, Tensor> fn) {
        float[] expected = floats(onDevice(PANAMA, inputs, fn));
        Tensor isolated = onDevice(ISOLATED, inputs, fn);
        assertEquals(ISOLATED, isolated.device());
        float[] actual = floats(isolated);
        assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            if (Float.isNaN(expected[i])) {
                assertTrue(Float.isNaN(actual[i]), "element " + i);
                continue;
            }
            assertEquals(
                    expected[i],
                    actual[i],
                    1e-5f * Math.max(1f, Math.abs(expected[i])),
                    "element " + i);
        }
    }

    private static Tensor onDevice(
            Device device, List<Tensor> inputs, Function<List<Tensor>, Tensor> fn) {
        return Environment.with(
                Environment.withDefaultDevice(device),
                () -> {
                    List<Tensor> moved = inputs.stream().map(t -> t.to(device)).toList();
                    Tensor result = fn.apply(moved);
                    result.materialize();
                    return result;
                });
    }

    @SuppressWarnings("unchecked")
    private static float[] floats(Tensor t) {
        Tensor host = t.to(PANAMA);
        DenseElementsAttr d =
                TirConversion.toDense(
                        (MemoryView<MemorySegment>) host.materialize(),
                        TensorType.of(FloatType.F32, host.shape().flattenModes().toArray()));
        float[] out = new float[(int) d.numElements()];
        for (int i = 0; i < out.length; i++) {
            out[i] = (float) d.getDouble(i);
        }
        return out;
    }
}
