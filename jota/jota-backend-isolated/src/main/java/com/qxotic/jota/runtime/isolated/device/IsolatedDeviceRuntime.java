package com.qxotic.jota.runtime.isolated.device;

import com.qxotic.jota.Device;
import com.qxotic.jota.memory.MemoryDomain;
import com.qxotic.jota.runtime.ComputeEngine;
import com.qxotic.jota.runtime.DeviceRuntime;
import com.qxotic.jota.runtime.KernelService;
import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import java.lang.foreign.MemorySegment;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/**
 * An {@code isolated} device: host memory in this JVM (results and uploaded inputs mirrored in the
 * child), graphs executed in a supervised child JVM. Whole graphs only, so there is no {@link
 * KernelService}.
 */
public final class IsolatedDeviceRuntime implements DeviceRuntime {

    private final IsolatedMemoryDomain memoryDomain;
    private final IsolatedComputeEngine computeEngine;
    private final IsolatedSupervisor supervisor;
    private final Map<String, String> properties;

    IsolatedDeviceRuntime(
            Device device,
            IsolatedSupervisor supervisor,
            Map<String, String> properties,
            long inlineLimit,
            boolean resident) {
        this.memoryDomain =
                new IsolatedMemoryDomain(
                        device, new ChildBuffers(supervisor, inlineLimit, resident));
        this.supervisor = supervisor;
        this.computeEngine = new IsolatedComputeEngine(memoryDomain);
        this.properties = Map.copyOf(properties);
    }

    /** The supervisor of the child JVM: its pid, restarts, last crash. */
    public IsolatedSupervisor supervisor() {
        return supervisor;
    }

    /** Stops the child and deletes the shared memory files (run by a shutdown hook). */
    void close() {
        supervisor.close();
        memoryDomain.buffers().close();
    }

    @Override
    public Device device() {
        return memoryDomain.device();
    }

    @Override
    public MemoryDomain<MemorySegment> memoryDomain() {
        return memoryDomain;
    }

    @Override
    public ComputeEngine computeEngine() {
        return computeEngine;
    }

    @Override
    public Optional<KernelService> kernelService() {
        return Optional.empty();
    }

    @Override
    public Map<String, String> properties() {
        return properties;
    }

    @Override
    public Set<String> capabilities() {
        return IsolatedRuntimeProvider.CAPABILITIES;
    }

    @Override
    public String toString() {
        return "DeviceRuntime{device="
                + device()
                + ", target="
                + properties.get("isolated.target")
                + "}";
    }
}
