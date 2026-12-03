package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import java.lang.foreign.MemorySegment;

/**
 * Checkpoints of an {@link HloRunner}'s active sequence in the byte layout of the Java model's own
 * {@code CheckpointCodec}, so a checkpoint moves either way between the Java model and a backend,
 * and {@code HloLanguageModel} can offer a codec to the prompt cache.
 *
 * <p>Implementations: {@link KvCheckpoints} (KV rows, then whole state slots) and {@code
 * Qwen35HloCheckpoints}.
 */
public interface StateCheckpoints {

    /** Bytes of a checkpoint spanning {@code positions} in {@code runner}'s program. */
    long byteSize(HloRunner runner, int positions);

    /** Captures {@code [from, to)} from {@code runner}, positioned at {@code to}. */
    void capture(HloRunner runner, int from, int to, MemorySegment blob);

    /**
     * Restores {@code [from, to)} into {@code runner} without moving it: pair with {@link
     * HloRunner#resumeAt}.
     */
    void restore(HloRunner runner, int from, int to, MemorySegment blob);
}
