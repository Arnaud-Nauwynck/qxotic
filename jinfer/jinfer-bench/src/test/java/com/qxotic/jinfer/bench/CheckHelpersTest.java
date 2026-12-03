package com.qxotic.jinfer.bench;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class CheckHelpersTest {

    @Test
    void topKIsLargestFirstWithTiesToTheLowerIndex() {
        float[] logits = {0.5f, 3f, -1f, 3f, 2f, 7f};
        assertArrayEquals(new int[] {5, 1, 3}, JinferBench.topK(logits, 3));
        assertArrayEquals(new int[] {5, 1, 3, 4, 0, 2}, JinferBench.topK(logits, 10));
    }

    @Test
    void maxAbsDiffIsElementwise() {
        assertEquals(
                0.25,
                JinferBench.maxAbsDiff(new float[] {1f, 2f, 3f}, new float[] {1f, 2.25f, 3f}));
    }
}
