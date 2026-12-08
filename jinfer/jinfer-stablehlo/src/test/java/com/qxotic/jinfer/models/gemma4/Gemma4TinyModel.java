package com.qxotic.jinfer.models.gemma4;

import com.qxotic.jinfer.stablehlo.models.gemma4.Gemma4HloExporter;
import java.lang.foreign.Arena;

/**
 * {@link Gemma4HloParityTest}'s dense model, for tests outside this package: no tokenizer, no media
 * towers.
 */
public final class Gemma4TinyModel {

    private Gemma4TinyModel() {}

    public static Gemma4 dense(Arena arena) {
        return Gemma4HloParityTest.fixture(
                        Gemma4HloParityTest.config(false),
                        false,
                        false,
                        new Gemma4HloExporter.Options(40, 8, 1),
                        arena)
                .model();
    }
}
