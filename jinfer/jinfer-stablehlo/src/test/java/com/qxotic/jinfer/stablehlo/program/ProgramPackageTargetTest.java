package com.qxotic.jinfer.stablehlo.program;

import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.portable.PortableArtifact;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
import com.qxotic.jota.stablehlo.text.MlirParser;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import org.junit.jupiter.api.Test;

/** {@link ProgramPackage#target}: the oldest StableHLO version whose VHLO holds the program. */
class ProgramPackageTargetTest {

    private static Program parse(String body, String type) {
        return MlirParser.parse(
                "module @m {\n  func.func public @main(%a: "
                        + type
                        + ", %b: "
                        + type
                        + ", %c: "
                        + type
                        + ") -> "
                        + type
                        + " {\n"
                        + body
                        + "\n  }\n}\n");
    }

    @Test
    void oldOperationsGoToTheOldestTarget() {
        // exponential / tanh have a v2 since 1.9 / 1.10 (result_accuracy): the default downgrades
        Program p =
                parse(
                        """
                        %0 = stablehlo.exponential %a : tensor<4xf32>
                        %1 = stablehlo.tanh %0 : tensor<4xf32>
                        %2 = stablehlo.add %1, %b : tensor<4xf32>
                        return %2 : tensor<4xf32>\
                        """,
                        "tensor<4xf32>");
        assertEquals(ProgramPackage.OLDEST_TARGET, ProgramPackage.target(p));
        roundTrips(p, ProgramPackage.OLDEST_TARGET);
    }

    @Test
    void aNewerOperationRaisesTheTarget() {
        Program p =
                parse(
                        """
                        %0 = stablehlo.fma %a, %b, %c : tensor<4xf32>
                        return %0 : tensor<4xf32>\
                        """,
                        "tensor<4xf32>");
        assertEquals(new StableHloVersion(1, 24, 0), ProgramPackage.target(p));
        roundTrips(p, new StableHloVersion(1, 24, 0));
    }

    @Test
    void aNewerElementTypeKeepsTheCurrentVersion() {
        Program p =
                parse(
                        """
                        return %a : tensor<4xf4E2M1FN>\
                        """,
                        "tensor<4xf4E2M1FN>");
        assertEquals(StableHloVersion.CURRENT, ProgramPackage.target(p));
    }

    private static void roundTrips(Program p, StableHloVersion target) {
        byte[] artifact = PortableArtifact.serialize(p, target);
        assertEquals(
                MlirPrinter.print(p), MlirPrinter.print(PortableArtifact.deserialize(artifact)));
    }
}
