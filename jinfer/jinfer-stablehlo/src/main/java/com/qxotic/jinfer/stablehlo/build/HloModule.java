package com.qxotic.jinfer.stablehlo.build;

import com.qxotic.jota.stablehlo.attr.NamedAttribute;
import com.qxotic.jota.stablehlo.attr.StringAttr;
import com.qxotic.jota.stablehlo.ir.Block;
import com.qxotic.jota.stablehlo.ir.Operation;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.Region;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A {@code builtin.module} under construction: a list of {@code func.func}, in creation order.
 *
 * <pre>{@code
 * HloModule m = new HloModule("qwen35");
 * HloFunction f = m.function("decode");
 * Value x = f.arg("x", TensorType.of(FloatType.F32, 4));
 * f.returns(f.body().exp(x));
 * Program p = m.build();
 * }</pre>
 */
public final class HloModule {

    private final String name;
    private final Map<String, HloFunction> functions = new LinkedHashMap<>();

    /** An anonymous module. */
    public HloModule() {
        this(null);
    }

    /** A module named {@code @name}, or anonymous when {@code name} is null. */
    public HloModule(String name) {
        this.name = name;
    }

    /** A new public function. */
    public HloFunction function(String name) {
        return add(new HloFunction(this, name, null));
    }

    /** A new private function (callable with {@link HloBuilder#call}). */
    public HloFunction privateFunction(String name) {
        return add(new HloFunction(this, name, "private"));
    }

    private HloFunction add(HloFunction f) {
        if (functions.putIfAbsent(f.name(), f) != null) {
            throw new IllegalArgumentException("function @" + f.name() + " already defined");
        }
        return f;
    }

    /** The function named {@code name}. */
    public HloFunction get(String name) {
        HloFunction f = functions.get(name);
        if (f == null) {
            throw new IllegalArgumentException("no function @" + name);
        }
        return f;
    }

    /** The module; every function must have {@link HloFunction#returns returned}. */
    public Program build() {
        Block body = new Block();
        for (HloFunction f : functions.values()) {
            body.addOperation(f.operation());
        }
        List<NamedAttribute> props = new ArrayList<>();
        if (name != null) {
            props.add(new NamedAttribute("sym_name", new StringAttr(name)));
        }
        return new Program(
                Operation.create(
                        "builtin.module",
                        List.of(),
                        List.of(),
                        props,
                        List.of(),
                        List.of(Region.of(body))));
    }
}
