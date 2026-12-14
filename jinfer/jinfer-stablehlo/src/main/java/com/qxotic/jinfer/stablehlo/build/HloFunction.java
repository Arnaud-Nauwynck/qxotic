package com.qxotic.jinfer.stablehlo.build;

import com.qxotic.jota.stablehlo.attr.ArrayAttr;
import com.qxotic.jota.stablehlo.attr.Attribute;
import com.qxotic.jota.stablehlo.attr.DictionaryAttr;
import com.qxotic.jota.stablehlo.attr.IntegerAttr;
import com.qxotic.jota.stablehlo.attr.NamedAttribute;
import com.qxotic.jota.stablehlo.attr.StringAttr;
import com.qxotic.jota.stablehlo.attr.TypeAttr;
import com.qxotic.jota.stablehlo.ir.Block;
import com.qxotic.jota.stablehlo.ir.Operation;
import com.qxotic.jota.stablehlo.ir.Region;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FunctionType;
import com.qxotic.jota.stablehlo.type.Type;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * A {@code func.func} under construction: arguments are added with {@link #arg}, operations through
 * {@link #body()}, and {@link #returns} closes it.
 */
public final class HloFunction {

    private final HloModule module;
    private final String name;
    private final String visibility;
    private final Block block = new Block();
    private final HloBuilder body;
    private final List<List<NamedAttribute>> argAttrs = new ArrayList<>();
    private final List<String> argNames = new ArrayList<>();
    private Operation operation;
    private FunctionType type;

    HloFunction(HloModule module, String name, String visibility) {
        this.module = module;
        this.name = Objects.requireNonNull(name, "name");
        this.visibility = visibility;
        this.body = new HloBuilder(block);
    }

    public String name() {
        return name;
    }

    public HloModule module() {
        return module;
    }

    /** A new argument; {@code name} is a hint for the printer and the manifest. */
    public Value arg(String name, Type type) {
        return arg(name, type, List.of());
    }

    /** A new argument with argument attributes (e.g. {@link #aliasOutput}). */
    public Value arg(String name, Type type, List<NamedAttribute> attributes) {
        requireOpen();
        argNames.add(name);
        argAttrs.add(List.copyOf(attributes));
        return block.addArgument(type, sanitize(name));
    }

    /**
     * {@code tf.aliasing_output = index}: the argument's buffer may be reused for result {@code
     * index} (in-place state updates, honoured by XLA when the caller donates the buffer).
     */
    public static NamedAttribute aliasOutput(int resultIndex) {
        return new NamedAttribute("tf.aliasing_output", IntegerAttr.i32(resultIndex));
    }

    /** Argument names, in order. */
    public List<String> argNames() {
        return List.copyOf(argNames);
    }

    /** The builder of the function body. */
    public HloBuilder body() {
        requireOpen();
        return body;
    }

    /** Closes the function with {@code func.return results}. */
    public void returns(Value... results) {
        returns(Arrays.asList(results));
    }

    /** Closes the function with {@code func.return results}. */
    public void returns(List<Value> results) {
        requireOpen();
        block.addOperation(
                Operation.create(
                        "func.return",
                        List.copyOf(results),
                        List.of(),
                        List.of(),
                        List.of(),
                        List.of()));
        type =
                new FunctionType(
                        block.arguments().stream().map(Value::type).toList(),
                        results.stream().map(Value::type).toList());
        List<NamedAttribute> props = new ArrayList<>();
        props.add(new NamedAttribute("sym_name", new StringAttr(name)));
        props.add(new NamedAttribute("function_type", new TypeAttr(type)));
        if (argAttrs.stream().anyMatch(a -> !a.isEmpty())) {
            List<Attribute> dicts = new ArrayList<>();
            for (List<NamedAttribute> a : argAttrs) {
                dicts.add(a.isEmpty() ? DictionaryAttr.EMPTY : new DictionaryAttr(a));
            }
            props.add(new NamedAttribute("arg_attrs", new ArrayAttr(dicts)));
        }
        if (visibility != null) {
            props.add(new NamedAttribute("sym_visibility", new StringAttr(visibility)));
        }
        operation =
                Operation.create(
                        "func.func",
                        List.of(),
                        List.of(),
                        props,
                        List.of(),
                        List.of(Region.of(block)));
    }

    /** The signature, once {@link #returns returned}. */
    public FunctionType type() {
        if (type == null) {
            throw new IllegalStateException("function @" + name + " has not returned yet");
        }
        return type;
    }

    Operation operation() {
        if (operation == null) {
            throw new IllegalStateException("function @" + name + " has not returned yet");
        }
        return operation;
    }

    private void requireOpen() {
        if (operation != null) {
            throw new IllegalStateException("function @" + name + " has already returned");
        }
    }

    /** MLIR value names: letters, digits, '_' and '.' are kept, anything else becomes '_'. */
    private static String sanitize(String name) {
        if (name == null) {
            return null;
        }
        StringBuilder sb = new StringBuilder(name.length());
        for (char c : name.toCharArray()) {
            sb.append(Character.isLetterOrDigit(c) || c == '_' ? c : '_');
        }
        return sb.toString();
    }
}
