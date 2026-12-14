"""Runs a jinfer StableHLO package (program/ProgramPackage) on XLA or IREE, without jinfer.

    ../../jota/jota-stablehlo/tools/jax-python.sh run_package.py PACKAGE MODEL.gguf --feed 9707,11 --feed 13 --generate 8
    tools/iree-python.sh run_package.py PACKAGE MODEL.gguf --backend iree --feed 9707,11 --generate 8

A package comes from tools/export.sh (serve.HloExportTool, README "Exporting a model to StableHLO
files") or from the provider's cache (~/.cache/jinfer/stablehlo-packages/<key>).

Reads only the package (manifest.json + program.vhlo.bc, or program.mlir) and the GGUF's tensors:
  * weight slots are GGUF tensors by name (else weightFallbacks[name]); an i8 slot receives the
    tensor's GGUF bytes unchanged (raw block formats, decoded in the program), a float slot the
    tensor converted from F32 / F16 / BF16 (other GGUF types need a package exported with raw
    weights, jinfer.hlo.weights=raw); a slot named "mtp:NAME" is tensor NAME of the draft sidecar
    (--mtp MTP.gguf, Qwen4's draft block, whose token_embd / output collide with the model's),
    "blk.*" slots the sidecar does not hold come from the model, and the others the other way;
  * state slots start at zero, each entry returns (logits, state'...);
  * a batch of tokens is split over the entry functions as HloRunner.forward does: per step the entry
    reading the most tokens (a padded prefill_T up to T, padding token 0), the smallest among those,
    never crossing contextCapacity.

Backends:
  * xla (default): jaxlib's PJRT CPU, one entry compiled per first use; needs jax/jaxlib (the
    pinned venv of jota-stablehlo/tools/jax-python.sh);
  * iree: iree-base-compiler + iree-base-runtime (tools/iree-python.sh), the whole program.mlir
    compiled once for llvm-cpu with the Java backend's flags and kept in <package>/iree/<key>.vmfb
    under IreeHloRunner's key, so the Java IREE backend and this tool share the module.

Prints the argmax of each batch's logits; --logits FILE appends each batch's last-row logits
(f32, little endian), --generate N continues greedily, --text decodes ids with the GGUF's
vocabulary (byte-level BPE or SentencePiece pieces, approximate: no special-token handling).
Needs numpy and ml_dtypes, plus the chosen backend's packages.
"""

import argparse
import hashlib
import json
import mmap
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

import ml_dtypes
import numpy as np

DTYPES = {
    "f32": np.float32,
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "f64": np.float64,
    "i1": np.bool_,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "ui8": np.uint8,
    "ui32": np.uint32,
}

# GGML type id -> numpy dtype, for the plain float tensors converted on the host
GGML_FLOAT = {0: np.float32, 1: np.float16, 30: ml_dtypes.bfloat16}


def tensor_type(mlir):
    """'tensor<4x8xf16>' -> ((4, 8), numpy dtype)."""
    if not (mlir.startswith("tensor<") and mlir.endswith(">")):
        raise ValueError("not a tensor type: " + mlir)
    parts = mlir[len("tensor<"):-1].split("x")
    return tuple(int(d) for d in parts[:-1]), DTYPES[parts[-1]]


class Gguf:
    """The tensors (name -> (ggml type, dims outermost first, absolute offset)) and metadata."""

    _SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                10: "<Q", 11: "<q", 12: "<d"}

    def __init__(self, path):
        self.file = open(path, "rb")
        self.data = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        if self.data[:4] != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        self.pos = 4
        version, n_tensors, n_kv = self._read("<I"), self._read("<Q"), self._read("<Q")
        if version < 2:
            raise ValueError(f"{path}: GGUF version {version}")
        self.metadata = {}
        for _ in range(n_kv):
            key = self._string()
            self.metadata[key] = self._value(self._read("<I"))
        infos = []
        for _ in range(n_tensors):
            name = self._string()
            dims = [self._read("<Q") for _ in range(self._read("<I"))]
            infos.append((name, self._read("<I"), tuple(reversed(dims)), self._read("<Q")))
        align = int(self.metadata.get("general.alignment", 32))
        base = (self.pos + align - 1) // align * align
        self.tensors = {n: (t, d, base + o) for n, t, d, o in infos}
        # a tensor's bytes end at the next tensor's start (or the file's end): bounds raw reads
        starts = sorted(base + o for _, _, _, o in infos) + [len(self.data)]
        self._end = {s: e for s, e in zip(starts, starts[1:])}

    def _read(self, fmt):
        (v,) = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return v

    def _string(self):
        n = self._read("<Q")
        s = bytes(self.data[self.pos:self.pos + n]).decode("utf-8", errors="replace")
        self.pos += n
        return s

    def _value(self, t):
        if t == 8:
            return self._string()
        if t == 9:
            et, n = self._read("<I"), self._read("<Q")
            return [self._value(et) for _ in range(n)]
        return self._read(self._SCALARS[t])

    def raw(self, name, nbytes):
        """The first nbytes of tensor name's data, as uint8 (no copy)."""
        _, _, at = self.tensors[name]
        if at + nbytes > self._end[at]:
            raise ValueError(f"{name}: {nbytes} bytes go past the tensor's data")
        return np.frombuffer(self.data, np.uint8, nbytes, at)

    def floats(self, name):
        """Tensor name as float32, from an F32 / F16 / BF16 tensor."""
        ggml, dims, _ = self.tensors[name]
        if ggml not in GGML_FLOAT:
            raise ValueError(
                f"{name}: GGML type {ggml} is decoded by jinfer on the host; "
                "export the package with raw weights (jinfer.hlo.weights=raw)")
        dt = np.dtype(GGML_FLOAT[ggml])
        n = int(np.prod(dims, dtype=np.int64))
        return self.raw(name, n * dt.itemsize).view(dt).reshape(dims).astype(np.float32)


class XlaBackend:
    """jaxlib's PJRT CPU client: each entry compiled on first use (as @main)."""

    name = "xla"

    def __init__(self, directory, manifest, device="cpu"):
        import jax
        from jax._src import xla_bridge as xb

        self.jax = jax
        self.dir = directory
        self.manifest = manifest
        self.client = xb.get_backend(device)
        self.device = self.client.devices()[0]
        self.program_source = self._program()
        self.compile_seconds = 0.0
        self._compiled = {}

    def _program(self):
        """The program as MLIR text: the portable artifact when this jaxlib reads its version,
        else program.mlir (the same program, printed by jinfer)."""
        from jax._src.interpreters import mlir as jmlir
        from jax.extend import mlir as jm
        from jaxlib.mlir.dialects import stablehlo

        have = tuple(int(x) for x in stablehlo.get_current_version().split("."))
        want = tuple(int(x) for x in self.manifest.get("stablehlo", "0.0.0").split("."))
        self.source = "program.vhlo.bc"
        if want <= have:
            with jmlir.make_ir_context() as ctx:
                artifact = (self.dir / "program.vhlo.bc").read_bytes()
                return str(jm.deserialize_portable_artifact(artifact, ctx))
        self.source = (f"program.mlir (artifact targets StableHLO {'.'.join(map(str, want))}, "
                       f"this jaxlib reads up to {stablehlo.get_current_version()})")
        return (self.dir / "program.mlir").read_text()

    def put(self, array):
        return self.jax.device_put(array, self.device)

    def call(self, function, args):
        exe = self._compiled.get(function)
        if exe is None:
            from jax._src.interpreters import mlir as jmlir
            from jax._src.lib import xla_client as xc
            from jax._src.lib.mlir import ir

            with jmlir.make_ir_context():
                module = ir.Module.parse(self.program_source)
                # one entry: `function` renamed @main (what PJRT compiles), other public ones dropped
                for op in list(module.body.operations):
                    if op.operation.name != "func.func":
                        continue
                    attrs = op.operation.attributes
                    name = ir.StringAttr(attrs["sym_name"]).value
                    private = ("sym_visibility" in attrs
                               and ir.StringAttr(attrs["sym_visibility"]).value == "private")
                    if name == function:
                        attrs["sym_name"] = ir.StringAttr.get("main")
                    elif not private:
                        op.operation.erase()
                t0 = time.perf_counter()
                exe = self.client.compile_and_load(
                    str(module), [self.device], xc.CompileOptions())
                self.compile_seconds += time.perf_counter() - t0
            self._compiled[function] = exe
        return exe.execute(args)

    @staticmethod
    def host(value):
        return np.asarray(value)


class IreeBackend:
    """IREE: the whole program (every entry) compiled once into one .vmfb, then called by name.

    Compiled through the compiler's C API with the flags of the Java backend's defaults
    (IreeConfig.compilerFlags: llvm-cpu for the host CPU), cached as <package>/iree/<key>.vmfb with
    IreeHloRunner's key, SHA-256(revision, 0 flag..., 1, program text): a module the Java backend
    compiled with the same compiler is read, not compiled again, and the other way round.
    """

    name = "iree"

    def __init__(self, directory, manifest, driver="local-task", target_cpu="host",
                 extra_flags=(), cache=True):
        import iree.runtime as rt

        self.rt = rt
        self.dir = directory
        text = (directory / "program.mlir").read_bytes()
        m = re.search(rb"^module @([\w.$-]+)", text, re.MULTILINE)
        self.module_name = m.group(1).decode() if m else "module"
        self.compile_seconds = 0.0
        self.vmfb = self._vmfb(text, target_cpu, list(extra_flags), cache)
        self.config = rt.Config(driver)
        self.context = rt.SystemContext(config=self.config)
        self.context.add_vm_module(rt.VmModule.copy_buffer(self.context.instance, self.vmfb))
        self.module = self.context.modules[self.module_name]
        self.device = self.config.device

    @staticmethod
    def flags(target_cpu="host", extra=()):
        """IreeConfig.compilerFlags() for the local llvm-cpu target."""
        return ["--iree-hal-target-device=local",
                "--iree-hal-local-target-device-backends=llvm-cpu",
                f"--iree-llvmcpu-target-cpu={target_cpu}",
                "--iree-llvmcpu-link-embedded=false",
                "--iree-input-demote-f64-to-f32=false",
                "--iree-input-demote-i64-to-i32=false",
                *extra]

    @staticmethod
    def revision():
        """ireeCompilerGetRevision(), as the Java backend reads it."""
        import ctypes

        from iree.compiler.api import ctypes_dl

        f = ctypes_dl._dylib.ireeCompilerGetRevision
        f.restype, f.argtypes = ctypes.c_char_p, []
        return (f() or b"").decode()

    def _vmfb(self, text, target_cpu, extra, cache):
        flags = self.flags(target_cpu, extra)
        from iree.compiler.api import Invocation, Output, Session, Source  # noqa: F401

        md = hashlib.sha256(self.revision().encode())
        for f in flags:
            md.update(b"\0" + f.encode())
        md.update(b"\1" + text)
        file = self.dir / "iree" / (md.hexdigest() + ".vmfb")
        if cache and file.is_file():
            self.source = f"program.mlir, module iree/{file.name} (cached)"
            return file.read_bytes()
        t0 = time.perf_counter()
        session = Session()
        session.set_flags(*flags)
        inv = session.invocation()
        inv.enable_console_diagnostics()
        source = Source.wrap_buffer(session, text + b"\0")
        if not inv.parse_source(source) or not inv.execute():
            raise RuntimeError("IREE failed to compile program.mlir (diagnostics above)")
        out = Output.open_membuffer()
        inv.output_vm_bytecode(out)
        vmfb = bytes(out.map_memory())
        self.compile_seconds += time.perf_counter() - t0
        self.source = f"program.mlir, compiled in {self.compile_seconds:.1f} s"
        if cache:  # written whole then renamed, as the Java backend does
            file.parent.mkdir(exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix="module", suffix=".tmp", dir=file.parent)
            try:
                with os.fdopen(fd, "wb") as w:
                    w.write(vmfb)
                os.replace(tmp, file)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            self.source += f", cached as iree/{file.name}"
        return vmfb

    def put(self, array):
        # np.asarray, not ascontiguousarray: that one makes a 0-d scalar (pos, count) 1-d
        return self.rt.asdevicearray(self.device, np.asarray(array, order="C"))

    def call(self, function, args):
        out = self.module[function](*args)
        return list(out) if isinstance(out, (tuple, list)) else [out]

    @staticmethod
    def host(value):
        return value.to_host() if hasattr(value, "to_host") else np.asarray(value)


class Package:
    """A package directory and a GGUF on one backend; state carried between calls."""

    def __init__(self, directory, gguf_path, backend="xla", min_rows=1, mtp_path=None,
                 **backend_options):
        self.dir = Path(directory)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        if self.manifest["format"] != 1:
            raise ValueError(f"{directory}: package format {self.manifest['format']}")
        if backend == "xla":
            self.backend = XlaBackend(self.dir, self.manifest, **backend_options)
        elif backend == "iree":
            self.backend = IreeBackend(self.dir, self.manifest, **backend_options)
        else:
            raise ValueError(f"backend {backend}: xla or iree")
        self.source = self.backend.source
        self.capacity = self.manifest["contextCapacity"]
        # min_rows > 1 skips the smaller entries: one token then goes through a padded bucket
        # (IREE llvm-cpu: the 16-row entry reads one token 2.4x faster than the 1-row decode)
        # forward entries only: "score" (logits of every row) and "draft" entries (speculative
        # decoding) return other results; manifests without "kind" have forward entries only
        self.entries = [e for e in self.manifest["entryPoints"]
                        if e.get("kind", "forward") == "forward" and e["rows"] >= min_rows]
        if not self.entries:
            raise ValueError(f"no entry of {min_rows} rows or more")

        gguf = Gguf(gguf_path)
        self.gguf = gguf
        sidecar = Gguf(mtp_path) if mtp_path else None
        fallbacks = self.manifest.get("weightFallbacks", {})
        self.weights = []

        def source(name):
            """(the GGUF holding slot name's tensor, the tensor's name there) or None."""
            if name.startswith("mtp:"):
                if sidecar is None:
                    raise ValueError(f"weight {name}: the package reads the draft sidecar (--mtp)")
                return (sidecar, name[4:]) if name[4:] in sidecar.tensors else None
            if name in gguf.tensors:
                return gguf, name
            if sidecar is not None and name.startswith("blk.") and name in sidecar.tensors:
                return sidecar, name
            return None

        for slot in self.manifest["weights"]:
            name = slot["name"]
            found = source(name) or (source(fallbacks[name]) if name in fallbacks else None)
            if found is None:
                raise ValueError(f"no tensor for weight {name}")
            file, tensor = found
            shape, dt = tensor_type(slot["type"])
            if dt == np.int8:
                v = file.raw(tensor, int(np.prod(shape, dtype=np.int64))).view(np.int8)
                v = v.reshape(shape)
            else:
                v = file.floats(tensor)
                if v.size != int(np.prod(shape, dtype=np.int64)):
                    raise ValueError(f"{name}: {v.shape} for {slot['type']}")
                v = v.reshape(shape).astype(dt)
            self.weights.append(self.backend.put(v))
        self.reset()

    @property
    def compile_seconds(self):
        return self.backend.compile_seconds

    def reset(self):
        """Zero state at position 0."""
        self.state = []
        for slot in self.manifest["state"]:
            shape, dt = tensor_type(slot["type"])
            self.state.append(self.backend.put(np.zeros(shape, dt)))
        self.position = 0

    def forward(self, tokens):
        """Reads tokens at the current position; returns the last one's logits (vocab,)."""
        if len(tokens) == 0:
            raise ValueError("no tokens")
        logits, done = None, 0
        while done < len(tokens):
            remaining = len(tokens) - done
            best, take = None, 0
            for e in self.entries:
                if self.position + e["rows"] > self.capacity:
                    continue
                n = min(remaining, e["rows"]) if e["padded"] else e["rows"]
                if n > remaining:
                    continue
                if n > take or (n == take and e["rows"] < best["rows"]):
                    best, take = e, n
            if best is None:
                raise ValueError(f"no entry reads {remaining} more tokens at position "
                                 f"{self.position} (capacity {self.capacity})")
            chunk = np.zeros(best["rows"], np.int32)
            chunk[:take] = tokens[done:done + take]
            put = self.backend.put
            args = [*self.weights, *self.state, put(chunk), put(np.array(self.position, np.int32))]
            if best["padded"]:
                args.append(put(np.array(take, np.int32)))
            outs = self.backend.call(best["function"], args)
            logits, self.state = outs[0], list(outs[1:])
            self.position += take
            done += take
        return self.backend.host(logits).reshape(-1)


_BYTE_DECODER = None


def detokenize(gguf, ids):
    """Approximate text of ids from tokenizer.ggml.tokens."""
    global _BYTE_DECODER
    tokens = gguf.metadata.get("tokenizer.ggml.tokens")
    if tokens is None:
        return " ".join(map(str, ids))
    if gguf.metadata.get("tokenizer.ggml.model") == "gpt2":
        if _BYTE_DECODER is None:  # GPT-2's bytes_to_unicode, inverted
            bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
                  + list(range(ord("®"), ord("ÿ") + 1)))
            cs, n = bs[:], 0
            for b in range(256):
                if b not in bs:
                    bs.append(b)
                    cs.append(256 + n)
                    n += 1
            _BYTE_DECODER = {chr(c): b for b, c in zip(bs, cs)}
        out = bytearray()
        for i in ids:
            out += bytes(_BYTE_DECODER.get(ch, 63) for ch in tokens[i])
        return out.decode("utf-8", errors="replace")
    out = bytearray()
    for i in ids:
        t = tokens[i]
        if len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
            out.append(int(t[3:5], 16))
        else:
            out += t.replace("▁", " ").encode()
    return out.decode("utf-8", errors="replace")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("package")
    p.add_argument("gguf")
    p.add_argument("--feed", action="append", default=[],
                   help="comma-separated token ids read as one batch (repeatable)")
    p.add_argument("--generate", type=int, default=0, help="greedy tokens after the feeds")
    p.add_argument("--mtp", help="the draft sidecar (mtp-*.gguf) a package exported with it reads")
    p.add_argument("--logits", help="file to write each batch's last-row logits to (f32)")
    p.add_argument("--text", action="store_true", help="also print decoded text")
    p.add_argument("--backend", choices=["xla", "iree"], default="xla",
                   help="xla: jaxlib's PJRT CPU (default); iree: iree-base-compiler + runtime")
    p.add_argument("--iree-driver", default="local-task", help="IREE runtime driver")
    p.add_argument("--iree-target-cpu", default="host", help="--iree-llvmcpu-target-cpu")
    p.add_argument("--iree-flag", action="append", default=[], help="extra IREE compiler flag")
    p.add_argument("--min-rows", type=int, default=1,
                   help="skip entries of fewer rows (16: single tokens through prefill_16)")
    p.add_argument("--no-iree-cache", action="store_true",
                   help="compile even when the package holds the module, and do not save it")
    a = p.parse_args(argv)

    t0 = time.perf_counter()
    options = {}
    if a.backend == "iree":
        options = dict(driver=a.iree_driver, target_cpu=a.iree_target_cpu,
                       extra_flags=a.iree_flag, cache=not a.no_iree_cache)
    pkg = Package(a.package, a.gguf, a.backend, min_rows=a.min_rows, mtp_path=a.mtp, **options)
    print(f"package {pkg.manifest['architecture']} on {a.backend}, context {pkg.capacity}, "
          f"{len(pkg.weights)} weights, {len(pkg.state)} state slots, "
          f"read from {pkg.source}, loaded in {time.perf_counter() - t0:.1f} s "
          f"(compile {pkg.compile_seconds:.2f} s)")
    out = open(a.logits, "wb") if a.logits else None
    argmaxes = []
    t0 = time.perf_counter()
    c0 = pkg.compile_seconds  # xla compiles each entry on its first call: kept apart from the run
    for feed in a.feed:
        ids = [int(x) for x in feed.split(",") if x.strip()]
        logits = pkg.forward(ids)
        if out:
            out.write(logits.astype("<f4").tobytes())
        argmaxes.append(int(np.argmax(logits)))
    if argmaxes:
        print("argmax", " ".join(map(str, argmaxes)))
    generated = []
    if a.generate:
        if not argmaxes:
            raise SystemExit("--generate needs a --feed first")
        nxt = argmaxes[-1]
        for _ in range(a.generate):
            generated.append(nxt)
            nxt = int(np.argmax(pkg.forward([nxt])))
        print("generated", " ".join(map(str, generated)))
        if a.text:
            print("text", repr(detokenize(pkg.gguf, generated)))
    if out:
        out.close()
    seconds = time.perf_counter() - t0
    in_calls = pkg.compile_seconds - c0
    print(f"{pkg.position} tokens in {seconds:.2f} s: run {seconds - in_calls:.2f} s, "
          f"compile {pkg.compile_seconds:.2f} s ({in_calls:.2f} s of it during the calls)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
