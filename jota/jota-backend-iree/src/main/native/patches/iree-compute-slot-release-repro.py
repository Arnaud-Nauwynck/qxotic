"""Reproducer: IREE local-task hang from a lost compute-slot release race (3.14.0, 5332c682).

Runs a small stablehlo.while of short dispatches on the stock pip runtime. With the bug, an
invocation eventually never returns: the caller waits on the fence and every iree-worker is idle.
It is a race: one stall came after 2.1 M iterations (232 s, 8 cores), another 420 s run had none.
iree-5332c682-compute-slot-release-aba.patch fixes it.

  taskset -c 0-7 python iree-compute-slot-release-repro.py [seconds=900] [iterations per call=2000]

Exit code 3 = stalled (no call finished for 40 s), 0 = no stall within the time.
"""
import os
import sys
import threading
import time

import iree.compiler as compiler
import iree.runtime as rt
import numpy as np

T, D, N = 32, 512, 64  # rows per tile, width, tiles
SOURCE = f"""
func.func @main(%w: tensor<{N*T}x{D}xi8>, %x: tensor<{D}xf32>, %n: tensor<i32>) -> tensor<{N}x{T}xf32> {{
  %z = stablehlo.constant dense<0.0> : tensor<f32>
  %i0 = stablehlo.constant dense<0> : tensor<i32>
  %one = stablehlo.constant dense<1> : tensor<i32>
  %a0 = stablehlo.constant dense<0.0> : tensor<{N}x{T}xf32>
  %cT = stablehlo.constant dense<{T}> : tensor<i32>
  %cN = stablehlo.constant dense<{N}> : tensor<i32>
  %r:2 = stablehlo.while(%i = %i0, %acc = %a0) : tensor<i32>, tensor<{N}x{T}xf32>
  cond {{
    %p = stablehlo.compare LT, %i, %n : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  }} do {{
    %k = stablehlo.remainder %i, %cN : tensor<i32>
    %o = stablehlo.multiply %k, %cT : tensor<i32>
    %s = "stablehlo.dynamic_slice"(%w, %o, %i0) {{slice_sizes = array<i64: {T},{D}>}} : (tensor<{N*T}x{D}xi8>, tensor<i32>, tensor<i32>) -> tensor<{T}x{D}xi8>
    %f = stablehlo.convert %s : (tensor<{T}x{D}xi8>) -> tensor<{T}x{D}xf32>
    %m = stablehlo.reduce(%f init: %z) applies stablehlo.maximum across dimensions = [1] : (tensor<{T}x{D}xf32>, tensor<f32>) -> tensor<{T}xf32>
    %fb, %mb = stablehlo.optimization_barrier %f, %m : tensor<{T}x{D}xf32>, tensor<{T}xf32>
    %mbb = stablehlo.broadcast_in_dim %mb, dims = [0] : (tensor<{T}xf32>) -> tensor<{T}x{D}xf32>
    %g = stablehlo.multiply %fb, %mbb : tensor<{T}x{D}xf32>
    %y = stablehlo.dot_general %g, %x, contracting_dims = [1] x [0] : (tensor<{T}x{D}xf32>, tensor<{D}xf32>) -> tensor<{T}xf32>
    %yr = stablehlo.reshape %y : (tensor<{T}xf32>) -> tensor<1x{T}xf32>
    %acc2 = stablehlo.dynamic_update_slice %acc, %yr, %k, %i0 : (tensor<{N}x{T}xf32>, tensor<1x{T}xf32>, tensor<i32>, tensor<i32>) -> tensor<{N}x{T}xf32>
    %i2 = stablehlo.add %i, %one : tensor<i32>
    stablehlo.return %i2, %acc2 : tensor<i32>, tensor<{N}x{T}xf32>
  }}
  return %r#1 : tensor<{N}x{T}xf32>
}}
"""

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 900.0
iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
vmfb = compiler.compile_str(SOURCE, input_type="stablehlo", target_backends=["llvm-cpu"],
                            extra_args=["--iree-llvmcpu-target-cpu=host"])
context = rt.SystemContext(config=rt.Config("local-task"))
context.add_vm_module(rt.VmModule.copy_buffer(context.instance, vmfb))
main = context.modules.module.main
w = np.random.default_rng(0).integers(-8, 8, (N * T, D), dtype=np.int8)
x = np.ones(D, np.float32)
calls, start = 0, time.time()
last = start


def watchdog():
    while True:
        time.sleep(2)
        if time.time() - last > 40:
            print(f"STALL after {calls} calls, {calls * iterations} iterations, {last - start:.0f} s", flush=True)
            os._exit(3)


threading.Thread(target=watchdog, daemon=True).start()
while time.time() - start < seconds:
    main(w, x, np.array(iterations, np.int32)).to_host()
    calls, last = calls + 1, time.time()
print(f"no stall: {calls} calls, {calls * iterations} iterations", flush=True)
os._exit(0)
