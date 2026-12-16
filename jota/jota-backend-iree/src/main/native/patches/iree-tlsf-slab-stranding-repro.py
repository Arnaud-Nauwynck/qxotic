"""IREE local-task TLSF pool strands slabs: RssAnon grows ~64 MiB a call or more.

Stock pip runtime, no custom build:  python -I iree-tlsf-slab-stranding-repro.py [driver A_MiB B_MiB iters calls]
IREE 5332c682 (3.14.0): local-task 40 24 1 -> +64 MiB a call; 40 24 16 -> +525 MiB a call; local-sync flat.
Each loop iteration materializes two transients (A + B MiB, together more than one 64 MiB slab).
See README "TLSF slab growth" and iree-5332c682-tlsf-pool-scan-slabs.patch.
"""
import re, sys
import numpy as np
import iree.compiler as ireec
import iree.runtime as ireert

driver = sys.argv[1] if len(sys.argv) > 1 else "local-task"
A = int(sys.argv[2]) if len(sys.argv) > 2 else 40   # MiB, first transient
B = int(sys.argv[3]) if len(sys.argv) > 3 else 24   # MiB, second transient
ITERS = int(sys.argv[4]) if len(sys.argv) > 4 else 16
CALLS = int(sys.argv[5]) if len(sys.argv) > 5 else 40
NA, NB = A << 18, B << 18   # f32 elements

src = f"""
func.func @main(%xa: tensor<{NA}xf32>, %xb: tensor<{NB}xf32>, %n: tensor<i32>) -> tensor<f32> {{
  %z = stablehlo.constant dense<0.0> : tensor<f32>
  %i0 = stablehlo.constant dense<0> : tensor<i32>
  %r:2 = stablehlo.while(%i = %i0, %acc = %z) : tensor<i32>, tensor<f32>
  cond {{
    %p = stablehlo.compare LT, %i, %n : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  }} do {{
    %fa = stablehlo.convert %i : (tensor<i32>) -> tensor<f32>
    %ba = stablehlo.broadcast_in_dim %fa, dims = [] : (tensor<f32>) -> tensor<{NA}xf32>
    %ya = stablehlo.add %xa, %ba : tensor<{NA}xf32>
    %bb = stablehlo.broadcast_in_dim %fa, dims = [] : (tensor<f32>) -> tensor<{NB}xf32>
    %yb = stablehlo.multiply %xb, %bb : tensor<{NB}xf32>
    %ka, %kb = stablehlo.optimization_barrier %ya, %yb : tensor<{NA}xf32>, tensor<{NB}xf32>
    %sa = stablehlo.reduce(%ka init: %z) applies stablehlo.add across dimensions = [0] : (tensor<{NA}xf32>, tensor<f32>) -> tensor<f32>
    %sb = stablehlo.reduce(%kb init: %z) applies stablehlo.add across dimensions = [0] : (tensor<{NB}xf32>, tensor<f32>) -> tensor<f32>
    %s = stablehlo.add %sa, %sb : tensor<f32>
    %acc2 = stablehlo.add %acc, %s : tensor<f32>
    %one = stablehlo.constant dense<1> : tensor<i32>
    %i2 = stablehlo.add %i, %one : tensor<i32>
    stablehlo.return %i2, %acc2 : tensor<i32>, tensor<f32>
  }}
  return %r#1 : tensor<f32>
}}
"""
vmfb = ireec.compile_str(src, input_type="stablehlo", target_backends=["llvm-cpu"],
                         extra_args=["--iree-llvmcpu-target-cpu=host"])
ctx = ireert.SystemContext(config=ireert.Config(driver))
ctx.add_vm_module(ireert.VmModule.copy_buffer(ctx.instance, vmfb))
main = ctx.modules.module.main
xa, xb = np.ones(NA, np.float32), np.ones(NB, np.float32)
n = np.array(ITERS, np.int32)

def rss_mib():
    return int(re.search(r"RssAnon:\s+(\d+)", open("/proc/self/status").read()).group(1)) // 1024

print(f"driver={driver} transients {A} + {B} MiB, {ITERS} loop iterations per call")
base = rss_mib()
for c in range(CALLS):
    r = main(xa, xb, n).to_host()
    if c % 5 == 0 or c == CALLS - 1:
        print(f"call {c:3d}  RssAnon={rss_mib()} MiB (+{rss_mib()-base})", flush=True)
