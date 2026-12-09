# H100 resource calibration evidence

The `flagcv_resource_envelopes` section of the [Optest hardware table](../../../src/nv_baseline/hardware_specs.json)
contains 35 probe configurations for each cache preparation mode. Each point
stores three round medians in microseconds. Use the `evicted` curve with
FlagCV's profiler kernel resource-cost model. The calibration applies to
single-kernel workloads with supported resource characteristics. Multi-stage
operators require separate validation.

## Device and toolchain

| Field | Recorded value |
| --- | --- |
| Device | NVIDIA H100 80GB HBM3, PCI `0000:19:00.0`, UUID `cc248ebf-79d0-42d7-da65-99d1ef6f4ed1` |
| GPU configuration | Compute capability 9.0, 132 SMs, nominal L2 of 50 MiB |
| Probe environment | PyTorch `2.13.0+cu130`, Triton `3.6.0`, NumPy `1.26.4` |
| Profiler | PyTorch Kineto from the recorded PyTorch build, with CPU and CUDA activities |
| Trace header versions | Schema `1`, CUDA driver API `13000`, CUDA runtime `13000`, CUPTI `130001` |
| Compiled PTX | LLVM NVPTX backend, PTX ISA `8.7`, target `sm_90a` |

All 105 available probe traces report the same header versions. The CUDA
driver API value identifies the API level. The evidence does not identify an
independent Kineto build revision, NVIDIA driver package version, or assembler
build. The base run observed 76,669 MiB in use at admission with 0% sampled
GPU utilization. The supplement observed 4 MiB in use at admission with 0%
sampled utilization. Device exclusivity was unverified.

## Probe launch parameters

| Probe | Input and work | Triton launch |
| --- | --- | --- |
| Touch | Copy one INT32 element initialized to `42` | `roof_touch`, grid `(1,)`, 1 warp, 1 stage |
| Effective bandwidth | Contiguous UINT8 or INT32. Copy one input for 1R1W or XOR two inputs for 2R1W. | `roof_memory`, grid `(elements // 512,)`, block 512, 4 warps, 1 stage. `two_inputs` selects the access pattern. |
| FP32 compute | 1,048,576 elements, four independent register chains, 256 iterations of multiply and add per element. Factor `0.999755859375`, bias `0.0001220703125`. | `roof_compute`, grid `(512,)`, block 512, 4 warps, 1 stage, `fp=True`, `enable_fp_fusion=False` |
| INT32 compute | 1,048,576 elements, four independent register chains, 256 iterations of XOR and add per element. Factor `0x5555`, bias `3`. | `roof_compute`, grid `(512,)`, block 512, 4 warps, 1 stage, `fp=False`, `enable_fp_fusion=False` |

Each bandwidth curve uses nominal working sets of 6 KiB, 64 KiB, 1 MiB,
7 MiB, 9 MiB, 48 MiB, 52 MiB, and 192 MiB. With `reads` input arrays and an
element width of `itemsize` bytes, the element count is
`(nominal_bytes // ((reads + 1) * itemsize * 512)) * 512`. Effective bandwidth
uses the actual logical bytes read and written. For example, the 6 KiB 1R1W
four-byte configuration transfers 4,096 bytes. Every configuration's actual
element count and work are in the receipts.

Each compute probe counts 536,870,912 logical operations, including both
operations in its loop. Its throughput describes the measured operation mix
and dependency structure, including loop control and the kernel's memory
accesses. Additional calibration and workload-class validation are needed
for independent instruction rates, other mixes or precisions, and nonlinear
operations.

## Sampling and recorded evidence

The collector compiles each probe and validates sampled outputs before timing.
Tensors and cache-preparation buffers are preallocated. For
`flagcv-profiler-kernel-cache-prep/1`, each `evicted` sample follows a copy
between two 256 MiB buffers on the measured stream and a stream
synchronization. The historical `reused` mode runs three preceding executions
on that stream. The measured duration uses GPU timestamps for the single
probe kernel, excluding preparation, host launch, and synchronization.
Three independent processes collect five samples per point and mode.
Take the median within each round and the median of the three round medians.
The table supplies the 1.20 maximum-to-minimum round ratio for sensitivity
checks.

| Evidence | Files |
| --- | --- |
| Base capture and definitions | [Capture source](sources/capture.py.txt), [resource definitions](sources/resources.py.txt), [protocol snapshot](sources/protocol.md.txt) |
| Base round receipts and measurements | [Round 0](trace-0/receipt.json), [Round 1](trace-1/receipt.json), [Round 2](trace-2/receipt.json), [original base table](h100-roofline-table.json) |
| Four-byte 1R1W supplement | [Supplement capture source](sources/packed-capture.py.txt), [Round 0](packed-0/receipt.json), [Round 1](packed-1/receipt.json), [Round 2](packed-2/receipt.json) |

The receipts contain the device, software versions, full per-probe
configurations, and SHA-256 fingerprints for the probe sources and per-probe
PTX and CUBIN files. Each supplement receipt's `sources` field fingerprints
the imported base collector and its definitions. The hardware table's
`provenance.capture_sha256` fingerprints the supplement capture source, and
`provenance.base_table_sha256` fingerprints the original base table. The
source snapshots are archived as text for inspection. The raw traces and
compiled binaries are retained with the original run artifacts.
