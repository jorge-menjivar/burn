# Burn K-Quant

> GGUF k-quant weights (Q4_K and Q6_K) kept as blocks on the GPU

A model shipped as a Q4_K_M GGUF stores most of its matrices as Q4_K blocks and the rest as Q6_K,
4.5 and 6.6 bits a value. This crate keeps those blocks on the GPU instead of dequantizing them
into f16, which takes three to four times the memory:

- `KQuantLinear` is a bias-free linear layer over a matrix of blocks. A single row of activations,
  as in a decode step, runs a matrix-vector kernel that reads each block once. More rows, as in a
  prefill, unpack the matrix into the activations' type and use Burn's tuned matmul.
- `matvec_gated` is that kernel for a feed-forward's down projection: it takes the gate and up
  projections side by side and multiplies by `silu(gate) * up` without writing the product out.
- `KQuantEmbedding` is a token embedding over a table of blocks. It unpacks only the rows it looks
  up.
- `norm_rope` normalizes and rotates the query and key heads of a Qwen3 layer in one kernel, cubek's
  rotary embedding routine with its RMS norm stage. `norm_rope_fused` says whether it runs as one
  kernel; otherwise it is Burn's `rms_norm` then `rotary_encoding`.
- `rms_norm` is Burn's `rms_norm` as one launch of cubek's tuned routine, under fusion too, where
  Burn keeps the norm composed so that it fuses with its neighbours.

The kernels are a backend extension, so they join the fusion stream like any other operation.
They run on the CubeCL GPU backends. `available(device)` says whether a device has them.
`dequantize` unpacks a tensor on the host, for builds without a GPU.

```rust
use burn_kquant::{BlockKind, KQuantLinear};

// `bytes` is a GGUF tensor of type 12 (Q4_K) with 2048 rows of 1024 values.
let kind = BlockKind::from_ggml_type(12).unwrap();
let layer = KQuantLinear::from_gguf(kind, bytes, 2048, 1024, &device);
let ys = layer.forward(xs); // xs: [.., 1024] -> ys: [.., 2048]
```

This crate does not read GGUF files. Pass it each tensor's bytes and its GGML type.

## Feature Flags

Enable the feature that matches the Burn backend you build with: `cuda`, `rocm`, `metal`,
`vulkan` or `wgpu`. Without one, the host functions still work, and the modules panic when run.
