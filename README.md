# coroom-denoise

Pure Rust int8 runtime for the [FastEnhancer](https://github.com/aask1357/fastenhancer) Medium
and Large speech enhancement models at 48 kHz, used by Coroom for noise suppression. It is a port
of [faster-enhancer.c](https://github.com/kdrkdrkdr/faster-enhancer.c), generalized to both models.

- Streaming and causal: 320 samples per frame for Medium (6.67 ms), 200 for Large (4.17 ms).
- No dependencies, no network, no allocation after construction.
- The models are bundled; the int8 weights are built from them when the enhancer is created.
- Hand-written kernels for AVX2, AVX-VNNI and AVX-512 VNNI, picked at start from what the CPU
  supports. The output is bit-identical on every tier and every CPU, and bit-identical to
  faster-enhancer.c on a CPU with AVX-512 (on other CPUs faster-enhancer.c rounds two bins of
  the inverse FFT separately instead of with a fused multiply-add).
- On a CPU without AVX2, FMA and F16C, or on another architecture, `Enhancer::new` returns
  `Error::Unsupported` so the caller can fall back to another engine.

```rust
use coroom_denoise::{Enhancer, Variant};

let mut enhancer = Enhancer::bundled(Variant::Large)?;
let mut output = vec![0.0; enhancer.frame_size()];
enhancer.process(&input, &mut output);
```

## Tests

```bash
cargo test --release
cargo test --release --features reference
```

The `reference` feature adds a portable scalar tier, used only by the tests as an exact
reference; it is too slow for real time and is never selected at run time. The fixtures in
`tests/fixtures` are a synthetic signal and the output of faster-enhancer.c for it.

## Measuring

`coroom-denoise-run` processes a raw 48 kHz mono f32 file and prints per-frame times:

```bash
cargo run --release --bin coroom-denoise-run -- large models/fastenhancer_l.onnx in.f32 out.f32 [avx2|avxvnni|avx512vnni]
```

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for FastEnhancer and faster-enhancer.c.
