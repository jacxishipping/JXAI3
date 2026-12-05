# Fuzz targets

This detached workspace exercises untrusted-input boundaries with
`cargo-fuzz`. It is not a member of the main workspace.

- `gguf_directory` parses arbitrary bytes as a GGUF directory with default
  resource limits.
- `quant_blocks` feeds arbitrary block bytes through every supported packed
  format's `dequantize` path.

Requires a nightly toolchain and `cargo-fuzz`:

```sh
rustup toolchain install nightly --profile minimal
cargo +nightly install cargo-fuzz --locked
cd fuzz
cargo +nightly fuzz run gguf_directory -- -runs=10000
cargo +nightly fuzz run quant_blocks -- -runs=10000
```

Longer campaigns can drop `-runs` or use `-max_total_time`. Crashes are
written to `fuzz/artifacts/`.
