# ember — Rust CLI for EmberEngine scene specs

Zero-dependency Rust binary (`ember`, ~0.5 MB release) that checks and
plans JSON scene specs exactly like the Python validator
(`ashen_easy.cli_easy.validate_spec`); parity over a shared corpus is
asserted by `../tests/test_wave26_sdk.py`.

```bash
cargo build --release --offline
cargo test --offline
./target/release/ember check   scene.json [--json]
./target/release/ember preview scene.json [--json]
./target/release/ember film    scene.json [--json]
./target/release/ember render  scene.json --dry-run [--json]
./target/release/ember presets [shapes|colors|materials|lighting|cameras|scenes|shots|moves|aspects|easings] [--json]
./target/release/ember schema  [scene|protocol]
echo '{"items":[{"shape":"box"}]}' | ./target/release/ember check - --json
```

Exit codes: 0 ok, 1 spec error, 2 usage error. Real rendering stays in
the Python SDK (`ashen_easy.sdk.Scene.render`); `render` without
`--dry-run` says so and exits 1.

`scene.schema.json` / `protocol.schema.json` are generated from Python
(`ashen_easy.scene_schema.write_schema_files`) and embedded via
`include_str!`; the wave26 SDK test fails if they drift.
