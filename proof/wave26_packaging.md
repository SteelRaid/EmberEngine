# Wave26 EXTRA Phase6 — packaging proof (2026-12-28)

- Root `pyproject.toml`: package **emberengine 0.1.0**, Python >=3.9,
  deps numpy+Pillow, extras `[core]` moderngl/glcontext, `[dev]`
  build/twine/pytest/ruff/pyyaml; console scripts `emberengine`,
  `ashen-easy`; `ashen_easy` shipped from `contrib/ashen_easy` via
  package-dir (no code moved), `emberengine` shim in `src/emberengine/`
  (lazy golden-path re-export, `--version/--info`, delegates scene
  commands). `MANIFEST.in` keeps `proof/` media + Rust `target/` out of
  the sdist; no feature removed.
- **Wheel built**: `emberengine-0.1.0-py3-none-any.whl` 4,338,116 bytes,
  sha256 `0f7f903d…c3c2f`, 511 files (476 ashen_easy .py, 6 Linux x86_64
  .so accelerators). **sdist**: 4,075,381 bytes, sha256 `8df556c8…d093`,
  542 files, 0 proof-media files.
- **Clean-venv install test** (Python 3.12.3, `--no-deps`): install ok,
  `emberengine --version` → `emberengine 0.1.0`, `--info` ok,
  `import emberengine` → 0.1.0, `ashen_easy` spec present in
  site-packages (not GPU-imported), 523 dist files.
- **CI** `.github/workflows/ci.yml`: size-guard, build-wheel matrix
  3.9/3.11/3.12/3.13 + venv smoke, lint (ruff + YAML), Rust `cargo check`.
  **Release** `.github/workflows/release.yml`: `v*` tag → tag==version
  check, size guard, build + twine check + SHA256SUMS, venv smoke,
  GitHub Release; PyPI only opt-in dispatch with owner secret.
  Both YAML files parse-validated locally.
- **Release script** `scripts/release.py`: dry-run default (never
  pushes), `--build` builds dist + SHA256SUMS, `--tag` local tag only,
  `--check-size` guard. Dry-run: v0.1.0, **41.54MB / 100MB, 1,409 files**
  (before these 2 proof files), size_ok true.
- Secret scan of new files: 0 hits. `dist/`, `build/`, egg-info removed
  after proof. Nothing pushed — parent publishes.
- Honest limits: Ashen Core keeps its own `ashen-core` package
  (Python >=3.14.10); bundled .so are Linux x86_64 (per-platform native
  wheels = follow-up, maturin config exists); venv test was `--no-deps`
  and did not render. See `docs/PACKAGING.md`.
