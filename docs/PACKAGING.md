# Packaging, CI/CD and releases (wave26)

## Install

```bash
pip install emberengine            # from PyPI once published, or:
pip install dist/emberengine-0.1.0-py3-none-any.whl
emberengine --version
emberengine check scene.json       # delegated to ashen-easy
python -c "from ashen_easy import make_scene, make_video, check"
```

Extras: `pip install "emberengine[core]"` (moderngl/glcontext GL deps),
`emberengine[dev]` (build/twine/pytest/ruff). The upstream Ashen Core
renderer keeps its own package (`Ashen Core/pyproject.toml`, `ashen-core`,
Python >=3.14.10, pinned numpy/moderngl/Pillow); this root wheel ships the
easy API (`ashen_easy`, from `contrib/ashen_easy`, no code moved) plus the
`emberengine` shim/CLI and installs on Python >=3.9 for spec validation,
geometry, formats and CPU paths. Bundled `.so` accelerators in the wheel
are Linux x86_64 builds; per-platform native wheels are a release-matrix
follow-up (maturin config already exists in `contrib/ashen_rust/`).

## Build

```bash
python -m pip install build twine
python -m build            # wheel + sdist into dist/
python -m twine check dist/*
python scripts/release.py  # dry-run: version, size guard, plan (no push)
python scripts/release.py --build          # build + SHA256SUMS.txt
python scripts/release.py --build --tag    # + local git tag v<version>
```

sdist excludes `proof/` media and Rust `target/` (repo/release assets,
not distribution payload) — no source feature is removed.

## CI/CD (`.github/workflows/`)

- `ci.yml` — on push/PR: <100MB tracked-size guard; wheel+sdist build and
  clean-venv install smoke test on Python 3.9/3.11/3.12/3.13; ruff on new
  packaging code; workflow YAML validation; `cargo check` for the Rust core.
- `release.yml` — on `v*` tag: tag must equal `pyproject.toml` version,
  size guard, build + twine check + SHA256SUMS, venv smoke test, GitHub
  Release with dist assets. PyPI upload only via manual dispatch with
  `publish_pypi=true` and the owner-configured `PYPI_API_TOKEN` secret
  (no secret lives in this repo).

## Release checklist

1. Bump `version` in root `pyproject.toml` (single source; CLI reads
   installed metadata).
2. `python scripts/release.py --build` — size <100MB, dist hashes printed.
3. Commit, tag `v<version>`, push tag → `release.yml` publishes the
   GitHub Release. PyPI only if explicitly dispatched.
