# Wave35 RAM — BLOCKED, not measured, no code changed

Status: **BLOCKED on execution-risk approval.** The repo content failed an
execution-risk check in this session; importing/running/testing it can
execute code. A fresh explicit Heitik go-ahead naming EmberEngine code
run/test is required before any wave35 measurement or lazy-import edit
(the edit is allowed only if tests pass, so no untested edit was made).
Overall RAM-below-main is **not** claimed. Confirmed counts unchanged:
breadth 1036/1038, advanced 116/120. BistroClips 18:00 keeps priority.

## Static audit only (text read, nothing executed)

- `contrib/ashen_easy/__init__.py` (5,280 B) is already fully lazy
  (PEP 562, wave27): `import ashen_easy` loads no submodule; every
  export and advanced submodule loads on first access and is cached.
  There is no remaining eager import in the easy-API `__init__` to trim.
- `golden.py` (22,737 B) eagerly imports `scene_easy.py` (48,731 B)
  names; `cli_easy.py` (30,373 B) is deferred to first
  check/preview/help/make_scene use (wave31), film names are deferred
  to `scene_film`/`golden_extra` (wave33), and
  shutil/subprocess/tempfile are deferred to `make_video` (wave27).
- Candidate trim, **not applied**: deferring `scene_easy` inside
  `golden.py` would only help import-golden-without-use processes;
  make_scene/check load it anyway, and EasyError/EasyScene
  identity/isinstance behaviour must be test-proven first.

## Prior measured ratios (NOT wave35, do not relabel)

| Leg | Ratio fork/upstream | Source |
|---|---:|---|
| Import+Scene+box+Material VmHWM | 0.8542 (32,514 vs 38,062 KiB, ABBA x16/side) | wave34, `proof/wave34_speed.md` |
| Hero (golden spec) precompiled VmHWM | 0.9582 (187.28 vs 195.46 MiB, n=16/side) | wave34, `proof/wave34_a20_2.md`, candidate |
| Hero (golden spec) cold VmHWM | 0.9679 (189.19 vs 195.47 MiB, n=16/side) | wave34, `proof/wave34_a20_2.md`, candidate |
| Hero cold VmHWM | 0.9757 | wave33, `proof/wave33_ram.md` |

## On approval

Rerun the wave33-style ABBA harness (import + hero/golden + identical
scene, precompiled + cold, fresh subprocesses, VmHWM renderer-alive),
apply a trim only in easy-API `__init__`/imports if the numbers still
call for one and no feature is cut, rerun tests + ABBA, and report
honest ratios either way. RAM reduction stays last overall.
