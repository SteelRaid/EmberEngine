# Wave31 N3060 proof kit — built + locally tested, rows stay NO

No Celeron N3060 hardware is available here, so **breadth-n3060 = NO**
and **A20-4 = NO** (unchanged). This wave builds the one-command kit
Heitik runs on the real N3060/4GB machine and proves the kit itself
works end-to-end locally, labelled `NOT_N3060`.

## Kit (send/run these)

- `contrib/ashen_easy/run_n3060_kit.sh` — the one command:
  `bash contrib/ashen_easy/run_n3060_kit.sh`
- `contrib/ashen_easy/n3060_kit.py` — collector/benchmark (stdlib PNG
  writer; numpy/moderngl only for rendering)
- `contrib/ashen_easy/N3060_KIT.md` — instructions, budget, verdict rules
- `contrib/ashen_easy/tests/test_wave31_n3060_kit.py` — 7 unit tests, all pass

Collects CPU model/cores, RAM total/available/swap, OS/distro, Python,
load, GL device; renders the predeclared A20 hero scene (1280×720,
shadow 1024, samples=2, same scene/budget as wave27: peak RSS ≤1536MiB,
hero median frame ≤30s, non-blank) in fresh alternating subprocesses
(2/side × 1 warmup + 5 timed frames, sphere shifted per frame) for the
fork and for upstream Ashen main (`git archive HEAD` 5a0eb6f verbatim;
no-.git case records the leg as skipped with reason, never estimated).
Outputs `n3060_proof_out/n3060_proof.json` + `n3060_hero_1280x720.png`
+ `n3060_summary.txt`. No network, no hostname recorded.

Verdict honesty, enforced in code + tests: non-N3060 → rows NO however
good the numbers; real N3060 + budget met →
`CANDIDATE_PASS_PENDING_ADJUDICATION` (script never flips a row);
real N3060 + budget missed → NO with failing checks.

## Local test run (NOT N3060 — EPYC VM, llvmpipe, load from swarm)

`proof/wave31_n3060_kit.json` is the verbatim kit output;
`proof/wave31_n3060_kit_local_hero_1280x720.png` the rendered frame
(36,026 bytes, visually verified hero scene).

| leg | median ms/frame | fps | peak RSS MiB |
|---|---|---|---|
| EmberEngine fork | 109.61 | 9.124 | 196.63 |
| Ashen main (HEAD) | 278.16 | 3.595 | 197.57 |

Speed vs Ashen main 2.538× median on this noisy VM (absolute ms do not
transfer to N3060/HD 400). `--quick` smoke also passes (exit 0,
labelled quick). Kit total size ~28KB text — no size-cap impact.

## To flip the rows

Heitik runs the one command on the real N3060/4GB and sends back
`n3060_proof.json` + PNG + summary. Only that run can move
breadth-n3060 / A20-4 off NO.
