"""Wave26 proof SDK: Python SDK polish + Rust CLI + JSON schema/protocol.
Run: python3 proof_wave26_sdk.py  (from contrib/ashen_easy)
Builds the Rust CLI (cargo test + release, offline), runs a shared
parity corpus through Python validate_spec / scene_schema / ember,
executes every python block in SDK.md, writes proof/wave26_sdk.json.
"""
import io, json, os, re, subprocess, sys, time
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ashen_easy import cli_easy
from ashen_easy.scene_schema import handle_request, schema_json, validate_scene_schema
from ashen_easy.sdk import EmberClient, Scene
from ashen_easy.tests.test_wave26_sdk import CORPUS

t0 = time.time()
rows = []

def row(name, api, metrics, check):
    rows.append({"name": name, "api": api, "metrics": metrics,
                 "check": bool(check)})

# --- Rust CLI build + unit tests -------------------------------------------
env = dict(os.environ, PATH=os.path.expanduser("~/.cargo/bin")
           + os.pathsep + os.environ["PATH"])
rust_dir = HERE / "rust_cli"
cargo_test = subprocess.run(["cargo", "test", "--offline"], cwd=rust_dir,
                            env=env, capture_output=True, text=True,
                            timeout=300)
m = re.search(r"(\d+) passed", cargo_test.stdout)
row("rust cargo test", "rust_cli cargo test --offline",
    {"passed": int(m.group(1)) if m else 0,
     "seconds": round(time.time() - t0, 2)},
    cargo_test.returncode == 0 and m and int(m.group(1)) >= 6)

build = subprocess.run(["cargo", "build", "--release", "--offline"],
                       cwd=rust_dir, env=env, capture_output=True,
                       text=True, timeout=300)
ember = rust_dir / "target" / "release" / "ember"
size_kb = round(ember.stat().st_size / 1024) if ember.is_file() else 0
row("rust release build", "cargo build --release --offline",
    {"binary_kb": size_kb}, build.returncode == 0 and 0 < size_kb < 2048)

def run_ember(*args, stdin=None):
    return subprocess.run([str(ember), *args], input=stdin,
                          capture_output=True, text=True, timeout=30)

# --- Parity corpus: Python semantic vs schema vs Rust -----------------------
parity = []
for spec in CORPUS:
    py_ok = not cli_easy.validate_spec(spec)[0]
    schema_ok = validate_scene_schema(spec)["ok"]
    proc = run_ember("check", "-", "--json", stdin=json.dumps(spec))
    rust_ok = json.loads(proc.stdout)["ok"]
    parity.append({"py": py_ok, "schema": schema_ok, "rust": rust_ok,
                   "agree": py_ok == schema_ok == rust_ok})
row("parity corpus python/schema/rust", "validate_spec vs "
    "validate_scene_schema vs ember check",
    {"corpus": len(CORPUS), "valid": sum(p["py"] for p in parity),
     "invalid": sum(not p["py"] for p in parity),
     "agree": sum(p["agree"] for p in parity)},
    all(p["agree"] for p in parity))

spec = CORPUS[0]
rust_preview = json.loads(run_ember(
    "preview", "-", "--json", stdin=json.dumps(spec)).stdout)
py_preview = cli_easy.preview_spec(spec)
row("preview bounds parity", "ember preview vs cli_easy.preview_spec",
    {"bounds": rust_preview["bounds"],
     "scene_objects": rust_preview["scene_objects"]},
    rust_preview["bounds"] == py_preview["bounds"]
    and rust_preview["scene_objects"] == py_preview["scene_objects"])

row("embedded schema no drift", "ember schema vs scene_schema.schema_json",
    {"scene_bytes": len(schema_json("scene")),
     "protocol_bytes": len(schema_json("protocol"))},
    run_ember("schema", "scene").stdout == schema_json("scene")
    and run_ember("schema", "protocol").stdout == schema_json("protocol")
    and (rust_dir / "scene.schema.json").read_text() == schema_json("scene"))

# --- Python SDK + protocol ---------------------------------------------------
scene = (Scene(name="hero", lighting="sunset")
         .box(size=(2, 2, 1), color="terracotta")
         .sphere(radius=0.6, at=(0, 0, 1), material="gold")
         .text("EMBER", size=1.2, at=(0, 0, 2.4), color="cream"))
row("typed builder check/preview", "sdk.Scene fluent builder",
    {"items": len(scene), "ok": scene.check().ok,
     "bounds": scene.preview()["bounds"]},
    scene.check().ok and len(scene) == 3)

client = EmberClient()
responses = [client.check(scene), client.preview(scene),
             client.presets("shapes"), client.schema("scene"),
             client.request("render", spec=scene.spec()),
             client.request("bogus"),
             handle_request("junk")]
row("ember/1 protocol dispatch", "sdk.EmberClient + handle_request",
    {"ok": [r["ok"] for r in responses],
     "ids": [r["id"] for r in responses]},
    [r["ok"] for r in responses] == [True] * 5 + [False, False])

# --- Docs examples execute ----------------------------------------------------
blocks = re.findall(r"```python\n(.*?)```",
                    (HERE / "SDK.md").read_text(encoding="utf-8"), re.S)
executed = 0
for i, block in enumerate(blocks):
    with redirect_stdout(io.StringIO()):
        exec(compile(block, f"SDK.md:block{i}", "exec"), {})
    executed += 1
row("SDK.md examples execute", "exec every ```python block in SDK.md",
    {"blocks": len(blocks), "executed": executed},
    executed == len(blocks) >= 4)

# --- CLI subcommands ------------------------------------------------------------
schema_cli = subprocess.run(
    [sys.executable, str(HERE / "cli_easy.py"), "schema", "scene"],
    capture_output=True, text=True, timeout=60)
proto_cli = subprocess.run(
    [sys.executable, str(HERE / "cli_easy.py"), "protocol"],
    input='{"protocol":"ember/1","id":9,"method":"check",'
          '"params":{"spec":{"items":[{"shape":"box"}]}}}\n',
    capture_output=True, text=True, timeout=60)
row("python CLI schema/protocol", "cli_easy.py schema|protocol",
    {"schema_rc": schema_cli.returncode, "protocol_rc": proto_cli.returncode,
     "protocol_reply_ok": json.loads(proto_cli.stdout)["ok"]},
    schema_cli.stdout == schema_json("scene")
    and json.loads(proto_cli.stdout)["id"] == 9)

ok = all(r["check"] for r in rows)
out = {"wave": "26_sdk", "ok": ok, "rows": rows,
       "seconds": round(time.time() - t0, 2)}
(HERE / "proof").mkdir(exist_ok=True)
(HERE / "proof" / "wave26_sdk.json").write_text(json.dumps(out, indent=2))
for r in rows:
    print(("PASS" if r["check"] else "FAIL"), r["name"], r["metrics"])
print(f"wave26_sdk: {sum(r['check'] for r in rows)}/{len(rows)} "
      f"in {out['seconds']}s -> proof/wave26_sdk.json")
sys.exit(0 if ok else 1)
