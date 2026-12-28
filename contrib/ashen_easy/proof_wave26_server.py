"""Wave26 SERVER proof: MCP + REST + WebSocket, real sockets, localhost.

Starts EmberServer on an ephemeral 127.0.0.1 port (with bearer token),
then exercises every protocol for real:
  REST   health/tools/catalog/check/fix/preview/describe/help/render(png+
         base64), scene CRUD, async render job -> poll -> PNG bytes,
         events?since, 401 without token, 404/422 errors
  MCP    HTTP POST /mcp: initialize, ping, tools/list, tools/call
         (check + render image content + scene_create), resources,
         prompts, unknown method/tool, notification -> 202
  MCP    stdio subprocess: initialize/tools/list/tools/call/parse-error
  WS     raw-socket RFC6455 client: handshake accept-key verified,
         hello, subscribe, app ping/pong, protocol ping->pong frame,
         fragmented text, live scene.created + job.done event push
         triggered via REST, tool call over WS, close handshake

Writes proof/wave26_server.json, exits nonzero on any failure.
    PYTHONPATH=contrib python -m ashen_easy.proof_wave26_server
"""
import base64
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ashen_easy.server import EmberServer, all_tools  # noqa: E402

HERE = Path(__file__).resolve().parent
SPEC = {"lighting": "sunset", "items": [
    {"shape": "sphere", "radius": 0.6, "at": [0, 0, 1], "color": "gold"},
    {"shape": "box", "size": [1, 1, 1], "at": [1.6, 0, 0], "color": "teal"}]}
BAD = {"items": [{"shape": "sphre", "colour": "red"}]}
CHECKS = []


def check(name, cond, detail=""):
    CHECKS.append({"name": name, "ok": bool(cond), "detail": str(detail)[:200]})
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail if not cond else ''}")
    return cond


def http(base, method, path, body=None, token="t26"):
    req = urllib.request.Request(
        base + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            ctype = r.headers.get("Content-Type", "")
            return r.status, (raw if "image" in ctype
                              else json.loads(raw or b"{}"))
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw or b"{}")
        except ValueError:
            return e.code, raw


# -- raw WebSocket client (masked frames, as RFC 6455 requires of clients) --
class WS:
    def __init__(self, host, port, token="t26"):
        self.sock = socket.create_connection((host, port), timeout=60)
        self.key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((
            f"GET /ws HTTP/1.1\r\nHost: {host}:{port}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {self.key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            f"Authorization: Bearer {token}\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += self.sock.recv(4096)
        head, self.buf = buf.split(b"\r\n\r\n", 1)
        self.status = head.split(b"\r\n")[0].decode()
        expect = base64.b64encode(hashlib.sha1(
            (self.key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")
            .encode()).digest()).decode()
        self.accept_ok = f"Sec-WebSocket-Accept: {expect}".encode() in head

    def send(self, payload, opcode=0x1, fin=True):
        if isinstance(payload, (dict, list)):
            payload = json.dumps(payload).encode()
        elif isinstance(payload, str):
            payload = payload.encode()
        mask = os.urandom(4)
        head = bytearray([(0x80 if fin else 0) | opcode])
        n = len(payload)
        if n < 126:
            head.append(0x80 | n)
        elif n <= 0xFFFF:
            head.append(0x80 | 126)
            head += struct.pack(">H", n)
        else:
            head.append(0x80 | 127)
            head += struct.pack(">Q", n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(head) + mask + masked)

    def recv(self):
        """-> (opcode, payload bytes)"""
        while True:
            if len(self.buf) >= 2:
                opcode, n, pos = self.buf[0] & 0xF, self.buf[1] & 0x7F, 2
                if n == 126 and len(self.buf) >= 4:
                    n, pos = struct.unpack(">H", self.buf[2:4])[0], 4
                elif n == 127 and len(self.buf) >= 10:
                    n, pos = struct.unpack(">Q", self.buf[2:10])[0], 10
                if n < 126 or pos > 2:
                    if len(self.buf) >= pos + n:
                        payload = self.buf[pos:pos + n]
                        self.buf = self.buf[pos + n:]
                        return opcode, payload
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("ws closed by server")
            self.buf += chunk

    def recv_json(self, want_type=None, timeout=60):
        self.sock.settimeout(timeout)
        seen = []
        while True:
            opcode, payload = self.recv()
            if opcode != 0x1:
                seen.append((opcode, payload[:40]))
                continue
            msg = json.loads(payload)
            seen.append(msg)
            if want_type is None or msg.get("type") == want_type:
                return msg, seen


def main():
    t0 = time.time()
    srv = EmberServer(host="127.0.0.1", port=0, token="t26").start()
    base = srv.url
    print(f"server {base} (token auth on)")
    try:
        # ---------------- REST ----------------
        code, r = http(base, "GET", "/health", token=None)
        check("rest health no-token", code == 200 and r["ok"]
              and r["tools"] == len(all_tools()), r)
        code, r = http(base, "GET", "/api/v1/tools", token=None)
        check("rest 401 without token", code == 401, code)
        code, r = http(base, "GET", "/api/v1/tools")
        names = [t["name"] for t in r["tools"]]
        check("rest tools list", code == 200 and "ember_render" in names
              and len(names) == len(all_tools()), names)
        code, r = http(base, "GET", "/api/v1/catalog")
        check("rest catalog", code == 200 and "sphere" in r["shapes"]
              and "sunset" in r["lighting"], r.get("shapes"))
        code, r = http(base, "POST", "/api/v1/check", {"spec": SPEC})
        check("rest check ok", code == 200 and r["ok"] and r["items"] == 2, r)
        code, r = http(base, "POST", "/api/v1/check", {"spec": BAD})
        check("rest check bad spec reported", code == 200 and not r["ok"]
              and r["errors"], r)
        code, r = http(base, "POST", "/api/v1/fix", {"spec": BAD})
        check("rest fix typo spec", code == 200 and r["applied"], r)
        code, r = http(base, "POST", "/api/v1/preview", {"spec": SPEC})
        check("rest preview", code == 200 and r["objects"] >= 2, r)
        code, r = http(base, "POST", "/api/v1/describe", {"spec": SPEC})
        check("rest describe", code == 200 and r["kind"] == "spec", r)
        code, r = http(base, "POST", "/api/v1/help", {"topic": "json"})
        check("rest help", code == 200 and "items" in r["help"], r)
        code, r = http(base, "POST", "/api/v1/render",
                       {"spec": SPEC, "width": 96, "height": 54})
        png = base64.b64decode(r.get("png_base64", ""))
        check("rest render base64 png", code == 200
              and png[:8] == b"\x89PNG\r\n\x1a\n" and r["bytes"] == len(png)
              and hashlib.sha256(png).hexdigest() == r["sha256"]
              and r["renderer"] == "pbr_raster-cpu", r.get("sha256"))
        code, raw = http(base, "POST", "/api/v1/render?format=png",
                         {"spec": SPEC, "width": 64, "height": 36})
        check("rest render raw png", code == 200
              and raw[:8] == b"\x89PNG\r\n\x1a\n", code)
        code, r = http(base, "POST", "/api/v1/render", {"spec": BAD})
        check("rest render invalid -> 422", code == 422, (code, r))

        # scene CRUD + async job
        code, scene = http(base, "POST", "/api/v1/scenes",
                           {"spec": SPEC, "name": "hero"})
        sid = scene.get("id")
        check("rest scene create 201", code == 201 and sid
              and scene["version"] == 1, scene)
        code, r = http(base, "GET", f"/api/v1/scenes/{sid}")
        check("rest scene get", code == 200 and r["name"] == "hero", r)
        spec2 = dict(SPEC, lighting="noon")
        code, r = http(base, "PUT", f"/api/v1/scenes/{sid}",
                       {"spec": spec2})
        check("rest scene update v2", code == 200 and r["version"] == 2, r)
        code, r = http(base, "GET", "/api/v1/scenes")
        check("rest scene list", code == 200 and len(r["scenes"]) == 1, r)
        code, job = http(base, "POST", f"/api/v1/scenes/{sid}/render",
                         {"width": 96, "height": 54})
        jid = job.get("id")
        check("rest job queued 202", code == 202 and jid, job)
        deadline = time.time() + 60
        while time.time() < deadline:
            code, job = http(base, "GET", f"/api/v1/jobs/{jid}?include_png=1")
            if job["status"] in ("done", "error"):
                break
            time.sleep(0.1)
        jpng = base64.b64decode(job.get("png_base64", ""))
        check("rest job done + png", job["status"] == "done"
              and job["progress"] == 100
              and jpng[:8] == b"\x89PNG\r\n\x1a\n", job.get("status"))
        code, r = http(base, "GET", "/api/v1/events?since=0")
        kinds = [e["kind"] for e in r["events"]]
        check("rest events log", code == 200 and "scene.created" in kinds
              and "job.done" in kinds, kinds)
        code, r = http(base, "GET", "/api/v1/scenes/nope")
        check("rest 404 unknown scene", code == 404, code)
        code, r = http(base, "DELETE", f"/api/v1/scenes/{sid}")
        check("rest scene delete", code == 200 and r["deleted"] == sid, r)

        # ---------------- MCP over HTTP ----------------
        def rpc(method, params=None, mid=1):
            body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
            if mid is not None:
                body["id"] = mid
            return http(base, "POST", "/mcp", body)

        code, r = rpc("initialize", {"protocolVersion": "2024-11-05",
                                     "capabilities": {},
                                     "clientInfo": {"name": "proof",
                                                    "version": "1"}})
        check("mcp initialize", code == 200
              and r["result"]["protocolVersion"] == "2024-11-05"
              and r["result"]["serverInfo"]["name"] == "ember-engine", r)
        code, r = rpc("notifications/initialized", mid=None)
        check("mcp notification -> 202 no body result", code == 202, code)
        code, r = rpc("ping", mid=2)
        check("mcp ping", r.get("result") == {} and r["id"] == 2, r)
        code, r = rpc("tools/list", mid=3)
        check("mcp tools/list", len(r["result"]["tools"]) == len(all_tools())
              and all("inputSchema" in t for t in r["result"]["tools"]), r)
        code, r = rpc("tools/call", {"name": "ember_check",
                                     "arguments": {"spec": SPEC}}, mid=4)
        sc = r["result"]["structuredContent"]
        check("mcp tools/call check", sc["ok"] and not r["result"]["isError"],
              sc)
        code, r = rpc("tools/call", {"name": "ember_render", "arguments":
                                     {"spec": SPEC, "width": 80,
                                      "height": 45}}, mid=5)
        imgs = [c for c in r["result"]["content"] if c["type"] == "image"]
        ipng = base64.b64decode(imgs[0]["data"]) if imgs else b""
        check("mcp tools/call render image", imgs
              and imgs[0]["mimeType"] == "image/png"
              and ipng[:8] == b"\x89PNG\r\n\x1a\n", len(ipng))
        code, r = rpc("tools/call", {"name": "ember_scene_create",
                                     "arguments": {"spec": SPEC,
                                                   "name": "mcp-scene"}},
                      mid=6)
        mcp_sid = r["result"]["structuredContent"].get("id")
        check("mcp tools/call scene_create", bool(mcp_sid), r)
        code, r = rpc("tools/call", {"name": "ember_check",
                                     "arguments": {"spec": BAD}}, mid=7)
        check("mcp bad spec is result not crash",
              r["result"]["structuredContent"]["ok"] is False, r)
        code, r = rpc("tools/call", {"name": "nope", "arguments": {}}, mid=8)
        check("mcp unknown tool -32602", r["error"]["code"] == -32602, r)
        code, r = rpc("bogus/method", mid=9)
        check("mcp unknown method -32601", r["error"]["code"] == -32601, r)
        code, r = rpc("resources/list", mid=10)
        check("mcp resources/list", len(r["result"]["resources"]) == 3, r)
        code, r = rpc("resources/read", {"uri": "ember://catalog"}, mid=11)
        cat = json.loads(r["result"]["contents"][0]["text"])
        check("mcp resources/read catalog", "sphere" in cat["shapes"], cat)
        code, r = rpc("prompts/list", mid=12)
        check("mcp prompts/list", r["result"]["prompts"][0]["name"]
              == "make_scene", r)
        code, r = rpc("prompts/get", {"name": "make_scene",
                                      "arguments": {"shot": "gold ball"}},
                      mid=13)
        check("mcp prompts/get", "gold ball" in
              r["result"]["messages"][0]["content"]["text"], r)

        # ---------------- WebSocket ----------------
        ws = WS(srv.host, srv.port)
        check("ws handshake 101 + accept key", "101" in ws.status
              and ws.accept_ok, ws.status)
        hello, _ = ws.recv_json("hello")
        check("ws hello", hello["server"] == "ember-engine", hello)
        ws.send({"type": "subscribe", "topics": ["scene", "job"]})
        msg, _ = ws.recv_json("subscribed")
        check("ws subscribe", msg["topics"] == ["job", "scene"], msg)
        ws.send({"type": "ping"})
        msg, _ = ws.recv_json("pong")
        check("ws app ping/pong", msg["type"] == "pong", msg)
        ws.send(b"hi", opcode=0x9)          # protocol ping
        opcode, payload = ws.recv()
        check("ws protocol ping->pong frame", opcode == 0xA
              and payload == b"hi", (opcode, payload))
        frag = json.dumps({"type": "ping"}).encode()
        ws.send(frag[:5], opcode=0x1, fin=False)
        ws.send(frag[5:], opcode=0x0, fin=True)
        msg, _ = ws.recv_json("pong")
        check("ws fragmented message reassembled", msg["type"] == "pong", msg)
        # live push: create scene via REST, event must arrive on WS
        code, scene = http(base, "POST", "/api/v1/scenes",
                           {"spec": SPEC, "name": "ws-scene"})
        ws_sid = scene["id"]
        ev, _ = ws.recv_json("event")
        check("ws live scene.created push",
              ev["event"]["kind"] == "scene.created"
              and ev["event"]["scene_id"] == ws_sid, ev)
        # tool call over WS
        ws.send({"type": "tool", "name": "ember_check",
                 "arguments": {"spec": SPEC}})
        msg, _ = ws.recv_json("tool_result")
        check("ws tool call", msg["result"]["ok"] is True, msg)
        # async job events pushed live until job.done
        code, job = http(base, "POST", f"/api/v1/scenes/{ws_sid}/render",
                         {"width": 64, "height": 36})
        kinds = []
        deadline = time.time() + 60
        while time.time() < deadline and "job.done" not in kinds:
            ev, _ = ws.recv_json("event", timeout=30)
            if ev["event"].get("job_id") == job["id"]:
                kinds.append(ev["event"]["kind"])
        check("ws live job events to done", "job.done" in kinds, kinds)
        ws.send(b"", opcode=0x8)
        opcode, _payload = ws.recv()
        check("ws close handshake", opcode == 0x8, opcode)
        ws.sock.close()
    finally:
        srv.stop()

    # ---------------- MCP stdio subprocess ----------------
    env = dict(os.environ, PYTHONPATH=str(HERE.parent))
    proc = subprocess.Popen(
        [sys.executable, "-m", "ashen_easy.server", "--stdio"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                    "clientInfo": {"name": "proof", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "ember_catalog", "arguments": {}}},
    ]
    inp = "\n".join(json.dumps(x) for x in lines) + "\nnot json\n"
    out, _ = proc.communicate(inp, timeout=60)
    resps = [json.loads(x) for x in out.strip().splitlines()]
    check("mcp stdio initialize+tools/list+call+parse-error",
          len(resps) == 4
          and resps[0]["result"]["protocolVersion"] == "2025-03-26"
          and len(resps[1]["result"]["tools"]) == len(all_tools())
          and "sphere" in resps[2]["result"]["structuredContent"]["shapes"]
          and resps[3]["error"]["code"] == -32700,
          [r.get("id") for r in resps])

    ok = all(c["ok"] for c in CHECKS)
    report = {"wave": "26-server", "ok": ok,
              "checks_passed": sum(c["ok"] for c in CHECKS),
              "checks_total": len(CHECKS), "seconds": round(time.time() - t0, 2),
              "tools": [t["name"] for t in all_tools()], "checks": CHECKS,
              "notes": ["stdlib only: http.server + hand-rolled RFC6455 WS",
                        "render = pbr_raster CPU -> PNG (no moderngl needed)",
                        "localhost ephemeral port, bearer token enforced"]}
    proof = HERE / "proof"
    proof.mkdir(exist_ok=True)
    (proof / "wave26_server.json").write_text(json.dumps(report, indent=2))
    print(f"\n{report['checks_passed']}/{report['checks_total']} checks, "
          f"{report['seconds']}s -> proof/wave26_server.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
