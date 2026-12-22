"""Interactive Web Control Panel, status dashboard, and MJPEG preview server."""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import secrets
import shlex
import socket
import tempfile
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PAGE = b"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frame Tint v2</title>
<style>
  :root { --bg: #0b0d10; --card: #131720; --bd: #242c3c; --fg: #e8ecf1; --muted: #8f9db2; --accent: #4c8dff; --ok: #38c172; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg); font: 14px/1.45 system-ui, -apple-system, sans-serif; }
  header { padding: 10px 16px; border-bottom: 1px solid var(--bd); display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .pill { background: #1a2130; border: 1px solid var(--bd); border-radius: 999px; padding: 3px 10px; font-size: 12px; color: #a7b8d0; }
  .pill.ok { border-color: #24573b; color: #7be0a2; }
  #s { color: var(--muted); font-size: 13px; }
  .wrap { display: grid; grid-template-columns: 1fr 330px; gap: 14px; padding: 14px; max-width: 1500px; margin: 0 auto; }
  @media (max-width: 960px) { .wrap { grid-template-columns: 1fr; } }
  .preview { background: #000; border: 1px solid var(--bd); border-radius: 10px; overflow: hidden; }
  .preview img { display: block; width: 100%; height: auto; }
  .panel { background: var(--card); border: 1px solid var(--bd); border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 12px; }
  h3 { margin: 0; font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
  .row { display: flex; flex-direction: column; gap: 4px; }
  .row label { display: flex; justify-content: space-between; font-size: 13px; }
  .row label span { color: var(--accent); font-variant-numeric: tabular-nums; }
  input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  select { width: 100%; background: #0e121a; color: var(--fg); border: 1px solid var(--bd); border-radius: 6px; padding: 7px 8px; font-size: 13px; }
  .toggles { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .chk { display: flex; align-items: center; gap: 7px; background: #0e121a; border: 1px solid var(--bd); border-radius: 6px; padding: 7px 9px; font-size: 12.5px; cursor: pointer; user-select: none; }
  .chk input { accent-color: var(--accent); }
  .btns { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  button { background: #1d2638; color: var(--fg); border: 1px solid var(--bd); border-radius: 6px; padding: 8px 10px; font-size: 12.5px; cursor: pointer; font-weight: 500; }
  button:hover { background: #26324a; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; grid-column: span 2; }
  button.primary:hover { filter: brightness(1.08); }
  #toast { font-size: 12px; color: var(--ok); min-height: 16px; text-align: center; }
</style>
<body>
<header>
  <b>Frame Tint v2</b>
  <span class="pill" id="m">loading...</span>
  <span class="pill" id="rem">PC: --</span>
  <span id="s">connecting...</span>
</header>
<div class="wrap">
  <div class="preview"><img src="/stream" alt="Frame Tint live preview"></div>
  <div class="panel">
    <h3>Model</h3>
    <div class="row">
      <select id="model"></select>
    </div>

    <h3>Color &amp; Contrast</h3>
    <div class="row">
      <label>Vivid (saturation) <span id="v_vivid">1.90</span></label>
      <input id="vivid" type="range" min="0.5" max="3.5" step="0.05" value="1.9">
    </div>
    <div class="row">
      <label>White Balance (anti-sepia) <span id="v_balance">0.75</span></label>
      <input id="balance" type="range" min="0" max="1" step="0.05" value="0.75">
    </div>
    <div class="row">
      <label>Contrast (CLAHE) <span id="v_contrast">1.00</span></label>
      <input id="contrast" type="range" min="0" max="1" step="0.05" value="1">
    </div>
    <div class="row">
      <label>Steady (higher = faster response) <span id="v_steady">0.20</span></label>
      <input id="steady" type="range" min="0.05" max="1" step="0.05" value="0.2">
    </div>

    <h3>Options</h3>
    <div class="toggles">
      <label class="chk"><input type="checkbox" id="remote"> PC GPU Offload</label>
      <label class="chk"><input type="checkbox" id="fovea"> Eye Fovea</label>
      <label class="chk"><input type="checkbox" id="solid"> Solid Chroma</label>
      <label class="chk"><input type="checkbox" id="model_contrast"> Model Contrast</label>
      <label class="chk"><input type="checkbox" id="degrain"> Degrain</label>
      <label class="chk"><input type="checkbox" id="sharp"> Sharp Upsize</label>
    </div>

    <h3>Presets</h3>
    <div class="btns">
      <button onclick="preset({vivid:1.8,balance:0.75,contrast:1,steady:0.25})">Natural</button>
      <button onclick="preset({vivid:2.5,balance:0.65,contrast:1,steady:0.4})">Vivid &amp; Snappy</button>
      <button onclick="preset({vivid:1.6,balance:0.9,contrast:1,steady:0.2})">Zero Sepia</button>
      <button onclick="preset({vivid:1.8,balance:0.5,contrast:0.8,steady:0.15})">Calm / Steady</button>
      <button class="primary" onclick="saveConfig()">Save Settings to frametint.conf</button>
    </div>
    <div id="toast"></div>
  </div>
</div>
<script>
const sliders = ['vivid', 'balance', 'contrast', 'steady'];
const checks = ['remote', 'fovea', 'solid', 'model_contrast', 'degrain', 'sharp'];
let timer = null;

function showToast(msg, isErr) {
  const el = document.getElementById('toast');
  el.style.color = isErr ? '#f87171' : '#38c172';
  el.textContent = msg;
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.textContent = ''; }, 3000);
}

function applyUI(t) {
  sliders.forEach(k => {
    if (k in t) {
      document.getElementById(k).value = t[k];
      document.getElementById('v_' + k).textContent = Number(t[k]).toFixed(2);
    }
  });
  checks.forEach(k => { if (k in t) document.getElementById(k).checked = !!t[k]; });
  if (t.model) document.getElementById('model').value = t.model;
}

async function sendSet(params) {
  const r = await fetch('/set', {method: 'POST', body: new URLSearchParams(params)});
  if (!r.ok) { showToast('Not changed (' + r.status + ')', true); return; }
  applyUI(await r.json());
}

function preset(p) { sendSet(p); showToast('Preset applied'); }

async function saveConfig() {
  const r = await fetch('/save', {method: 'POST'});
  if (!r.ok) { showToast('Could not save config', true); return; }
  const j = await r.json();
  showToast(j.ok ? 'Saved to frametint.conf' : ('Error: ' + j.error), !j.ok);
}

async function init() {
  const [mResp, tResp] = await Promise.all([fetch('/models'), fetch('/tune')]);
  const models = await mResp.json();
  const sel = document.getElementById('model');
  sel.replaceChildren(...models.map(f => new Option(f, f)));
  const tune = await tResp.json();
  applyUI(tune);
  const need = {remote: 'Set FT_REMOTE in frametint.conf and restart', fovea: 'Set FT_FOVEA=1 in frametint.conf and restart'};
  Object.keys(need).forEach(k => {
    if ((tune.available || {})[k] === false) {
      const el = document.getElementById(k);
      el.disabled = true; el.parentElement.title = need[k]; el.parentElement.style.opacity = .5;
    }
  });

  sliders.forEach(k => {
    const el = document.getElementById(k);
    el.addEventListener('input', () => {
      document.getElementById('v_' + k).textContent = Number(el.value).toFixed(2);
      clearTimeout(timer);
      timer = setTimeout(() => sendSet({[k]: el.value}), 80);
    });
  });
  checks.forEach(k => {
    document.getElementById(k).addEventListener('change', e => sendSet({[k]: e.target.checked ? '1' : '0'}));
  });
  sel.addEventListener('change', e => {
    sendSet({model: e.target.value});
    showToast('Loading ' + e.target.value + '...');
  });
}
init();

setInterval(async () => {
  try {
    const r = await (await fetch('/stats')).json();
    document.getElementById('m').textContent = (r.model || 'model') + (r.gpu_compose ? ' | GPU compose' : ' | CPU compose');
    const rem = document.getElementById('rem');
    rem.textContent = 'PC: ' + (r.remote || 'off');
    rem.className = 'pill' + ((r.remote || '').startsWith('PC:') ? ' ok' : '');
    const el = document.getElementById('s');
    if (r.problem) { el.textContent = 'PROBLEM: ' + r.problem; return; }
    if (r.paused) { el.textContent = 'switched off in the headset'; return; }
    if (r.age < 0) { el.textContent = 'waiting for camera...'; return; }
    if (r.age > 1.5) { el.textContent = 'camera paused (' + r.age.toFixed(0) + ' s): headset not worn'; return; }
    const diag = r.delivery ? (' | p95 ' + r.delivery.p95_gap_ms + ' ms, submit ' + r.delivery.submit_ms + ' ms, swap ' + r.delivery.swap_ms + ' ms') : '';
    el.textContent =
      'cam ' + r.cam_fps.toFixed(0) + ' fps | colors ' + r.ans_fps.toFixed(1) + '/s (' + r.model_ms.toFixed(0) + ' ms' + (r.resting ? ', resting' : '') + ')' +
      ' | mem ' + (r.memory < 0 ? 'off' : r.memory + '%') +
      ' | things ' + (r.things < 0 ? 'off' : r.things + ' (' + r.things_ms.toFixed(0) + ' ms)') +
      ' | ' + r.disp + diag;
  } catch (e) {}
}, 1000);
</script>
</body>"""


LOCKED = b"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frame Tint</title><body style="background:#0b0d10;color:#e8ecf1;font:16px/1.5 system-ui;padding:24px;max-width:36em">
<h3>This page shows your room, so it needs a key</h3>
<p>Open the address with <code>?key=...</code> that Frame Tint shows in its SteamVR dashboard panel, in its log
(<code>~/.local/state/frametint/frametint.log</code>) and in <code>~/.config/frametint/web-key</code>. This browser then remembers it.</p>"""


def is_private_client(addr: str) -> bool:
    """Localhost or a private home network."""
    try:
        ip = ipaddress.ip_address(addr)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def is_local_host_header(host: str | None) -> bool:
    """True for names only a home network resolves (IP addresses, "frame", "frame.local"...).

    A public name here means a website pointed its own domain at the headset to get around the browser's same-origin rule.
    """
    if not host:
        return False
    name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    name = name.strip("[]").lower().rstrip(".")
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return "." not in name or name.endswith((".local", ".lan", ".home", ".internal", ".home.arpa", ".localdomain"))


def load_web_key(setting: str, path: str) -> str:
    """The key other devices need: FT_WEB_KEY, or one made once and kept in `path`. "" means no key is required."""
    if setting:
        return "" if setting.lower() in ("off", "none", "0") else setting
    try:
        with open(path, "r", encoding="ascii") as f:
            key = f.read().strip()
        if len(key) >= 8:
            return key
    except (OSError, UnicodeDecodeError):
        pass
    key = "".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(10))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key + "\n")
    return key


def web_url(port: int, key: str) -> str:
    return f"http://{socket.gethostname()}:{port}/" + (f"?key={key}" if key else "")


def list_color_models(models_dir: str) -> list[str]:
    if not os.path.isdir(models_dir):
        return []
    return sorted(f for f in os.listdir(models_dir) if f.endswith((".onnx", ".mnn")) and not any(k in f.lower() for k in ("fastsam", "edgesam")))


def save_tune_to_conf(tune_snap: dict, conf_path: str) -> None:
    folder = os.path.dirname(conf_path)
    os.makedirs(folder, exist_ok=True)
    mapping = {
        "FT_VIVID": f"{tune_snap['vivid']:.2f}",
        "FT_BALANCE": f"{tune_snap['balance']:.2f}",
        "FT_CONTRAST": f"{tune_snap['contrast']:.2f}",
        "FT_STEADY": f"{tune_snap['steady']:.2f}",
        "FT_SOLID": "1" if tune_snap["solid"] else "0",
        "FT_MODEL_CONTRAST": "1" if tune_snap["model_contrast"] else "0",
        "FT_DEGRAIN": "1" if tune_snap["degrain"] else "0",
        "FT_SHARP": "1" if tune_snap["sharp"] else "0",
        "FT_MODEL": shlex.quote(str(tune_snap["model"])),  # the launcher reads this file as a shell script
    }
    lines = []
    if os.path.exists(conf_path):
        with open(conf_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    out, seen = [], set()
    for ln in lines:
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            k = s.split("=", 1)[0].strip()
            if k in mapping:
                out.append(f"{k}={mapping[k]}")
                seen.add(k)
                continue
        out.append(ln)
    for k, v in mapping.items():
        if k not in seen:
            out.append(f"{k}={v}")
    # Write beside it and swap, so that a crash cannot leave half a settings file.
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".frametint.conf.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, os.path.realpath(conf_path))
    except BaseException:
        os.unlink(tmp)
        raise


def make_http_server(pipeline, port: int, key: str = "", bind: str = "0.0.0.0") -> ThreadingHTTPServer:
    models_dir = os.path.join(pipeline.cfg.root, "models")
    conf_path = os.path.expanduser("~/.config/frametint/frametint.conf")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, ctype: str, status: int = 200, extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_json(self, obj, status: int = 200) -> None:
            self._send(json.dumps(obj).encode("utf-8"), "application/json", status)

        def _refusal(self) -> str | None:
            """Why this request must not be answered, or None."""
            if not is_private_client(self.client_address[0]):
                return "only for devices on your own network"
            host = self.headers.get("Host")
            if not is_local_host_header(host):
                return "unexpected host name"
            # Another website in the same browser must neither change settings nor embed the camera picture.
            origin = self.headers.get("Origin")
            if origin is not None and urlparse(origin).netloc != host:
                return "request from another website"
            following_link = self.headers.get("Sec-Fetch-Mode") == "navigate" and urlparse(self.path).path == "/"
            if self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site") and not following_link:
                return "request from another website"
            return None

        def _has_key(self) -> bool:
            if not key or ipaddress.ip_address(self.client_address[0]).is_loopback:
                return True
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get("Cookie", ""))
            except Exception:
                pass
            given = [cookie["ftkey"].value] if "ftkey" in cookie else []
            given += parse_qs(urlparse(self.path).query).get("key", [])
            return any(hmac.compare_digest(g.encode(), key.encode()) for g in given)

        def _handle(self, params: dict[str, list[str]] | None) -> None:
            """params: the form of a POST, None for a GET."""
            why = self._refusal()
            if why:
                self._send_json({"error": why}, 403)
                return
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if not self._has_key():
                if url.path == "/":
                    self._send(LOCKED, "text/html", 401)
                else:
                    self._send_json({"error": "key needed"}, 401)
                return
            if url.path == "/":
                extra = {}
                if key and query.get("key"):
                    extra["Set-Cookie"] = f"ftkey={key}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Strict"
                self._send(PAGE, "text/html", 200, extra)
            elif url.path == "/models":
                self._send_json(list_color_models(models_dir))
            elif url.path == "/tune":
                self._send_json(pipeline.tune.snapshot() | {"available": pipeline.available()})
            elif url.path == "/set":
                try:
                    self._send_json(pipeline.tune.apply_query(query if params is None else params, models_dir))
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
            elif url.path == "/save":
                try:
                    save_tune_to_conf(pipeline.tune.snapshot(), conf_path)
                    self._send_json({"ok": True})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
            elif url.path == "/stats":
                self._send_json(pipeline.stats_dict())
            elif url.path == "/stream":
                self._stream()
            else:
                self._send_json({"error": "not found"}, 404)

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=ft")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_n = 0
            pipeline.add_viewer(1)
            try:
                while not pipeline.procs.stop_event.is_set():
                    jpg, last_n = pipeline.wait_jpeg(last_n, timeout=5.0)
                    if jpg is None:
                        continue
                    header = b"--ft\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n"
                    self.wfile.write(header + jpg + b"\r\n")
            except OSError:
                pass
            finally:
                pipeline.add_viewer(-1)

        def do_GET(self) -> None:
            self._handle(None)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 <= n <= 10_000:
                self._send_json({"error": "too long"}, 413)
                return
            self._handle(parse_qs(self.rfile.read(n).decode("utf-8", "replace")))

    return ThreadingHTTPServer((bind, port), Handler)
