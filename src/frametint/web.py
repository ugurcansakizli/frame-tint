"""Interactive Web Control Panel, status dashboard, and MJPEG preview server."""

from __future__ import annotations

import ipaddress
import json
import os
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
  const qs = new URLSearchParams(params).toString();
  const r = await fetch('/set?' + qs);
  if (!r.ok) { showToast('Blocked (private LAN only)', true); return; }
  applyUI(await r.json());
}

function preset(p) { sendSet(p); showToast('Preset applied'); }

async function saveConfig() {
  const r = await fetch('/save');
  if (!r.ok) { showToast('Could not save config', true); return; }
  const j = await r.json();
  showToast(j.ok ? 'Saved to frametint.conf' : ('Error: ' + j.error), !j.ok);
}

async function init() {
  const [mResp, tResp] = await Promise.all([fetch('/models'), fetch('/tune')]);
  const models = await mResp.json();
  const sel = document.getElementById('model');
  sel.innerHTML = models.map(f => '<option value="' + f + '">' + f + '</option>').join('');
  applyUI(await tResp.json());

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
    if (r.age < 0) { el.textContent = 'waiting for camera...'; return; }
    if (r.age > 1.5) { el.textContent = 'camera paused (' + r.age.toFixed(0) + ' s): headset not worn'; return; }
    const diag = r.delivery ? (' | p95 ' + r.delivery.p95_gap_ms + ' ms, submit ' + r.delivery.submit_ms + ' ms') : '';
    el.textContent =
      'cam ' + r.cam_fps.toFixed(0) + ' fps | colors ' + r.ans_fps.toFixed(1) + '/s (' + r.model_ms.toFixed(0) + ' ms)' +
      ' | mem ' + (r.memory < 0 ? 'off' : r.memory + '%') +
      ' | things ' + (r.things < 0 ? 'off' : r.things + ' (' + r.things_ms.toFixed(0) + ' ms)') +
      ' | ' + r.disp + diag;
  } catch (e) {}
}, 1000);
</script>
</body>"""


def is_private_client(addr: str) -> bool:
    """Allow tuning/saving from localhost or private home LAN networks only."""
    try:
        ip = ipaddress.ip_address(addr)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def save_tune_to_conf(tune_snap: dict, conf_path: str) -> None:
    os.makedirs(os.path.dirname(conf_path), exist_ok=True)
    mapping = {
        "FT_VIVID": f"{tune_snap['vivid']:.2f}",
        "FT_BALANCE": f"{tune_snap['balance']:.2f}",
        "FT_CONTRAST": f"{tune_snap['contrast']:.2f}",
        "FT_STEADY": f"{tune_snap['steady']:.2f}",
        "FT_SOLID": "1" if tune_snap["solid"] else "0",
        "FT_MODEL_CONTRAST": "1" if tune_snap["model_contrast"] else "0",
        "FT_DEGRAIN": "1" if tune_snap["degrain"] else "0",
        "FT_SHARP": "1" if tune_snap["sharp"] else "0",
        "FT_MODEL": str(tune_snap["model"]),
    }
    lines = open(conf_path, "r", encoding="utf-8").read().splitlines() if os.path.exists(conf_path) else []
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
    with open(conf_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def make_http_server(pipeline, port: int) -> ThreadingHTTPServer:
    models_dir = os.path.join(pipeline.cfg.root, "models")
    conf_path = os.path.expanduser("~/.config/frametint/frametint.conf")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, obj, status: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(PAGE)))
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/models":
                files = []
                if os.path.isdir(models_dir):
                    files = sorted(
                        f for f in os.listdir(models_dir) if f.endswith((".onnx", ".mnn")) and "fastsam" not in f.lower()
                    )
                self._send_json(files)
            elif self.path == "/tune":
                self._send_json(pipeline.tune.snapshot())
            elif self.path.startswith("/set"):
                if not is_private_client(self.client_address[0]):
                    self._send_json({"error": "forbidden"}, status=403)
                    return
                params = parse_qs(urlparse(self.path).query)
                self._send_json(pipeline.tune.apply_query(params, models_dir))
            elif self.path == "/save":
                if not is_private_client(self.client_address[0]):
                    self._send_json({"error": "forbidden"}, status=403)
                    return
                try:
                    save_tune_to_conf(pipeline.tune.snapshot(), conf_path)
                    self._send_json({"ok": True})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
            elif self.path == "/stats":
                self._send_json(pipeline.stats_dict())
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=ft")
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
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    pipeline.add_viewer(-1)
            else:
                self.send_response(404)
                self.end_headers()

    return ThreadingHTTPServer(("0.0.0.0", port), Handler)
