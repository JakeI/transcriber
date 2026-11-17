#!/usr/bin/env python3
"""Local progress dashboard. Also usable separately with ./run.sh --monitor."""

from __future__ import annotations

import argparse
import html
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import status

STYLE = """
:root{color-scheme:light dark;--bg:#f3f5f9;--card:#fff;--ink:#1e293b;--muted:#58677c;--line:#dce2ec;--accent:#2563eb}
*{box-sizing:border-box}body{font:15px system-ui,sans-serif;background:var(--bg);color:var(--ink);margin:0;padding:24px}
main{max-width:1120px;margin:auto}h1{font-size:24px;margin:0}h2{font-size:18px;margin:0 0 12px}h3{font-size:15px;margin:16px 0 6px}
p{margin:8px 0}.muted,small,dt{color:var(--muted)}header,.row{display:flex;justify-content:space-between;gap:16px;align-items:center}
header{margin-bottom:22px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin:16px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;min-width:0;margin-bottom:16px}
.grid .card{margin:0}.metric{font-size:28px;font-weight:650}.badge{border:1px solid var(--line);padding:4px 10px;border-radius:20px;font-size:13px}
.running{color:#1d4ed8}.failed,.error{color:#b91c1c}.done,.finished{color:#15803d}.interrupted{color:#a16207}
progress{width:100%;height:16px;accent-color:var(--accent);margin:10px 0 4px}
.file{font-weight:600;overflow-wrap:anywhere}code,pre{font-size:13px;overflow-wrap:anywhere}pre{white-space:pre-wrap}
.errors{border-color:#e9a3a3;background:#fff3f3}.errors pre{color:#8d1616;max-height:300px;overflow:auto}
dl{display:grid;grid-template-columns:auto 1fr;gap:5px 16px;font-size:13px}dd{margin:0;overflow-wrap:anywhere}
.spark{width:100%;height:46px;display:block;margin:8px 0}.spark polyline{fill:none;stroke:var(--accent);stroke-width:2}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{text-align:left;padding:8px 4px;border-bottom:1px solid var(--line)}
td:first-child{overflow-wrap:anywhere}.scroll{overflow:auto}a{color:var(--accent)}footer{font-size:12px;color:var(--muted)}
#connection:empty{display:none}#connection{padding:12px;border:1px solid #e9a3a3;margin-bottom:12px}
@media(prefers-color-scheme:dark){:root{--bg:#111827;--card:#1b2535;--ink:#e2e8f0;--muted:#a5b4ca;--line:#344157;--accent:#60a5fa}
.errors{background:#351d25}.errors pre,.failed,.error{color:#fda4af}.running{color:#93c5fd}.done,.finished{color:#86efac}}
@media(max-width:600px){body{padding:12px}.card{padding:14px}header{align-items:flex-start}}
"""

SCRIPT = """
const dashboard = document.getElementById('dashboard');
const connection = document.getElementById('connection');
let detailsState = new Map();
try {
  detailsState = new Map(JSON.parse(sessionStorage.getItem('transcriber-details') || '[]'));
} catch (_) {} // live-update preservation still works if storage is unavailable
function saveDetails() {
  try { sessionStorage.setItem('transcriber-details', JSON.stringify([...detailsState])); }
  catch (_) {}
}
function restoreDetails() {
  dashboard.querySelectorAll('details[id]').forEach(el => {
    if (detailsState.has(el.id)) el.open = detailsState.get(el.id);
  });
}
dashboard.addEventListener('toggle', event => {
  if (event.target.tagName === 'DETAILS' && event.target.id) {
    detailsState.set(event.target.id, event.target.open);
    saveDetails();
  }
}, true);
restoreDetails();
function updateView(view) {
  dashboard.querySelectorAll('details[id]').forEach(el => detailsState.set(el.id, el.open));
  saveDetails();
  dashboard.innerHTML = view;
  restoreDetails();
}
if (dashboard.dataset.final !== 'true') {
  const stream = new EventSource('/events');
  stream.onmessage = event => {
    const update = JSON.parse(event.data);
    updateView(update.html);
    connection.textContent = '';
    if (update.final) {
      dashboard.dataset.final = 'true';
      stream.close(); // retain the final view; do not retry after shutdown
    }
  };
  stream.onerror = () => {
    if (dashboard.dataset.final !== 'true')
      connection.textContent =
        'Connection lost before a final result was received. Last received status remains below. Use ./run.sh --status or ./run.sh --monitor for the saved result.';
  };
}
"""


def esc(value) -> str:
    return html.escape(str(value if value is not None else "—"))


def duration(value) -> str:
    if value is None:
        return "not yet known"
    seconds = max(0, int(value))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes:02d}m {seconds:02d}s" if hours else f"{minutes}m {seconds:02d}s"


def memory(value) -> str:
    if value is None:
        return "—"
    return f"{value / 1024**3:.2f} GiB" if value >= 1024**3 else f"{value / 1024**2:.0f} MiB"


def percent(value, unknown: str = "not yet known") -> str:
    return f"{float(value):.1f}%" if value is not None else unknown


def bar(value, label: str, animated: bool = False) -> str:
    """A progress bar; animated (indeterminate) only while work is in flight."""
    if animated:
        return f'<progress max="100" aria-label="{esc(label)}"></progress>'
    shown = 0.0 if value is None else value
    return (f'<progress max="100" value="{max(0, min(100, float(shown))):.1f}"'
            f' aria-label="{esc(label)}"></progress>')


def sparkline(history: list[dict], key: str, label: str) -> str:
    values = [point[key] for point in history if isinstance(point.get(key), (float, int))]
    if len(values) < 2:
        return '<p class="muted"><small>Collecting usage history…</small></p>'
    ceiling = max(max(values), 1)
    points = " ".join(f"{i * 300 / (len(values)-1):.1f},{44 - value / ceiling * 40:.1f}"
                      for i, value in enumerate(values))
    return (f'<svg class="spark" viewBox="0 0 300 48" preserveAspectRatio="none" '
            f'role="img" aria-label="{esc(label)}"><polyline points="{points}"/></svg>')


def details(entries) -> str:
    return "<dl>" + "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>"
                            for k, v in entries if v is not None) + "</dl>"


def render_view(data: dict) -> str:
    data = status.snapshot(data)
    run = data.get("run", {})
    state = run.get("state", "no run recorded yet")
    sections = [
        f'<header><div><h1>Transcriber status</h1><p class="muted">'
        f'{esc(run.get("host", "Local pipeline"))} · {esc(run.get("step", "idle"))}'
        f'</p></div><span class="badge {esc(state)}">{esc(state)}</span></header>'
    ]
    if state in ("finished", "failed", "interrupted"):
        sections.append(
            f'<section class="card outcome {esc(state)}" role="status">'
            f'<strong>{esc(run.get("reason") or ("Completed successfully" if state == "finished" else state.title()))}</strong>'
            f'<p>Finished {esc(run.get("finished"))} · Exit code {esc(run.get("exit"))}</p></section>')
    if state == "running" and data.get("heartbeat_at") and time.time() - data["heartbeat_at"] > 10:
        sections.append('<p class="error">No recent heartbeat — the run may have stopped unexpectedly.</p>')
    parallel = run.get("parallel") or []
    parallel_note = (f'<p>Running in parallel: <strong>{esc(" + ".join(parallel))}</strong></p>'
                     if len(parallel) > 1 else "")
    sections.append(
        '<section class="card"><div class="row"><h2>Overall progress</h2>'
        f'<strong>{percent(run.get("progress_percent"))}</strong></div>'
        + bar(run.get("progress_percent"), "Overall progress",
              animated=state == "running" and run.get("progress_percent") is None)
        + parallel_note
        + '<p class="muted"><small>Steps are equally weighted; transcription uses audio duration, '
        'summaries use transcript size; cleanup counts recordings. Estimates are not guarantees.</small></p>'
        + f'<p>Elapsed <strong>{duration(run.get("elapsed_seconds"))}</strong> · '
        f'remaining ≈ <strong>{duration(run.get("eta_seconds"))}</strong></p>'
        '<details id="run-details"><summary>Run details</summary>'
        + details([("Started", run.get("started")), ("Finished", run.get("finished")),
                   ("Transcription", " / ".join(str(run.get(k) or "—") for k in ("engine", "transcription_model"))),
                   ("Summary model", run.get("summary_model")),
                   ("Runner PID / child PID", f'{run.get("pid", "—")} / {run.get("child_pid", "—")}'),
                   ("Children (PIDs)", ", ".join(f'{name} {pid}' for name, pid in
                                                 (run.get("child_pids") or {}).items()) or None),
                   ("Priority (nice)", run.get("nice") if run.get("nice") is not None else None),
                   ("Log file", run.get("log_file")), ("Exit code", run.get("exit"))])
        + '</details></section>')
    resource_position = len(sections)
    for step in run.get("steps", ["transcribe", "summarize", "cleanup"]):
        info = data.get(step)
        if not isinstance(info, dict):
            continue
        completed = info.get("completed", info.get("done", 0) + info.get("failed", 0))
        counts = (f'{info.get("recycled", 0)} recycled · {info.get("kept", 0)} kept'
                  if step == "cleanup" else
                  f'{esc(info.get("written", info.get("done", 0)))} notes written')
        sections.append(
            f'<section class="card"><div class="row"><h2>{esc(step.title())}</h2>'
            f'<span class="badge {esc(info.get("state"))}">{esc(info.get("state"))}</span>'
            + ('<span class="badge running">in parallel</span>'
               if info.get("state") == "running" and len(parallel) > 1 else "")
            + '</div>'
            + bar(info.get("progress_percent"), f"{step} queue progress",
                  animated=info.get("state") == "running"
                  and info.get("progress_percent") is None)
            + f'<p>{esc(completed)} / {esc(info.get("total"))} inputs processed · '
            f'{counts} · '
            f'<span class="{"failed" if info.get("failed") else ""}">{info.get("failed", 0)} failed</span>'
            f' · {percent(info.get("progress_percent"))}</p>'
            f'<p class="muted">Elapsed {duration(info.get("elapsed_seconds"))} · '
            f'remaining ≈ {duration(info.get("eta_seconds"))}</p>')
        if info.get("state") == "pending":
            sections.append('<p class="muted">Waiting to start — the bar fills once this step runs.</p>')
        if step == "summarize":
            model = info.get("model") or run.get("summary_model") or (info.get("item") or {}).get("model")
            sections.append(f'<p class="summary-model">Summary model: <code>{esc(model)}</code></p>')
        if step == "cleanup":
            # Per-source retention: only highlight the split when sources differ.
            cutoffs = {key: value for key, value in (info.get("cutoffs") or {}).items()
                       if value != info.get("cutoff")}
            per_source = "; ".join(f"{key}: {value}" for key, value in sorted(cutoffs.items()))
            sections.append(
                '<p>Windows Recycle Bin for folders, verified delete for the voice '
                'recorder (removable media has no Recycle Bin) · requires verified '
                'age, transcript times/name, SHA-256 and linked summaries.</p>'
                + details([("Older than", info.get("cutoff")),
                           ("Per-source cutoffs", per_source),
                           ("Audio recycled", memory(info.get("bytes_recycled", 0)))]))
        if info.get("reason"):
            sections.append(f'<p class="muted">{esc(info["reason"])}</p>')
        item = info.get("item") or {}
        if item:
            measured = item.get("phase_progress")
            learned = "previous successful" in item.get("estimate_basis", "")
            current_progress = item.get("progress_percent") if learned or measured is not None else None
            sections.append(
                f'<h3 class="file">{esc(item["name"])}</h3>'
                f'<p>{esc(item.get("phase"))}</p>'
                + bar(current_progress, "Current file progress",
                      animated=info.get("state") == "running"
                      and current_progress is None)
                + details([
                    ("File progress", percent(current_progress) if current_progress is not None
                     else "waiting — server/model has no progress counter"),
                    ("File elapsed", duration(item.get("elapsed_seconds"))),
                    ("Phase elapsed", duration(item.get("phase_elapsed_seconds"))),
                    ("File remaining (estimated)", duration(item.get("eta_seconds"))),
                    ("Estimate basis", item.get("estimate_basis")),
                    ("Audio position", f'{duration(item.get("audio_position_seconds"))} / '
                     f'{duration(item.get("audio_seconds"))}' if item.get("audio_seconds") else None),
                    ("Segments", item.get("segments")),
                    ("Speaker windows", f'{item.get("windows_done", 0)} / {item["windows_total"]}'
                     if item.get("windows_total") is not None else None),
                    ("Speakers", item.get("speakers")), ("Timing", item.get("timing")),
                    ("Language", item.get("detected_language")),
                    ("OpenCode session", item.get("session_id")),
                    ("Model steps", item.get("model_steps")),
                    ("Tokens (input / output)", f'{item["tokens"].get("input", 0)} / '
                     f'{item["tokens"].get("output", 0)}' if item.get("tokens") else None),
                    ("Last tool", item.get("last_tool")),
                    ("Agent", item.get("agent")), ("Output", item.get("output")),
                    ("Recording", item.get("recording")),
                    ("Verified transcript", item.get("transcript")),
                    ("Linked summaries", ", ".join(item["summaries"]) if item.get("summaries") else None),
                    ("SHA-256 verified", item.get("sha256_verified")),
                    ("Bytes hashed", item.get("bytes_hashed")),
                ]))
        elif info.get("current"):
            sections.append(f'<p class="file">{esc(info["current"])}</p>')
        elif info.get("phase") and info.get("state") == "running":
            sections.append(f'<p>{esc(info["phase"])}</p>')
        if info.get("last_item"):
            last = info["last_item"]
            sections.append(f'<p>Last active file: <span class="file">{esc(last.get("name"))}</span>'
                            f' · phase: {esc(last.get("phase"))}</p>')
        if step == "cleanup" and info.get("decisions"):
            sections.append(
                '<details id="cleanup-decisions"><summary>Recording cleanup decisions</summary>'
                '<div class="scroll"><table><tr><th>Recording</th><th>Action</th>'
                '<th>Why / matching notes</th></tr>')
            for decision in info["decisions"]:
                proof = []
                if decision.get("transcript"):
                    proof.append(decision["transcript"])
                proof.extend(decision.get("summaries", []))
                sections.append(
                    f'<tr><td>{esc(decision["file"])}</td><td>{esc(decision["action"])}</td>'
                    f'<td>{esc(decision["reason"])}'
                    + ("<br><small>" + "<br>".join(esc(name) for name in proof) + "</small>" if proof else "")
                    + "</td></tr>")
            sections.append("</table></div></details>")
        elif info.get("items"):
            sections.append(f'<details id="{esc(step)}-files"><summary>Recent files</summary><div class="scroll"><table>'
                            '<tr><th>Input</th><th>State</th><th>Time</th><th>Notes</th></tr>')
            for entry in reversed(info["items"][-20:]):
                sections.append(f'<tr><td>{esc(entry["name"])}</td><td>{esc(entry["state"])}</td>'
                                f'<td>{duration(entry.get("elapsed_seconds"))}</td>'
                                f'<td>{entry.get("written", 0)}</td></tr>')
            sections.append('</table></div></details>')
        sections.append('</section>')
    resources = data.get("resources", {})
    process = resources.get("process", {})
    system = resources.get("system", {})
    history = resources.get("history", [])
    sections.insert(resource_position,
        '<h2>CPU &amp; RAM</h2><div class="grid"><section class="card"><h3>Pipeline CPU</h3>'
        f'<div class="metric">{percent(process.get("cpu_percent"))}</div>'
        + bar(process.get("cpu_capacity_percent"), "Pipeline CPU capacity")
        + f'<p class="muted">100% = one core · {resources.get("cpu_count", "—")} logical cores</p>'
        + sparkline(history, "cpu_percent", "Recent pipeline CPU usage")
        + f'<small>Peak {percent(resources.get("peak_cpu_percent"))} · '
        f'{process.get("process_count", "—")} processes · {process.get("threads", "—")} threads</small></section>'
        '<section class="card"><h3>Pipeline RAM</h3>'
        f'<div class="metric">{memory(process.get("rss_bytes"))}</div>'
        + bar(process.get("memory_percent"), "Pipeline share of system RAM")
        + sparkline(history, "rss_bytes", "Recent pipeline RAM usage")
        + f'<small>Peak {memory(resources.get("peak_rss_bytes"))} · summed resident memory</small></section>'
        '<section class="card"><h3>Linux / WSL host</h3>'
        f'<p>CPU <strong>{percent(system.get("cpu_percent"))}</strong></p>'
        + bar(system.get("cpu_percent"), "Host CPU usage")
        + f'<p>{"WSL VM RAM" if system.get("memory_source") == "windows-host" else "RAM"}'
          f' <strong>{memory(system.get("memory_used_bytes"))} / '
          f'{memory(system.get("memory_total_bytes"))}</strong></p>'
        + bar(system.get("memory_percent"), "RAM usage")
        + (f'<p>Host RAM (Windows) <strong>{memory(system.get("host_memory_total_bytes"))}</strong></p>'
           if system.get("memory_source") == "windows-host" else
           '<p class="muted">Host RAM (Windows): not available — '
           'showing the WSL VM limit instead.</p>'
           if system.get("memory_source") == "wsl-vm" else "")
        + f'<small>Available {memory(system.get("memory_available_bytes"))}'
          + (f' · percentages relative to the WSL VM'
             if system.get("memory_source") == "windows-host" else "")
          + '</small></section></div>'
        f'<p class="muted"><small>{esc(resources.get("scope", "Resource samples appear while the runner is active."))}</small></p>')
    errors = []
    if run.get("error"):
        errors.append(f'<p>{esc(run["error"])}</p>')
    for step in ("transcribe", "summarize", "cleanup"):
        info = data.get(step, {})
        if info.get("error"):
            errors.append(f'<p><strong>{step}</strong></p><pre>{esc(info["error"])}</pre>')
        for entry in info.get("errors", []):
            errors.append(f'<p><strong>{step}: {esc(entry.get("item"))}</strong> '
                          f'<small>{esc(entry.get("time"))}</small></p><pre>{esc(entry.get("error"))}</pre>')
        if info.get("output_tail"):
            errors.append(f'<pre>{esc(chr(10).join(info["output_tail"]))}</pre>')
    if errors:
        sections.append('<section class="card errors"><h2>Errors / diagnostics</h2>'
                        + "".join(errors)
                        + '<p>Debug: <code>./run.sh --verbose --log-file /tmp/opencode/transcriber-debug.log</code></p></section>')
    updates = ("final result" if state in ("finished", "failed", "interrupted")
               else "live updates every 2 s")
    sections.append(f'<footer>Updated {esc(data.get("updated"))} · {updates} · '
                    '<a href="/status.json">status.json</a></footer>')
    return "".join(sections)


def render_html(data: dict, path: str, *, stop_when_finished: bool = False) -> str:
    final = stop_when_finished and data.get("run", {}).get("state") in ("finished", "failed", "interrupted")
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Transcriber status</title><style>' + STYLE + '</style></head>'
            '<body><main><div id="connection" role="status"></div>'
            f'<div id="dashboard" data-final="{str(final).lower()}">'
            + render_view(data) + '</div><footer>' + esc(path) + '</footer></main>'
            '<script>' + SCRIPT + '</script></body></html>')


class HTTPServer(ThreadingHTTPServer):
    """Wake live streams for the terminal update and drain them before closing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.condition = threading.Condition()
        self.clients = set()
        self.pending_final = set()
        self.revision = 0
        self.closing = False
        self.stop_when_finished = False
        self.finalizing = False
        self.delivered_final = False
        self.last_page_at = None

    def publish_final(self, timeout: float = 3) -> None:
        with self.condition:
            self.finalizing = True
            self.pending_final = set(self.clients)
            # Allow a just-opened page to finish connecting its event stream.
            connecting = self.last_page_at is not None and time.monotonic() - self.last_page_at < 3
            self.revision += 1
            self.condition.notify_all()
            self.condition.wait_for(
                lambda: not self.pending_final and (not connecting or self.delivered_final),
                timeout=timeout)

    def shutdown(self) -> None:
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        super().shutdown()


class Handler(BaseHTTPRequestHandler):
    status_path: str = ""

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        if route == "/events":
            self.stream_updates()
            return
        data = self.read_status()
        if route == "/status.json":
            body, content_type = json.dumps(data, indent=2, ensure_ascii=False), "application/json"
        elif route == "/view":
            body, content_type = render_view(data), "text/html; charset=utf-8"
        elif route in ("/", "/index.html"):
            with self.server.condition:
                self.server.last_page_at = time.monotonic()
            body = render_html(data, self.status_path,
                               stop_when_finished=self.server.stop_when_finished)
            content_type = "text/html; charset=utf-8"
        elif route == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        else:
            self.send_error(404)
            return
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def read_status(self) -> dict:
        return status.snapshot(status.read(Path(self.status_path) if self.status_path else None))

    def stream_updates(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.connection.settimeout(3)
        client = object()
        server = self.server
        with server.condition:
            server.clients.add(client)
            if server.finalizing:
                server.pending_final.add(client)
        try:
            while True:
                with server.condition:
                    revision = server.revision
                data = self.read_status()
                final = server.stop_when_finished and data.get("run", {}).get("state") in (
                    "finished", "failed", "interrupted")
                payload = json.dumps({"html": render_view(data), "final": final},
                                     ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
                if final:
                    with server.condition:
                        server.delivered_final = True
                if final or server.closing:
                    break
                with server.condition:
                    server.condition.wait_for(
                        lambda: server.revision != revision or server.closing,
                        timeout=2)
        except (OSError, TimeoutError):
            pass  # tab closed, or a client stopped reading
        finally:
            with server.condition:
                server.clients.discard(client)
                server.pending_final.discard(client)
                server.condition.notify_all()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def main(argv: list[str] | None = None) -> int:
    from config import ConfigError, configured_environment
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="use this YAML configuration file")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)
    try:
        with configured_environment(args.config):
            return _main(args)
    except ConfigError as exc:
        parser.error(f"configuration: {exc}")


def _main(args: argparse.Namespace) -> int:
    if args.port is None:
        args.port = int(os.environ.get("TRANSCRIBER_MONITOR_PORT", "8765"))
    if not 0 <= args.port <= 65535:
        raise ValueError("monitor port must be between 0 and 65535")
    Handler.status_path = str(status.status_file())
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"http://localhost:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
