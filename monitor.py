#!/usr/bin/env python3
"""Tiny local website showing the transcriber monitoring status.

Serves two pages from the status file (written by status.py during runs):

- `/`          a small HTML overview (auto-refreshing, no dependencies)
- `/status.json` the raw JSON, for scripts

`run.py` starts this website automatically for the duration of a run
(unless `--no-monitor`); `./run.sh --monitor [--port N]` or
`python monitor.py [--port N]` serve it standalone.
"""

from __future__ import annotations

import argparse
import html
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

import status

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Transcriber status</title>
<meta http-equiv="refresh" content="10">
<style>
  body {{ font-family: system-ui, sans-serif; margin: 1.5rem; color: #222; }}
  h1 {{ font-size: 1.4rem; }}
  h2 {{ font-size: 1.05rem; margin-bottom: .2rem; }}
  table {{ border-collapse: collapse; margin-bottom: 1rem; }}
  td, th {{ border: 1px solid #bbb; padding: .3rem .7rem; text-align: left; }}
  code {{ background: #f4f4f4; padding: .1rem .3rem; }}
  .running {{ color: #1a7f37; font-weight: bold; }}
  .failed  {{ color: #c0392b; font-weight: bold; }}
  .pending, .done {{ color: #555; }}
  .errors {{ border-left: 4px solid #c0392b; background: #fdeceb;
            padding: .5rem .8rem; margin: .5rem 0; }}
  .errors pre {{ white-space: pre-wrap; margin: .2rem 0; font-size: .9em; }}
  .hint {{ color: #555; }}
</style>
</head>
<body>
<h1>Transcriber status</h1>
<p>Last update: <code>{updated}</code> &middot; status file:
<code>{path}</code></p>
{run_section}
{steps}
{errors}
<p>Raw data: <a href="/status.json">/status.json</a> &middot;
page refreshes every 10&nbsp;s.</p>
</body>
</html>
"""

ROW = ("<tr><td>{name}</td><td class=\"{cls}\">{state}</td>"
       "<td>{progress}</td><td>{current}</td></tr>")

ERROR_BOX = """<h2>Errors</h2>
<div class="errors">
{entries}
</div>
<p class="hint">Debug with: <code>{hint}</code></p>"""


def _cls(state: str) -> str:
    return {"running": "running", "failed": "failed"}.get(state, "pending")


def render_html(data: dict, path: str) -> str:
    run = data.get("run", {}) if isinstance(data, dict) else {}
    state = str(run.get("state", "no run recorded yet"))
    run_rows = [ROW.format(
        name="run", cls=_cls(state), state=html.escape(state),
        progress=html.escape(
            f"step: {run.get('step', '-')}, exit: {run.get('exit', '-')}"),
        current=html.escape(
            f"started: {run.get('started', '-')}"
            f"{', finished: ' + str(run['finished']) if run.get('finished') else ''}"))]
    sections = [
        "<h2>Run</h2><table><tr><th>Part</th><th>State</th>"
        "<th>Progress</th><th>Times</th></tr>" + "\n".join(run_rows) +
        "</table>"]
    step_sections: list[str] = []
    error_entries: list[str] = []
    for step in ("transcribe", "summarize"):
        info = data.get(step) if isinstance(data, dict) else None
        if not isinstance(info, dict):
            continue
        s_state = str(info.get("state", "?"))
        total = info.get("total")
        progress = f"{info.get('done', 0)}/{total}" if total else str(info.get("done", 0))
        if info.get("failed"):
            progress += f" ({info['failed']} failed)"
        step_sections.append(ROW.format(
            name=html.escape(step), cls=_cls(s_state),
            state=html.escape(s_state), progress=html.escape(progress),
            current=html.escape(str(info.get("current") or "-"))))
        for entry in info.get("errors", []):
            error_entries.append(
                f"<p><strong>{html.escape(str(entry.get('item', '?')))}:"
                f"</strong></p><pre>{html.escape(str(entry.get('error', '?')))}</pre>")
    if step_sections:
        sections.append("<h2>Steps</h2><table><tr><th>Step</th><th>State</th>"
                        "<th>Progress</th><th>Current file</th></tr>"
                        + "\n".join(step_sections) + "</table>")
    if error_entries:
        sections.append(ERROR_BOX.format(
            entries="\n".join(error_entries),
            hint=html.escape("./run.sh --verbose --log-file "
                             "/tmp/opencode/transcriber-debug.log")))
    elif state == "failed":
        sections.append('<p class="hint">The last run failed; '
                        'see the runner output for details.</p>')
    return PAGE.format(updated=html.escape(str(data.get("updated", "-"))),
                       path=html.escape(path),
                       run_section=sections[0], steps="".join(sections[1:]),
                       errors="")


class Handler(BaseHTTPRequestHandler):
    status_path: str = ""

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if self.path.startswith("/status.json"):
            body = json.dumps(status.read(), indent=2, ensure_ascii=False)
            content_type = "application/json"
        elif self.path in ("", "/", "/index.html"):
            body = render_html(status.read(), self.status_path)
            content_type = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass  # keep the console clean


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("TRANSCRIBER_MONITOR_PORT", "8765")))
    args = parser.parse_args()
    Handler.status_path = str(status.status_file())
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"serving {Handler.status_path} on http://localhost:{args.port}/ "
          "(Ctrl-C stops)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
