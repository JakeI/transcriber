#!/usr/bin/env python3
"""Tiny local website showing the transcriber monitoring status.

Serves two pages from the status file (written by status.py during runs):

- `/`          a small HTML overview (auto-refreshing, no dependencies)
- `/status.json` the raw JSON, for scripts

Run with `./run.sh --monitor` (or `python monitor.py [--port N]`) and open
http://localhost:8765.  The server is read-only and binds to localhost only;
it starts even when no run has happened yet (the pages say so).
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
<meta http-equiv="refresh" content="15">
<style>
  body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #222; }}
  h1 {{ font-size: 1.4rem; }}
  table {{ border-collapse: collapse; }}
  td, th {{ border: 1px solid #bbb; padding: .3rem .7rem; text-align: left; }}
  code {{ background: #f4f4f4; padding: .1rem .3rem; }}
  .running {{ color: #1a7f37; font-weight: bold; }}
  .failed  {{ color: #c0392b; font-weight: bold; }}
  .done    {{ color: #555; }}
</style>
</head>
<body>
<h1>Transcriber status</h1>
<p>Last update: <code>{updated}</code></p>
<table>
<tr><th>Part</th><th>State</th><th>Progress</th><th>Current file</th></tr>
{rows}
</table>
<p>Raw data: <a href="/status.json">/status.json</a> &middot;
status file: <code>{path}</code> &middot; page refreshes every 15&nbsp;s.</p>
</body>
</html>
"""

ROW = "<tr><td>{name}</td><td class=\"{cls}\">{state}</td><td>{progress}</td><td>{current}</td></tr>"


def render_html(data: dict, path: str) -> str:
    run = data.get("run", {}) if isinstance(data, dict) else {}
    state = run.get("state", "no run recorded yet")
    cls = "running" if state == "running" else (
        "failed" if state == "failed" else "done")
    rows = [ROW.format(name=html.escape("run"), cls=cls,
                       state=html.escape(str(state)),
                       progress=html.escape(
                           f"step: {run.get('step', '-')}, exit: {run.get('exit', '-')}"),
                       current=html.escape(str(run.get("started", "-"))))]
    for step in ("transcribe", "summarize"):
        info = data.get(step) if isinstance(data, dict) else None
        if not isinstance(info, dict):
            continue
        s_state = str(info.get("state", "?"))
        s_cls = "running" if s_state == "running" else (
            "failed" if s_state == "failed" else "done")
        total = info.get("total")
        progress = f"{info.get('done', 0)}/{total}" if total else str(info.get("done", 0))
        if info.get("failed"):
            progress += f" ({info['failed']} failed)"
        rows.append(ROW.format(
            name=html.escape(step), cls=s_cls, state=html.escape(s_state),
            progress=html.escape(progress),
            current=html.escape(str(info.get("current") or "-"))))
    return PAGE.format(updated=html.escape(str(data.get("updated", "-"))),
                       rows="\n".join(rows), path=html.escape(path))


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
