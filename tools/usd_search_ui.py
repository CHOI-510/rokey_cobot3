#!/usr/bin/env python3
"""Local web UI for natural-language USD asset search.

Starts a small local web server with a search box in the browser, backed by
the same USD Search API used by tools/usd_search.py (hosted demo by
default, or your own deployment via USD_SEARCH_API_URL).

Usage:
    python3 tools/usd_search_ui.py
    python3 tools/usd_search_ui.py --port 9000
    USD_SEARCH_API_URL=http://localhost:8080 python3 tools/usd_search_ui.py

Then open http://localhost:8765/ in a browser.
"""
import argparse
import json
import os
import sys
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import usd_search  # noqa: E402

INDEX_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<title>USD Search</title>
<style>
  :root { color-scheme: light dark; }
  body {
    font-family: -apple-system, "Segoe UI", sans-serif;
    max-width: 880px;
    margin: 40px auto;
    padding: 0 16px;
    color: #1a1a1a;
    background: #fafafa;
  }
  h1 { font-size: 1.4rem; margin-bottom: 4px; }
  .sub { color: #666; font-size: 0.9rem; margin-bottom: 24px; }
  form { display: flex; gap: 8px; margin-bottom: 8px; }
  input[type=text] {
    flex: 1;
    padding: 10px 12px;
    font-size: 1rem;
    border: 1px solid #ccc;
    border-radius: 6px;
  }
  button {
    padding: 10px 18px;
    font-size: 1rem;
    border: none;
    border-radius: 6px;
    background: #2e7d32;
    color: white;
    cursor: pointer;
  }
  button:disabled { background: #aaa; cursor: default; }
  details { margin-bottom: 20px; }
  summary { cursor: pointer; color: #555; font-size: 0.9rem; }
  .options { display: flex; gap: 12px; margin-top: 10px; flex-wrap: wrap; }
  .options label { font-size: 0.85rem; color: #444; display: flex; flex-direction: column; gap: 4px; }
  .options input { padding: 6px 8px; border: 1px solid #ccc; border-radius: 4px; }
  #status { color: #666; font-size: 0.9rem; min-height: 1.2em; margin-bottom: 12px; }
  #results { display: flex; flex-direction: column; gap: 10px; }
  .card {
    border: 1px solid #ddd;
    border-radius: 8px;
    padding: 12px 14px;
    background: white;
  }
  .card .rank { color: #999; font-size: 0.8rem; margin-right: 6px; }
  .card .name { font-weight: 600; }
  .card .path { color: #777; font-size: 0.85rem; word-break: break-all; }
  .card .url { font-size: 0.85rem; word-break: break-all; }
  .card .url a { color: #1565c0; }
  .card .score { color: #999; font-size: 0.8rem; }
</style>
</head>
<body>
  <h1>USD Search</h1>
  <div class="sub">자연어로 USD 에셋을 검색합니다.</div>

  <form id="search-form">
    <input id="query" type="text" placeholder="예: 6 axis collaborative robot arm" autofocus />
    <button id="submit" type="submit">검색</button>
  </form>

  <details>
    <summary>옵션</summary>
    <div class="options">
      <label>결과 개수
        <input id="limit" type="number" value="10" min="1" max="50" />
      </label>
      <label>파일 확장자 필터
        <input id="ext" type="text" value="usd*" />
      </label>
      <label style="flex:1">API 엔드포인트
        <input id="endpoint" type="text" placeholder="(서버 기본값 사용)" />
      </label>
    </div>
  </details>

  <div id="status"></div>
  <div id="results"></div>

<script>
const form = document.getElementById('search-form');
const statusEl = document.getElementById('status');
const resultsEl = document.getElementById('results');
const submitBtn = document.getElementById('submit');

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const query = document.getElementById('query').value.trim();
  if (!query) return;

  const limit = document.getElementById('limit').value || 10;
  const ext = document.getElementById('ext').value || 'usd*';
  const endpoint = document.getElementById('endpoint').value.trim();

  submitBtn.disabled = true;
  statusEl.textContent = '검색 중...';
  resultsEl.innerHTML = '';

  const params = new URLSearchParams({ q: query, limit, ext });
  if (endpoint) params.set('url', endpoint);

  try {
    const res = await fetch('/api/search?' + params.toString());
    const data = await res.json();
    if (!res.ok) {
      statusEl.textContent = '오류: ' + (data.error || res.statusText);
      return;
    }
    const hits = data.hits || [];
    if (hits.length === 0) {
      statusEl.textContent = '결과가 없습니다.';
      return;
    }
    statusEl.textContent = `${hits.length}개 결과 (전체 인덱스: ${data.corpus_total ?? '?'}개)`;
    resultsEl.innerHTML = hits.map((h, i) => `
      <div class="card">
        <div><span class="rank">${i + 1}.</span><span class="name">${escapeHtml(h.name)}</span>
          <span class="score">score ${Number(h.score).toFixed(4)}</span></div>
        <div class="path">${escapeHtml(h.path)}</div>
        <div class="url">${h.url ? `<a href="${escapeHtml(h.url)}" target="_blank" rel="noopener">${escapeHtml(h.url)}</a>` : ''}</div>
      </div>
    `).join('');
  } catch (err) {
    statusEl.textContent = '요청 실패: ' + err;
  } finally {
    submitBtn.disabled = false;
  }
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    default_url = usd_search.DEFAULT_URL

    def log_message(self, fmt, *args):  # quieter default logging
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/":
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/search":
            qs = parse_qs(parsed.query)
            query = (qs.get("q") or [""])[0].strip()
            if not query:
                self._send_json(400, {"error": "missing q"})
                return
            try:
                limit = int((qs.get("limit") or ["10"])[0])
            except ValueError:
                limit = 10
            ext = (qs.get("ext") or ["usd*"])[0]
            url = (qs.get("url") or [""])[0].strip() or self.default_url

            try:
                payload = usd_search.search(url, query, limit, ext)
            except urllib.error.URLError as exc:
                self._send_json(502, {"error": f"request to {url} failed: {exc}"})
                return
            except Exception as exc:  # malformed upstream response, etc.
                self._send_json(502, {"error": str(exc)})
                return

            hits = []
            for hit in payload.get("hits", []):
                hits.append({
                    "name": usd_search.hit_field(hit, "name"),
                    "path": usd_search.hit_field(hit, "path"),
                    "url": usd_search.hit_field(hit, "base_key"),
                    "score": hit.get("rrf_score", hit.get("score", 0)),
                })
            self._send_json(200, {"hits": hits, "corpus_total": payload.get("corpus_total")})
            return

        self.send_response(404)
        self.end_headers()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="port (default: 8765)")
    parser.add_argument(
        "--url",
        default=os.environ.get("USD_SEARCH_API_URL", usd_search.DEFAULT_URL),
        help="default USD Search API base URL (default: hosted demo, or $USD_SEARCH_API_URL)",
    )
    args = parser.parse_args()

    Handler.default_url = args.url
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"USD Search UI: http://{args.host}:{args.port}/  (default endpoint: {args.url})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
