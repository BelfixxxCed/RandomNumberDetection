"""
app.py
Simple Proof-of-Concept Web UI for pipeline.py (CMSC 170 Final Project).
Uses only Python's standard library and calls the models directly from pipeline.py.

Run:
    python app.py
"""

import json
import random
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

import pipeline

# Fit models once on startup using the same N = 160 human dataset and seed as pipeline.py
HUMAN_DATA, _ = pipeline.load_human_dataset()
BASELINE = pipeline.RepeatRateBaseline().fit(HUMAN_DATA)
DETECTOR = pipeline.JointBatchFakeDetector(prior_fake=0.5).fit(HUMAN_DATA, random.Random(42))

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Random Number Fabrication Detector</title>
  <style>
    body {
      font-family: system-ui, -apple-system, Segoe UI, sans-serif;
      max-width: 760px;
      margin: 40px auto;
      padding: 0 16px;
      color: #1f2937;
      background: #fafafa;
      line-height: 1.5;
    }
    h1 { font-size: 1.4rem; margin-bottom: 4px; }
    p.sub { color: #6b7280; margin-top: 0; font-size: 0.92rem; }
    .box {
      background: #fff;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 16px;
      margin-top: 16px;
    }
    textarea {
      width: 100%;
      box-sizing: border-box;
      font-family: Consolas, monospace;
      font-size: 0.95rem;
      padding: 10px;
      border: 1px solid #d1d5db;
      border-radius: 6px;
      resize: vertical;
    }
    .actions {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      margin-top: 10px;
    }
    button {
      padding: 8px 14px;
      border-radius: 6px;
      border: 1px solid #d1d5db;
      background: #fff;
      cursor: pointer;
      font-size: 0.9rem;
    }
    button:hover { background: #f3f4f6; }
    button.primary {
      background: #111827;
      color: #fff;
      border-color: #111827;
    }
    button.primary:hover { background: #374151; }
    .verdict {
      font-size: 1.15rem;
      font-weight: 700;
      margin-bottom: 6px;
    }
    .fake { color: #b91c1c; }
    .real { color: #047857; }
    .stats {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-top: 12px;
    }
    .stat {
      background: #f9fafb;
      border: 1px solid #e5e7eb;
      border-radius: 6px;
      padding: 10px;
      font-size: 0.85rem;
    }
    .stat strong {
      display: block;
      font-family: Consolas, monospace;
      font-size: 1.05rem;
      margin-top: 2px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 12px;
      font-size: 0.88rem;
      font-family: Consolas, monospace;
    }
    th, td {
      text-align: left;
      padding: 6px 8px;
      border-bottom: 1px solid #e5e7eb;
    }
    th { font-family: system-ui, sans-serif; color: #4b5563; font-size: 0.8rem; }
    .error { color: #b91c1c; font-size: 0.9rem; margin-top: 8px; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <h1>Random Number Fabrication Detector</h1>
  <p class="sub">CMSC 170 Proof of Concept &mdash; Two-Stage Naive Bayes &amp; Cross-Entropy Batch Detector</p>

  <div class="box">
    <label for="batch"><strong>Enter 4-digit numbers</strong> (separated by spaces, commas, or new lines):</label>
    <textarea id="batch" rows="4">1984 2019 4729 8361 5104 1998 2024 7391 3456 6182</textarea>
    <div class="actions">
      <button class="primary" onclick="analyze()">Check Batch</button>
      <button onclick="loadHuman()">Sample Human Batch</button>
      <button onclick="loadRandom()">Random PRNG Batch</button>
      <button onclick="document.getElementById('batch').value=''">Clear</button>
    </div>
    <div id="error" class="error hidden"></div>
  </div>

  <div id="result" class="box hidden">
    <div id="verdict" class="verdict"></div>
    <div id="summary" style="font-size: 0.9rem; color: #4b5563;"></div>

    <div class="stats">
      <div class="stat">Joint P(Fake)<strong id="p-joint">-</strong></div>
      <div class="stat">Stage 1 (Naive Bayes)<strong id="p-s1">-</strong></div>
      <div class="stat">Stage 2 (Cross-Entropy)<strong id="p-s2">-</strong></div>
      <div class="stat">Repeat Baseline<strong id="p-base">-</strong></div>
    </div>

    <table>
      <thead>
        <tr>
          <th>Entry</th>
          <th>Max Repeat</th>
          <th>s1_nb</th>
          <th>dev_dig</th>
          <th>dev_mult</th>
          <th>dev_benf</th>
        </tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </div>

  <script>
    function loadHuman() {
      document.getElementById("batch").value = "1984 2019 4729 8361 5104 1998 2024 7391 3456 6182";
      analyze();
    }

    async function loadRandom() {
      const res = await fetch("/random");
      const data = await res.json();
      document.getElementById("batch").value = data.batch.join(" ");
      analyze();
    }

    async function analyze() {
      const errEl = document.getElementById("error");
      const resEl = document.getElementById("result");
      errEl.classList.add("hidden");

      const res = await fetch("/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ batch: document.getElementById("batch").value }),
      });
      const data = await res.json();

      if (!res.ok) {
        errEl.textContent = data.error;
        errEl.classList.remove("hidden");
        resEl.classList.add("hidden");
        return;
      }

      const verdictEl = document.getElementById("verdict");
      verdictEl.textContent = data.is_fake
        ? `Result: Fake (Human-Fabricated) — ${(data.joint * 100).toFixed(2)}%`
        : `Result: Real (Uniform Random) — ${(data.joint * 100).toFixed(2)}%`;
      verdictEl.className = "verdict " + (data.is_fake ? "fake" : "real");

      document.getElementById("summary").textContent =
        `Evaluated ${data.items.length} number(s). Repeat-rate baseline threshold: ${(data.baseline_threshold * 100).toFixed(1)}% all-distinct.`;

      document.getElementById("p-joint").textContent = (data.joint * 100).toFixed(2) + "%";
      document.getElementById("p-s1").textContent = (data.stage1 * 100).toFixed(2) + "%";
      document.getElementById("p-s2").textContent = (data.stage2 * 100).toFixed(2) + "%";
      document.getElementById("p-base").textContent = data.baseline_verdict;

      document.getElementById("rows").innerHTML = data.items.map((item) => `
        <tr>
          <td>${item.normalized}${item.raw !== item.normalized ? ` (from ${item.raw})` : ""}</td>
          <td>${item.max_repeat}</td>
          <td>${item.s1_nb.toFixed(3)}</td>
          <td>${item.dev_dig.toFixed(3)}</td>
          <td>${item.dev_mult.toFixed(3)}</td>
          <td>${item.dev_benf.toFixed(3)}</td>
        </tr>
      `).join("");

      resEl.classList.remove("hidden");
    }

    analyze();
  </script>
</body>
</html>
"""


def score_batch(raw_text: str) -> dict:
    entries = [t for t in re.split(r"[\s,;|]+", raw_text.strip()) if t]
    if not entries:
        raise ValueError("Please enter at least one number.")

    bad = [e for e in entries if not e.isdigit()]
    if bad:
        raise ValueError(f"Numbers only. Invalid input: {', '.join(bad[:5])}")

    normalized = [pipeline.normalize_entry(e)[0] for e in entries]

    DETECTOR.active_features = (0, 1, 2, 3)
    p_joint = DETECTOR.predict_proba_batch_fake(normalized)

    DETECTOR.active_features = (0,)
    p_s1 = DETECTOR.predict_proba_batch_fake(normalized)

    DETECTOR.active_features = (1, 2, 3)
    p_s2 = DETECTOR.predict_proba_batch_fake(normalized)

    DETECTOR.active_features = (0, 1, 2, 3)
    base_pred = BASELINE.predict_batch(normalized)

    items = []
    for raw, norm in zip(entries, normalized):
        s1_nb, dev_dig, dev_mult, dev_benf = DETECTOR._extract_item_features(
            norm, DETECTOR.nb, DETECTOR.q_dig, DETECTOR.q_mult
        )
        items.append({
            "raw": raw,
            "normalized": norm,
            "max_repeat": pipeline.max_multiplicity(norm),
            "s1_nb": s1_nb,
            "dev_dig": dev_dig,
            "dev_mult": dev_mult,
            "dev_benf": dev_benf,
        })

    return {
        "is_fake": p_joint >= 0.5,
        "joint": p_joint,
        "stage1": p_s1,
        "stage2": p_s2,
        "baseline_verdict": "Fake" if base_pred == 1 else "Real",
        "baseline_threshold": BASELINE.threshold,
        "items": items,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/random":
            batch = [str(random.randint(1000, 9999)) for _ in range(10)]
            self._send_json({"batch": batch})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/analyze":
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        try:
            result = score_batch(payload.get("batch", ""))
            self._send_json(result)
        except ValueError as err:
            self._send_json({"error": str(err)}, status=400)


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8000), Handler)
    print("Running at http://127.0.0.1:8000 (Press Ctrl+C to stop)")
    threading.Timer(0.5, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
