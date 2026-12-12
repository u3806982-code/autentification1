// Общие функции клиента: камера, захват серии кадров, предпросмотр качества,
// перепроверка сессии. Клиент передаёт данные и не выносит вердикт.
"use strict";

const DEMO = document.body.dataset.demo === "true";

function stationId() {
  let id = localStorage.getItem("station_id");
  if (!id) {
    const b = new Uint8Array(6);
    crypto.getRandomValues(b);
    id = "ws-" + Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
    localStorage.setItem("station_id", id);
  }
  return id;
}

async function api(path, { method = "GET", body = null, token = null } = {}) {
  const headers = { "Content-Type": "application/json" };
  if (token) headers["Authorization"] = "Bearer " + token;
  const r = await fetch(path, { method, headers, body: body ? JSON.stringify(body) : null });
  let data = null;
  try { data = await r.json(); } catch (_) { data = null; }
  return { status: r.status, ok: r.ok, data };
}

async function getNonce() {
  const r = await api("/nonce");
  return r.data.nonce;
}

async function startCamera(video) {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((res) => (video.onloadedmetadata = res));
  return stream;
}

function grab(video, quality = 0.9) {
  const c = document.createElement("canvas");
  c.width = video.videoWidth;
  c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0);
  return c.toDataURL("image/jpeg", quality);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Серия кадров за ~1–2 с: живость анализирует динамику, а не один снимок.
async function captureSeries(video, n, intervalMs = 300, onTick = null) {
  const frames = [];
  for (let i = 0; i < n; i++) {
    frames.push(grab(video));
    if (onTick) onTick(i + 1, n);
    if (i < n - 1) await sleep(intervalMs);
  }
  return frames;
}

// Подсказки качества в реальном времени (серверный /quality, без решения).
function startQualityPreview(video, hintsEl, bboxEl, metricsEl = null, periodMs = 800) {
  let stopped = false;
  (async function loop() {
    while (!stopped) {
      if (video.videoWidth) {
        try {
          const r = await api("/quality", { method: "POST", body: { frame: grab(video, 0.7) } });
          const q = r.data || {};
          hintsEl.innerHTML = "";
          const items = q.ok ? ["Кадр хорошего качества"] : (q.hints || []);
          for (const h of items) {
            const li = document.createElement("li");
            li.textContent = h;
            li.className = q.ok ? "good" : "bad";
            hintsEl.appendChild(li);
          }
          if (bboxEl) {
            if (q.bbox) {
              const [x1, y1, x2, y2] = q.bbox;
              Object.assign(bboxEl.style, {
                display: "block", left: (1 - x2) * 100 + "%", top: y1 * 100 + "%",
                width: (x2 - x1) * 100 + "%", height: (y2 - y1) * 100 + "%",
                borderColor: q.ok ? "var(--good)" : "var(--bad)",
              });
            } else bboxEl.style.display = "none";
          }
          if (metricsEl) metricsEl.textContent = q.metrics ? JSON.stringify(q.metrics, null, 1) : "";
        } catch (_) { /* сеть недоступна — пропускаем тик */ }
      }
      await sleep(periodMs);
    }
  })();
  return () => { stopped = true; };
}

function showResult(el, ok, text, hints) {
  el.className = "result " + (ok ? "ok" : "fail");
  el.innerHTML = "";
  const p = document.createElement("p");
  p.textContent = text;
  el.appendChild(p);
  for (const h of hints || []) {
    const s = document.createElement("div");
    s.className = "muted";
    s.textContent = "• " + h;
    el.appendChild(s);
  }
}

const fmt = (v) => (v === null || v === undefined ? "—" : typeof v === "number" ? v.toFixed(3) : String(v));

function renderDecision(table, dbg) {
  if (!table || !dbg) return;
  const r = dbg.risk || {};
  const rows = [
    ["Решение / причина", dbg.reason],
    ["Сценарий контекста", dbg.scenario],
    ["Контекст (IP, станция, час)", dbg.context ? `${dbg.context.ip}, ${dbg.context.station}, ${dbg.context.hour}:00` : "—"],
    ["Сходство s", fmt(dbg.s)],
    ["Живость s_live (порог s_min)", `${fmt(dbg.s_live)} (${fmt(dbg.s_min)})`],
    ["Риск r = 0.4·r_ip + 0.2·r_t + 0.4·r_beh", `${fmt(r.r)} = 0.4·${fmt(r.r_ip)} + 0.2·${fmt(r.r_time)} + 0.4·${fmt(r.r_beh)}`],
    ["r_beh: неудачи / аномалия / сессия", `${fmt(r.r_fail)} / ${fmt(r.r_anom)} / ${fmt(r.r_ses)}${r.cold_start ? " (холодный старт)" : ""}`],
    ["Порог τ = min(τ0 + k·r, τmax)", `${fmt(dbg.tau)} = min(${fmt(dbg.tau0)} + ${fmt(dbg.k)}·${fmt(r.r)}, ${fmt(dbg.tau_max)})`],
    ["Запас s − τ", dbg.s !== undefined && dbg.tau !== undefined ? fmt(dbg.s - dbg.tau) : "—"],
    ["Время этапов, мс", dbg.series ? JSON.stringify(dbg.series.timings_ms) : "—"],
    ["Кадров принято", dbg.series ? `${dbg.series.accepted} из ${dbg.series.frames}` : "—"],
  ];
  table.innerHTML = "";
  for (const [k, v] of rows) {
    const tr = document.createElement("tr");
    const th = document.createElement("th"); th.textContent = k;
    const td = document.createElement("td"); td.textContent = v === undefined ? "—" : v;
    tr.append(th, td);
    table.appendChild(tr);
  }
}

// Периодическая перепроверка сессии: 2 кадра каждые VERIFY_INTERVAL секунд.
class SessionKeeper {
  constructor({ token, video, intervalS, scenario, onResult, onTick }) {
    Object.assign(this, { token, video, intervalS, scenario, onResult, onTick });
    this.left = intervalS;
    this.timer = null;
    this.busy = false;
  }
  start() {
    this.timer = setInterval(async () => {
      this.left -= 1;
      if (this.onTick) this.onTick(this.left);
      if (this.left <= 0) await this.verifyNow();
    }, 1000);
  }
  stop() { clearInterval(this.timer); }
  async verifyNow() {
    if (this.busy) return;
    this.busy = true;
    this.left = this.intervalS;
    try {
      const frames = await captureSeries(this.video, 2, 250);
      const r = await api("/session/verify", {
        method: "POST", token: this.token,
        body: { frames, nonce: await getNonce(), station: stationId(), scenario: this.scenario },
      });
      if (this.onResult) this.onResult(r);
      if (r.data && r.data.state === "revoked") this.stop();
    } finally {
      this.busy = false;
    }
  }
}
