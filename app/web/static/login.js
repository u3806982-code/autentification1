"use strict";
(async function () {
  const video = document.getElementById("video");
  const result = document.getElementById("result");
  const table = document.getElementById("decision-table");
  const debug = document.getElementById("debug");
  const replayBtn = document.getElementById("replay-btn");
  let lastBody = null;

  function showDebug(data) {
    if (!data || !data.debug) return;
    renderDecision(table, data.debug);
    if (debug) debug.textContent = JSON.stringify(data.debug, null, 2);
  }

  let stream;
  try { stream = await startCamera(video); } catch (e) {
    showResult(result, false, "Нет доступа к камере: " + e.message); return;
  }
  const stopPreview = startQualityPreview(video, document.getElementById("hints"), document.getElementById("bbox"));

  const form = document.getElementById("login-form");
  const btn = document.getElementById("login-btn");
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    btn.disabled = true;
    try {
      const fd = new FormData(form);
      const frames = await captureSeries(video, window.LOGIN_FRAMES, 300,
        (i, n) => showResult(result, true, `Съёмка кадра ${i} из ${n}…`));
      showResult(result, true, "Проверка…");
      const body = {
        login: fd.get("login"), password: fd.get("password"), frames,
        nonce: await getNonce(), station: stationId(), scenario: fd.get("scenario") || null,
      };
      lastBody = body;
      if (replayBtn) replayBtn.disabled = false;
      const r = await api("/login", { method: "POST", body });
      showDebug(r.data);
      if (r.ok) {
        showResult(result, true, "Доступ разрешён");
        stopPreview();
        enterSession(r.data.token, body.login, body.scenario);
      } else {
        showResult(result, false, (r.data && r.data.message) || "Доступ отклонён", r.data && r.data.hints);
      }
    } catch (e) {
      showResult(result, false, "Ошибка: " + e.message);
    } finally {
      btn.disabled = false;
    }
  });

  // Демонстрация защиты от повторной отправки: тот же запрос с тем же nonce.
  if (replayBtn) replayBtn.addEventListener("click", async () => {
    if (!lastBody) return;
    const r = await api("/login", { method: "POST", body: lastBody });
    showDebug(r.data);
    showResult(result, r.ok, r.ok ? "Повтор принят (ошибка!)" : "Повторный запрос отклонён: " +
      ((r.data && r.data.debug && r.data.debug.reason) || "отказ"));
  });

  function enterSession(token, login, scenario) {
    sessionStorage.setItem("auth_token", token);
    document.getElementById("login-view").classList.add("hidden");
    document.getElementById("session-view").classList.remove("hidden");
    document.getElementById("who").textContent = login;
    const v2 = document.getElementById("video2");
    v2.srcObject = stream;
    document.getElementById("cad-frame").src = window.CAD_URL + "/#token=" + encodeURIComponent(token);
    const stateEl = document.getElementById("state");
    const vres = document.getElementById("verify-result");
    const keeper = new SessionKeeper({
      token, video: v2, intervalS: window.VERIFY_INTERVAL, scenario,
      onTick: (s) => (document.getElementById("countdown").textContent = Math.max(0, s)),
      onResult: (r) => {
        const st = (r.data && r.data.state) || "—";
        stateEl.textContent = st;
        stateEl.className = "badge " + (st === "active" ? "good" : st === "suspended" ? "warn" : "bad");
        showResult(vres, r.ok, r.ok ? "Перепроверка пройдена" :
          st === "suspended" ? "Лицо не обнаружено: сессия приостановлена" :
          st === "revoked" ? "Сессия заблокирована" : "Перепроверка не пройдена", r.data && r.data.hints);
        showDebug(r.data);
      },
    });
    keeper.start();
    document.getElementById("verify-now").onclick = () => keeper.verifyNow();
    document.getElementById("logout").onclick = async () => {
      keeper.stop();
      await api("/session/revoke", { method: "POST", token, body: {} });
      sessionStorage.removeItem("auth_token");
      stateEl.textContent = "revoked";
      stateEl.className = "badge bad";
      showResult(vres, false, "Сессия завершена пользователем");
    };
  }
})();
