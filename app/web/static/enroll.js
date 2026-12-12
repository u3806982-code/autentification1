"use strict";
(async function () {
  const video = document.getElementById("video");
  const result = document.getElementById("result");
  const debug = document.getElementById("debug");
  try { await startCamera(video); } catch (e) {
    showResult(result, false, "Нет доступа к камере: " + e.message); return;
  }
  const stopPreview = startQualityPreview(video, document.getElementById("hints"),
    document.getElementById("bbox"), document.getElementById("metrics"));
  const form = document.getElementById("enroll-form");
  const btn = document.getElementById("enroll-btn");
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    btn.disabled = true;
    try {
      const fd = new FormData(form);
      const frames = await captureSeries(video, window.ENROLL_FRAMES, 350,
        (i, n) => showResult(result, true, `Съёмка кадра ${i} из ${n}…`));
      showResult(result, true, "Обработка на сервере…");
      const r = await api("/enroll", { method: "POST", body: {
        login: fd.get("login"), password: fd.get("password"), frames,
        nonce: await getNonce(), station: stationId(), scenario: "office_day",
      }});
      if (r.ok) {
        showResult(result, true, "Регистрация выполнена. Эталон зашифрован и сохранён, кадры удалены.");
        stopPreview();
      } else {
        showResult(result, false, (r.data && r.data.message) || "Ошибка", r.data && r.data.hints);
      }
      if (debug && r.data) debug.textContent = JSON.stringify(r.data.debug, null, 2);
    } catch (e) {
      showResult(result, false, "Ошибка: " + e.message);
    } finally {
      btn.disabled = false;
    }
  });
})();
