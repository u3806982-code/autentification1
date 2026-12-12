"use strict";
(async function () {
  const token = sessionStorage.getItem("auth_token");
  const status = document.getElementById("admin-status");
  if (!token) return;
  const me = await api("/me", { token });
  if (!me.ok || me.data.role !== "admin") {
    status.textContent = me.ok ? "Текущий пользователь не администратор." : "Сессия неактивна: войдите заново.";
    return;
  }
  status.textContent = `Администратор: ${me.data.login}. Обновление каждые 5 с.`;

  function cell(tr, text, cls) {
    const td = document.createElement("td");
    td.textContent = text === null || text === undefined ? "—" : text;
    if (cls) td.className = cls;
    tr.appendChild(td);
    return td;
  }
  function header(table, cols) {
    table.innerHTML = "";
    const tr = document.createElement("tr");
    for (const c of cols) { const th = document.createElement("th"); th.textContent = c; tr.appendChild(th); }
    table.appendChild(tr);
  }
  const t = (iso) => (iso ? new Date(iso).toLocaleTimeString("ru-RU") : "—");
  const n = (v) => (v === null || v === undefined ? "—" : Number(v).toFixed(3));

  async function refresh() {
    const s = await api("/admin/sessions", { token });
    const a = await api("/audit?limit=50", { token });
    if (!s.ok || !a.ok) { status.textContent = "Сессия администратора неактивна: войдите заново."; return; }
    const st = document.getElementById("sessions");
    header(st, ["Пользователь", "Состояние", "Причина", "Выдана", "Проверена", "Истекает", "Риск", "Станция", ""]);
    for (const x of s.data.sessions) {
      const tr = document.createElement("tr");
      cell(tr, x.login); cell(tr, x.state, x.state === "active" ? "good" : "bad"); cell(tr, x.state_reason);
      cell(tr, t(x.issued_at)); cell(tr, t(x.last_verified_at)); cell(tr, t(x.expires_at));
      cell(tr, n(x.risk)); cell(tr, x.station);
      const td = cell(tr, "");
      if (x.state !== "revoked" && x.login !== me.data.login) {
        const b = document.createElement("button");
        b.textContent = "Отозвать";
        b.onclick = async () => { await api("/session/revoke", { method: "POST", token, body: { login: x.login } }); refresh(); };
        td.appendChild(b);
      }
      st.appendChild(tr);
    }
    const chain = document.getElementById("chain");
    chain.textContent = a.data.chain_ok ? "цепочка хэшей цела" : `цепочка нарушена на записи ${a.data.chain_broken_at}`;
    chain.className = "badge " + (a.data.chain_ok ? "good" : "bad");
    const at = document.getElementById("audit");
    header(at, ["#", "Время", "Событие", "Пользователь", "IP", "Результат", "Причина", "s", "s_live", "r", "τ"]);
    for (const e of a.data.events) {
      const tr = document.createElement("tr");
      cell(tr, e.seq); cell(tr, t(e.ts)); cell(tr, e.event); cell(tr, e.login); cell(tr, e.ip);
      cell(tr, e.result, e.result === "allow" ? "good" : "bad"); cell(tr, e.reason);
      cell(tr, n(e.s)); cell(tr, n(e.s_live)); cell(tr, n(e.risk)); cell(tr, n(e.tau));
      at.appendChild(tr);
    }
  }
  await refresh();
  setInterval(refresh, 5000);
})();
