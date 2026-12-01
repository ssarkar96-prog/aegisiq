const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const EXAMPLES = [
  "Why did Cloud Suite revenue fall in EMEA in Q3 2025?",
  "What was total revenue for EMEA in Q3 2025?",
  "Why were APAC marketing expenses so high in March 2025?",
  "What happened at the Memphis fulfilment center?",
  "Compare revenue for EMEA and APAC in 2025",
  "What is the capital of France?",
];

function apiKey() {
  try { return localStorage.getItem("aegis_api_key") || ""; } catch { return ""; }
}

async function api(path, opts = {}) {
  const headers = { "Content-Type": "application/json" };
  if (apiKey()) headers["X-API-Key"] = apiKey();
  const res = await fetch(path, { headers, ...opts });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}

function renderAnswer(text) {
  return esc(text).replace(/\[(E\d+)\]/g, '<a class="cite" href="#ev-$1">$1</a>');
}

function render(r) {
  $("#result").classList.remove("hidden");
  $("#intent").textContent = r.intent ? `intent: ${r.intent}` : "investigation";
  $("#confidence").textContent = `confidence: ${r.confidence}`;
  $("#confidence").className = `pill conf-${r.confidence}`;
  $("#grounding").textContent = `grounding: ${Math.round(r.validation.grounding_score * 100)}%`;
  $("#answer").innerHTML = renderAnswer(r.answer ?? r.narrative);

  const inv = r.investigation ?? (r.hypotheses ? r : null);
  $("#hypotheses-wrap").classList.toggle("hidden", !inv);
  if (inv) {
    $("#hypotheses tbody").innerHTML = inv.hypotheses.map((h) => `
      <tr><td>${esc(h.label)}</td><td><span class="status-${h.status}">${h.status}</span></td>
      <td>${h.support_score.toFixed(2)}</td><td>${h.evidence_ids.join(", ")}</td></tr>`).join("");
  }

  const ic = inv?.impact_check;
  $("#impact-wrap").classList.toggle("hidden", !ic);
  if (ic) {
    const docs = ic.documented.map((d) => `${esc(d.hypothesis)}: USD ${Math.round(d.amount).toLocaleString()} (${d.evidence_id})`).join("<br/>");
    $("#impact").innerHTML = `Observed gap: <b>USD ${Math.round(ic.observed_gap).toLocaleString()}</b>` +
      (ic.coverage_pct != null ? ` · documented: <b>${ic.coverage_pct}%</b>` : "") +
      `<br/>${docs}<div class="muted">${esc(ic.note)}</div>`;
  }
  const un = inv?.unexplained_evidence ?? [];
  $("#unexplained-wrap").classList.toggle("hidden", !un.length);
  $("#unexplained").textContent = un.join(", ");

  $("#evidence").innerHTML = r.evidence.map((e) => `
    <div class="ev" id="ev-${e.evidence_id}">
      <div class="ev-head"><b>${e.evidence_id}</b> <span class="src src-${e.source}">${e.source}</span>
        ${esc(e.title)} <span class="muted">${esc(e.metadata?.doc_id ?? "")} ${esc(e.metadata?.date ?? "")}</span>
        <span class="score">${e.score.toFixed(2)}</span></div>
      <div class="ev-text">${esc(e.text)}</div>
    </div>`).join("");

  $("#claims tbody").innerHTML = r.validation.claims.map((c) => `
    <tr><td>${esc(c.text)}</td><td>${c.citations.join(", ")}</td><td>${c.support.toFixed(2)}</td>
    <td>${c.grounded ? "✓" : "✗ " + esc(c.reason ?? "")}</td></tr>`).join("");

  $("#trace").innerHTML = r.trace.map((t) => `<li>${esc(t)}</li>`).join("");
}

async function ask(q) {
  $("#question").value = q;
  $("#answer").textContent = "Thinking…";
  $("#result").classList.remove("hidden");
  try { render(await api("/query", { method: "POST", body: JSON.stringify({ question: q }) })); }
  catch (e) { $("#answer").textContent = e.message; }
}

async function investigate(id) {
  $("#answer").textContent = "Investigating…";
  $("#result").classList.remove("hidden");
  try { render(await api(`/investigate/${encodeURIComponent(id)}`, { method: "POST" })); }
  catch (e) { $("#answer").textContent = e.message; }
}

async function init() {
  $("#apikey").value = apiKey();
  $("#apikey").addEventListener("change", (e) => {
    try { localStorage.setItem("aegis_api_key", e.target.value.trim()); } catch {}
    location.reload();
  });
  $("#examples").innerHTML = EXAMPLES.map((q) => `<button class="ex">${esc(q)}</button>`).join("");
  document.querySelectorAll(".ex").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));
  $("#ask").addEventListener("submit", (e) => { e.preventDefault(); const q = $("#question").value.trim(); if (q) ask(q); });

  try {
    const h = await api("/health");
    $("#status").textContent = `${h.documents} docs · ${h.embedder} · ${h.reranker} · ${h.vector_store} · ${h.orchestrator} · auth ${h.auth}`;
  } catch { $("#status").textContent = "API unavailable"; }

  let anomalies = [];
  try { anomalies = await api("/anomalies"); }
  catch (e) { $("#anomalies").innerHTML = `<li>${esc(e.message)}</li>`; return; }
  $("#anomalies").innerHTML = anomalies.map((a) => `
    <li data-id="${esc(a.anomaly_id)}" class="sev-${a.severity}">
      <div class="a-title">${esc(a.region)} · ${esc(a.product ?? a.department ?? "total")}${a.level !== "series" ? ` <span class="muted">(${a.level})</span>` : ""}</div>
      <div class="a-sub">${a.kind.startsWith("revenue") ? "Revenue" : "Expenses"}
        <b>${a.pct_change > 0 ? "+" : ""}${a.pct_change.toFixed(1)}%</b> · ${a.start_month}${a.end_month !== a.start_month ? " → " + a.end_month : ""}</div>
    </li>`).join("");
  document.querySelectorAll("#anomalies li").forEach((li) => li.addEventListener("click", () => investigate(li.dataset.id)));
}

init();
