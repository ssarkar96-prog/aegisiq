const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const EXAMPLES = [
  "Who scored the most runs in 2016?",
  "Why did Mumbai Indians do so badly in 2022?",
  "How many titles has CSK won?",
  "What happened in the 2019 final?",
  "Bumrah's economy in the death overs in 2020",
  "Most sixes at Wankhede",
  "Why was Shubman Gill so good in 2023?",
  "CSK vs MI head to head",
];

const STATUS = {
  high: "Checked against the records",
  medium: "Partly checked: read the sources below",
  low: "Couldn't fully verify this",
};
const VERDICT = { supported: "Big factor", weak: "Small factor", unsupported: "Not a factor" };

let authNeeded = false;
let current = null; // { question, answer } of the answer on screen, for sharing and feedback
let anomalies = [];
let railKind = "team";
let railShown = 12;

function apiKey() { try { return localStorage.getItem("aegis_api_key") || ""; } catch { return ""; } }

async function api(path, opts = {}) {
  const headers = { "Content-Type": "application/json" };
  if (apiKey()) headers["X-API-Key"] = apiKey();
  const res = await fetch(path, { headers, ...opts });
  if (res.status === 401) { showKeyRow("That access key didn't work. Paste the key you were given."); throw new Error("Access key needed"); }
  if (res.status === 429) throw new Error("Too many questions in a minute. Wait a moment and ask again.");
  if (!res.ok) throw new Error(`The server returned an error (${res.status}). Try again in a moment.`);
  return res.json();
}

function showKeyRow(msg) {
  $("#key-row").classList.remove("hidden");
  if (msg) $("#apikey").placeholder = msg;
}

function paragraphs(text) {
  // keep answers readable: break after every 2-3 cited sentences
  const withLinks = esc(text.replace(/SQL result — /g, "")).replace(/\s?\[(E\d+)\]/g, '<a class="cite" href="#ev-$1" aria-label="Source $1">$1</a>');
  const out = [];
  // a multi-part question comes back as one block per part (blank line between them)
  // "Runs: Virat Kohli 9336, Rohit Sharma 7329" lines (comparisons) read better as a list
  const statLine = /^([A-Z][A-Za-z ]{1,30}):\s(.+?)\.?$/;
  for (const block of withLinks.split(/\n\s*\n/)) {
    const parts = block.split(/(?<=<\/a>[.!?])\s+/);
    let prose = [], stats = [];
    const flushProse = () => { for (let i = 0; i < prose.length; i += 3) out.push(`<p>${prose.slice(i, i + 3).join(" ")}</p>`); prose = []; };
    const flushStats = () => {
      if (stats.length >= 2) out.push(`<ul class="stats">${stats.map((m) => `<li><span class="stat-label">${m[1]}</span><span>${m[2]}</span></li>`).join("")}</ul>`);
      else prose.push(...stats.map((m) => m[0]));
      stats = [];
    };
    for (const s of parts) {
      const m = s.match(statLine);
      if (m) { flushProse(); stats.push(m); } else { flushStats(); prose.push(s); }
    }
    flushStats(); flushProse();
  }
  return out.join("");
}

function evidenceTag(e) {
  if (e.source === "data") return e.metadata?.kind === "nicknames" ? "AegisIQ's own list, not from Cricsheet" : "From the stats database";
  const t = e.metadata?.doc_type;
  return { match_report: "Match report", season_review: "Season review", team_season: "Team season review",
           player_profile: "Player profile", about: "About the data" }[t] || "Document";
}

function render(r) {
  $("#empty").classList.add("hidden");
  $("#result").classList.remove("hidden");
  const conf = r.confidence || "low";
  $("#status").innerHTML = `<span class="mark ${conf}" aria-hidden="true"></span>${esc(r.abstained ? "Not enough information to answer" : STATUS[conf])}`;
  $("#answer").innerHTML = paragraphs(r.answer ?? r.narrative);

  const assumed = r.entities?.assumptions ?? [];
  $("#assumed").classList.toggle("hidden", !assumed.length);
  $("#assumed").textContent = assumed.length ? `Assumed ${assumed.join("; ")}.` : "";

  const inv = r.investigation ?? (r.hypotheses ? r : null);
  $("#factors-wrap").classList.toggle("hidden", !inv);
  if (inv) {
    const surge = !String(inv.anomaly.kind).endsWith("slump");
    $("#factors").className = surge ? "surge" : "";
    const unit = (b) => (b.unit === "pct" ? "%" : "");
    const fmt = (v, u) => (v == null ? "n/a" : (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)) + unit({ unit: u }));
    const rows = inv.breakdown || [];
    $("#factors tbody").innerHTML = inv.hypotheses.map((h) => {
      const b = rows.find((x) => x.label === h.label) || {};
      return `<tr><th scope="row">${esc(h.label)}</th><td>${fmt(h.baseline, b.unit)}</td><td>${fmt(h.observed, b.unit)}</td>
              <td class="verdict-${h.status}">${VERDICT[h.status]}</td></tr>`;
    }).join("");
  }

  $("#evidence").innerHTML = r.evidence.map((e) => `
    <li id="ev-${e.evidence_id}">
      <details>
        <summary><span class="cite" aria-hidden="true">${e.evidence_id}</span>
          <span class="ev-title">${esc(e.title)}</span>
          <span class="ev-tag">${esc(evidenceTag(e))}${e.metadata?.date && e.source !== "data" ? ", " + esc(e.metadata.date) : ""}</span></summary>
        <p class="ev-text">${esc(e.text.replace(/^SQL result — /, ""))}</p>
      </details>
    </li>`).join("");
  $("#answer").querySelectorAll("a.cite").forEach((a) => a.addEventListener("click", () => {
    const d = document.querySelector(a.getAttribute("href") + " details");
    if (d) d.open = true;
  }));

  const claims = r.validation?.claims ?? [];
  $("#claims").innerHTML = claims.length
    ? claims.map((c) => `<li class="${c.grounded ? "ok" : "no"}">${esc(c.text)}${c.grounded ? "" : ` <em>(${esc(c.reason || "not supported")})</em>`}</li>`).join("")
    : "<li>No statements to check.</li>";
  $("#trace").innerHTML = (r.trace || []).map((t) => `<li>${esc(t)}</li>`).join("");
  $("#result").scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

function thinking(msg) {
  $("#empty").classList.add("hidden");
  $("#result").classList.remove("hidden");
  $("#status").textContent = "";
  $("#answer").innerHTML = `<p class="thinking">${esc(msg)}</p>`;
  $("#actions").classList.add("hidden");
  ["#evidence", "#claims", "#trace"].forEach((s) => ($(s).innerHTML = ""));
  $("#factors-wrap").classList.add("hidden");
  $("#assumed").classList.add("hidden");
}

function failed(e) { $("#answer").innerHTML = `<p>${esc(e.message)}</p>`; }

function setCurrent(question, answer) {
  current = { question, answer };
  try { history.replaceState(null, "", `/?q=${encodeURIComponent(question)}`); } catch {}
  $("#share").textContent = "Copy link to this answer";
  document.querySelectorAll(".fb button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  $("#fb-form").classList.add("hidden");
  $("#fb-thanks").classList.add("hidden");
  $("#fb-comment").value = "";
  $("#actions").classList.remove("hidden");
}

async function ask(q) {
  $("#question").value = q;
  thinking("Checking the scorebook…");
  try {
    const r = await api("/query", { method: "POST", body: JSON.stringify({ question: q }) });
    render(r);
    setCurrent(q, r.answer);
  } catch (e) { failed(e); }
}

async function copyLink() {
  if (!current) return;
  const url = `${location.origin}/?q=${encodeURIComponent(current.question)}`;
  let ok = false;
  try { await navigator.clipboard.writeText(url); ok = true; } catch {
    const t = document.createElement("textarea");
    t.value = url; document.body.appendChild(t); t.select();
    try { ok = document.execCommand("copy"); } catch {}
    t.remove();
  }
  $("#share").textContent = ok ? "Link copied" : "Copy failed";
  if (!ok) { $("#fb-thanks").textContent = url; $("#fb-thanks").classList.remove("hidden"); }
}

async function sendFeedback(rating, comment) {
  if (!current) return;
  $("#fb-form").classList.add("hidden");
  try {
    await api("/feedback", { method: "POST", body: JSON.stringify({
      question: current.question, rating, comment: comment || null, answer: (current.answer || "").slice(0, 4000) }) });
    $("#fb-thanks").textContent = rating === "up" ? "Thanks, noted." : "Thanks. This answer has been flagged for review.";
  } catch (e) { $("#fb-thanks").textContent = `Couldn't send that: ${e.message}`; }
  $("#fb-thanks").classList.remove("hidden");
}

async function investigate(a) {
  thinking(`Comparing ${a.subject} in ${a.season} with their previous seasons…`);
  try {
    const r = await api(`/investigate/${encodeURIComponent(a.anomaly_id)}`, { method: "POST" });
    render(r);
    // a question that leads back to this investigation when shared
    setCurrent(`What changed for ${a.subject} in ${a.season}?`, r.narrative);
  } catch (e) { failed(e); }
}

function shortLine(a) {
  if (a.kind.startsWith("team")) return `Won ${a.observed}% of matches, ${a.change < 0 ? "down" : "up"} from ${a.baseline}%`;
  if (a.metric === "economy") return `${a.observed} runs an over, ${a.change > 0 ? "up" : "down"} from ${a.baseline}`;
  return `Averaged ${a.observed}, ${a.change < 0 ? "down" : "up"} from ${a.baseline}`;
}

function renderRail() {
  const list = anomalies.filter((a) => (railKind === "team" ? a.kind.startsWith("team") : !a.kind.startsWith("team")));
  const shown = list.slice(0, railShown);
  $("#anomalies").innerHTML = shown.map((a, i) => `
    <li class="${a.kind.endsWith("slump") ? "slump" : "surge"}">
      <button type="button" data-i="${i}">
        <span class="yr">${a.season}</span>
        <span class="who">${esc(a.subject)}${a.kind.startsWith("team") ? "" : a.team ? `, ${esc(a.team)}` : ""}</span>
        <span class="what">${esc(shortLine(a))}</span>
      </button>
    </li>`).join("") || "<li>Nothing flagged.</li>";
  $("#anomalies").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => investigate(shown[+b.dataset.i])));
  $("#more").classList.toggle("hidden", list.length <= railShown);
}

async function loadRail() {
  try { anomalies = await api("/anomalies"); renderRail(); }
  catch (e) { $("#anomalies").innerHTML = `<li class="what">${esc(e.message)}</li>`; }
}

async function init() {
  $("#examples").innerHTML = EXAMPLES.map((q) => `<button type="button">${esc(q)}</button>`).join("");
  $("#examples").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));
  $("#ask").addEventListener("submit", (e) => { e.preventDefault(); const q = $("#question").value.trim(); if (q.length >= 3) ask(q); });
  $("#apikey").value = apiKey();
  $("#save-key").addEventListener("click", () => {
    try { localStorage.setItem("aegis_api_key", $("#apikey").value.trim()); } catch {}
    $("#key-row").classList.add("hidden");
    loadRail();
  });
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    railKind = b.dataset.kind; railShown = 12; renderRail();
  }));
  $("#more").addEventListener("click", () => { railShown += 20; renderRail(); });
  $("#share").addEventListener("click", copyLink);
  document.querySelectorAll(".fb button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".fb button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    if (b.dataset.rating === "up") sendFeedback("up");
    else { $("#fb-thanks").classList.add("hidden"); $("#fb-form").classList.remove("hidden"); $("#fb-comment").focus(); }
  }));
  $("#fb-form").addEventListener("submit", (e) => { e.preventDefault(); sendFeedback("down", $("#fb-comment").value.trim()); });

  const shared = new URLSearchParams(location.search).get("q");  // opened from a shared link
  if (shared && shared.trim().length >= 3) ask(shared.trim().slice(0, 300));

  try {
    const h = await api("/health");
    authNeeded = h.auth === "api-key";
    if (authNeeded && !apiKey()) showKeyRow();
    const n = h.matches ? Number(h.matches).toLocaleString("en-IN") : null;
    const latest = h.latest_match_date
      ? new Date(`${h.latest_match_date}T12:00:00`).toLocaleDateString("en-IN", { day: "numeric", month: "long", year: "numeric" })
      : null;
    $("#lede").textContent = `Answers come from the ball-by-ball record of every IPL match since ${h.first_season ?? 2008}` +
      (n ? `: ${n} matches so far${latest ? `, the latest on ${latest}` : ""}` : "") +
      `. New matches are added as they're played, and every answer shows where its facts came from.`;
    if (h.first_season && h.last_season) {
      const years = [];
      for (let y = h.last_season; y >= h.first_season; y--) years.push(`<a href="/seasons/${y}">${y}</a>`);
      $("#yearlinks").innerHTML = years.join("") + `<a href="/seasons">All seasons</a>`;
    }
    $("#engine").textContent = `Engine: ${h.embedder} search, ${h.reranker} reranking, ${h.validator} fact checking.`;
  } catch { /* status is optional */ }
  loadRail();
}

init();
