const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const askLink = (q) => `/?q=${encodeURIComponent(q)}`;

function apiKey() { try { return localStorage.getItem("aegis_api_key") || ""; } catch { return ""; } }

async function api(path) {
  const headers = {};
  if (apiKey()) headers["X-API-Key"] = apiKey();
  const res = await fetch(path, { headers });
  if (res.status === 401) { $("#key-row").classList.remove("hidden"); throw new Error("This site needs an access key. Paste it above."); }
  if (res.status === 404) throw new Error("There are no matches for that season in the data.");
  if (!res.ok) throw new Error(`The server returned an error (${res.status}). Try again in a moment.`);
  return res.json();
}

function niceDate(iso) {
  const d = new Date(`${iso}T12:00:00`);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
}

function shortDate(iso) {
  const d = new Date(`${iso}T12:00:00`);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString("en-IN", { day: "numeric", month: "short" });
}

function yearsNav(index, current) {
  $("#sp-years").innerHTML = index
    .map((s) => `<a href="/seasons/${s.season}"${s.season === current ? ' aria-current="page"' : ""}>${s.season}</a>`)
    .join("");
}

// ------------------------------------------------------------------ all seasons
function renderIndex(index) {
  document.title = "IPL seasons | AegisIQ";
  $("#sp-main").innerHTML = `
    <section class="sp-section">
      <h2>Champions, season by season</h2>
      <ol class="sp-roll">
        ${index.map((s) => `
          <li><a href="/seasons/${s.season}">
            <span class="sp-roll-year">${s.season}</span>
            <span class="sp-roll-team">${s.in_progress ? "Season in progress" : esc(s.champion)}</span>
            <span class="sp-roll-note">${s.in_progress ? `${s.matches} matches so far` : `beat ${esc(s.runner_up)} in the final`}</span>
          </a></li>`).join("")}
      </ol>
    </section>`;
}

// ------------------------------------------------------------------ one season
function scoreLine(team, score, winner) {
  return `<span class="sp-team${team === winner ? " won" : ""}">${esc(team)}</span> <span class="sp-score">${esc(score ?? "")}</span>`;
}

function renderSeason(d) {
  document.title = `IPL ${d.season} | AegisIQ`;
  $("#sp-title").textContent = `IPL ${d.season}`;
  $("#sp-lede").textContent = d.in_progress
    ? `Season in progress: ${d.matches_played} matches played so far, up to ${niceDate(d.last_date)}. Updated as new matches are added.`
    : `${d.champion} won the title, beating ${d.runner_up} in the final. ${d.teams} teams, ${d.matches_played} matches, ` +
      `${niceDate(d.first_date)} to ${niceDate(d.last_date)}.`;

  const f = d.final;
  const finalHtml = f ? `
    <section class="sp-section sp-final">
      <h2>The final</h2>
      <p class="sp-final-meta">${niceDate(f.date)}, ${esc(f.venue)}</p>
      <p class="sp-final-score">${scoreLine(f.team1, f.score1, f.winner)}<br>${scoreLine(f.team2, f.score2, f.winner)}</p>
      <p>${esc(f.result)}${f.player_of_match ? ` Player of the match: ${esc(f.player_of_match)}.` : ""}</p>
      <p><a href="${askLink(f.question)}">Read about this match</a></p>
    </section>` : "";

  const honours = `
    <section class="sp-section sp-honours" aria-labelledby="honours-title">
      <h2 id="honours-title">Honours board</h2>
      <dl>
        ${d.awards.map((a) => `
          <div class="sp-award">
            <dt>${esc(a.title)}${a.note ? ` <span>${esc(a.note)}</span>` : ""}</dt>
            <dd><strong>${esc(a.player)}</strong>${a.team ? ` <span class="sp-award-team">${esc(a.team)}</span>` : ""}</dd>
            <dd class="sp-award-value">${esc(a.value)}${a.detail ? ` <span>${esc(a.detail)}</span>` : ""}</dd>
          </div>`).join("")}
      </dl>
      ${d.honours_note ? `<p class="sp-honours-note">${esc(d.honours_note)}</p>` : ""}
    </section>`;

  const table = `
    <section class="sp-section">
      <h2>Points table</h2>
      <p class="sp-note">League stage. Points and net run rate are worked out from the match results, so they can
        differ slightly from the official table (for example after rain-affected games).</p>
      <div class="sp-scroll"><table class="sp-table">
        <thead><tr><th scope="col">#</th><th scope="col">Team</th><th scope="col">P</th><th scope="col">W</th>
          <th scope="col">L</th><th scope="col">NR</th><th scope="col">Pts</th><th scope="col">NRR</th></tr></thead>
        <tbody>${d.table.map((t) => `
          <tr${t.qualified ? ' class="q"' : ""}><td>${t.position}</td><th scope="row">${esc(t.team)}${t.qualified ? ' <span class="sp-q" title="Reached the playoffs">Playoffs</span>' : ""}</th>
          <td>${t.played}</td><td>${t.won}</td><td>${t.lost}</td><td>${t.no_result}</td><td><strong>${t.points}</strong></td>
          <td>${t.nrr >= 0 ? "+" : ""}${t.nrr.toFixed(3)}</td></tr>`).join("")}
        </tbody>
      </table></div>
    </section>`;

  const matches = `
    <section class="sp-section" id="matches">
      <div class="sp-head">
        <h2>Every match</h2>
        <div class="sp-filter" role="group" aria-label="Show">
          <button type="button" data-show="all" aria-pressed="true">All ${d.matches.length}</button>
          <button type="button" data-show="playoff" aria-pressed="false">Playoffs</button>
        </div>
      </div>
      <ol class="sp-matches">
        ${d.matches.slice().reverse().map((m) => `
          <li data-stage="${m.stage}"><a href="${askLink(m.question)}">
            <span class="sp-m-when">${shortDate(m.date)}<br><span>${esc(m.label)}</span></span>
            <span class="sp-m-teams">${scoreLine(m.team1, m.score1, m.winner)}<br>${scoreLine(m.team2, m.score2, m.winner)}</span>
            <span class="sp-m-result">${esc(m.result)}${m.player_of_match ? `<br><span>Player of the match: ${esc(m.player_of_match)}</span>` : ""}</span>
          </a></li>`).join("")}
      </ol>
      <p class="sp-note">Click a match to read its report and ask follow-up questions.</p>
    </section>`;

  $("#sp-main").innerHTML = `<div class="sp-grid"><div>${finalHtml}${honours}</div><div>${table}</div></div>${matches}`;
  document.querySelectorAll(".sp-filter button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".sp-filter button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    document.querySelectorAll(".sp-matches li").forEach((li) => {
      li.hidden = b.dataset.show === "playoff" && li.dataset.stage !== "playoff";
    });
  }));
}

async function load() {
  const m = location.pathname.match(/\/seasons\/(\d{4})/);
  const year = m ? Number(m[1]) : null;
  try {
    const index = await api("/api/seasons");
    yearsNav(index, year);
    if (year) renderSeason(await api(`/api/seasons/${year}`));
    else renderIndex(index);
  } catch (e) {
    $("#sp-main").innerHTML = `<p>${esc(e.message)}</p>`;
  }
}

$("#apikey").value = apiKey();
$("#save-key").addEventListener("click", () => {
  try { localStorage.setItem("aegis_api_key", $("#apikey").value.trim()); } catch {}
  $("#key-row").classList.add("hidden");
  load();
});
load();
