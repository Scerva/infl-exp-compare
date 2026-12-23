(() => {
  const D = window.RESULTS;
  const $ = id => document.getElementById(id);
  const sig = m => m.p < 0.05;
  const signed = (v, d) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(d);
  const k = v => signed(v * 1000, 1);
  const pval = p => (p < 0.001 ? "<0.001" : p.toFixed(3));
  const byId = Object.fromEntries(D.measures.map(m => [m.id, m]));

  // Headline numbers
  const total = D.measures.length;
  const V = {
    nMeasures: total,
    documents: D.documents.toLocaleString("en-US"),
    nSig: `${D.measures.filter(sig).length} of ${total}`,
    nHolm: `${D.measures.filter(m => m.pHolm < 0.05).length} of ${total}`,
  };
  document.querySelectorAll("[data-v]").forEach(e => { e.textContent = V[e.dataset.v]; });

  // Ranked lists
  const list = (id, rows) => {
    const max = Math.max(...rows.map(r => r.v));
    $(id).innerHTML = rows.map(r => `<div class="rank-row"><span>${r.name}</span><span class="track"><div class="fill${r.sig ? " sig" : ""}" style="width:${100 * r.v / max}%"></div></span><span class="val">${r.label}</span></div>`).join("");
  };
  list("cited", D.mentions.map(m => ({ name: m.name, v: m.n, label: m.n })));
  list("linked", [...D.measures].sort((a, b) => Math.abs(b.t) - Math.abs(a.t)).slice(0, 5)
    .map(m => ({ name: m.name, v: Math.abs(m.t), label: Math.abs(m.t).toFixed(2), sig: sig(m) })));

  const pct = v => Math.round(100 * v) + "%";

  // Pre-registered test
  const tones = ["classifier", "dictionary"];
  const cell = (isNew, tone, f) => f(D.holdout.find(h => h.new === isNew && h.tone === tone));
  const size = isNew => D.holdout.find(h => h.new === isNew).n;
  const effect = h => `${signed(h.effect, 2)}<small>p = ${pval(h.p)}</small>`;
  $("holdout").innerHTML = [
    ["New speeches", `${size(true)} speeches by Reserve Bank presidents`, t => cell(true, t, effect)],
    ["Original documents", `${size(false)} documents, for comparison`, t => cell(false, t, effect)],
    ["Agreement with human labels", `always answering “neutral” scores ${pct(D.accuracy.always_neutral)}`, t => pct(D.accuracy[t])],
  ].map(([name, unit, f]) => `<tr><td>${name}<small>${unit}</small></td>${tones.map(t => `<td class="num">${f(t)}</td>`).join("")}</tr>`).join("");
  const kept = D.rescored.survivors.map(s => `${s.display_name}, where a rise goes with ${s.coef < 0 ? "more dovish" : "more hawkish"} tone`);
  $("rescored").textContent = `Rescoring the original documents with the language model drops SPF CPI 5Y to number ${D.rescored.rank} of ${total}. `
    + (kept.length ? `The only link to survive correction is ${kept.join("; ")}. That is a lead for a future test, not a finding.` : "No link survives correction.");

  // Stress tests
  const checks = [
    ["Allowing for few speakers", "wild cluster bootstrap p-value", s => pval(s.p_bootstrap)],
    ["Correcting for all measures tested", "Holm-adjusted p-value", s => pval(s.p_holm)],
    ["Scrambling the timing", "p-value against time-shifted copies of the same series", s => pval(s.p_placebo)],
    ["Changing the model", `share of ${D.stress[0].n_specs} variants that are significant`, s => pct(s.specs_significant)],
    ["Dropping any one speaker or document type", "lowest t-statistic", s => s.weakest_t_drop_speaker.toFixed(2)],
    ["Dropping any one year", "lowest t-statistic", s => s.weakest_t_drop_year.toFixed(2)],
    ["Dropping any one phrase from the tone dictionary", "lowest t-statistic", s => s.weakest_t_drop_phrase.toFixed(2)],
    ["Forecasting unseen documents", "p-value for beating a simple average", s => pval(s.p_clark_west)],
  ];
  $("stress").innerHTML = checks.map(([name, unit, f]) => `<tr><td>${name}<small>${unit}</small></td>${D.stress.map(s => `<td class="num">${f(s)}</td>`).join("")}</tr>`).join("");

  // Tooltip
  const tip = $("tip");
  const show = (e, html) => {
    tip.innerHTML = html;
    tip.classList.add("on");
    const w = tip.offsetWidth, x = e.clientX + 16;
    tip.style.left = Math.max(8, x + w > innerWidth - 8 ? e.clientX - w - 16 : x) + "px";
    tip.style.top = Math.min(e.clientY + 12, innerHeight - tip.offsetHeight - 8) + "px";
  };
  const hide = () => tip.classList.remove("on");

  const line = (x1, y1, x2, y2, c, w = 1) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="${w}"/>`;
  const text = (x, y, s, anchor = "start", cls = "") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${s}</text>`;

  function drawCoef() {
    const el = $("coef"), W = el.clientWidth, L = 132, R = 12, T = 8, rh = 24;
    const rows = [...D.measures].sort((a, b) => b.coef - a.coef);
    const H = T + rows.length * rh, lo = -12, hi = 8;
    const x = v => L + (v - lo) / (hi - lo) * (W - L - R);
    let s = `<svg viewBox="0 0 ${W} ${H + 24}" height="${H + 24}" role="img" aria-label="Estimated change in Fed tone by measure; values are in the table below">`;
    const ticks = [-12, -8, -4, 0, 4, 8];
    rows.forEach((m, i) => {
      const y = T + i * rh + rh / 2, c = sig(m) ? "var(--accent)" : "var(--mark)";
      s += `<g class="row" data-id="${m.id}"><rect class="hit" x="0" y="${y - rh / 2}" width="${W}" height="${rh}"/>`
        + text(0, y + 4, m.name, "start", "name")
        + `<line x1="${x((m.coef - 1.96 * m.se) * 1000)}" x2="${x((m.coef + 1.96 * m.se) * 1000)}" y1="${y}" y2="${y}" stroke="${sig(m) ? "var(--accent-l)" : "var(--line2)"}" stroke-width="2" stroke-linecap="round"/>`
        + `<circle cx="${x(m.coef * 1000)}" cy="${y}" r="4.5" fill="${c}" stroke="#fff" stroke-width="1"/></g>`;
    });
    ticks.forEach(t => {
      s += `<g pointer-events="none">${line(x(t), T, x(t), H, t ? "rgba(0,0,0,.05)" : "var(--mark)")}${text(x(t), H + 18, t ? signed(t, 0) : "0", "middle")}</g>`;
    });
    el.innerHTML = s + "</svg>";
    el.querySelectorAll(".row").forEach(g => {
      const m = byId[g.dataset.id];
      g.onpointermove = e => show(e, `<b>${m.name}</b>Effect ${k(m.coef)}<br>95% CI ${k(m.coef - 1.96 * m.se)} to ${k(m.coef + 1.96 * m.se)}<br>p = ${pval(m.p)}`);
      g.onpointerleave = hide;
    });
  }

  // Two stacked panels sharing one time axis
  const parse = rows => rows.map(([d, v]) => [Date.parse(d), v]);
  const stance = parse(D.stance), ffr = parse(D.ffr);
  const at = (rows, t) => {
    let lo = 0, hi = rows.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; rows[mid][0] <= t ? lo = mid : hi = mid - 1; }
    return rows[lo];
  };
  function drawTime() {
    const el = $("time"), W = el.clientWidth, L = 40, R = 8;
    const t0 = Date.UTC(2004, 0), t1 = Math.max(stance.at(-1)[0], ffr.at(-1)[0]);
    const x = t => L + (t - t0) / (t1 - t0) * (W - L - R);
    const panels = [
      { rows: stance, top: 28, h: 190, lo: -0.1, hi: 0.15, ticks: [-0.1, -0.05, 0, 0.05, 0.1, 0.15], fmt: v => v ? signed(v, 2) : "0", c: "var(--accent)", title: "Tone score (+ hawkish, − dovish)" },
      { rows: ffr, top: 264, h: 90, lo: 0, hi: 6, ticks: [0, 2, 4, 6], fmt: v => v + "%", c: "var(--text2)", title: "Effective federal funds rate" },
    ];
    let s = `<svg viewBox="0 0 ${W} 380" height="380" role="img" aria-label="Fed tone score and federal funds rate since 2004">`;
    for (const p of panels) {
      p.y = v => p.top + (p.hi - v) / (p.hi - p.lo) * p.h;
      s += text(0, p.top - 14, p.title, "start", "title");
      p.ticks.forEach(t => { s += line(L, p.y(t), W - R, p.y(t), t ? "var(--surface2)" : "var(--line2)") + text(L - 8, p.y(t) + 4, p.fmt(t), "end"); });
      s += `<path fill="none" stroke="${p.c}" stroke-width="1.5" stroke-linejoin="round" d="M${p.rows.map(([t, v]) => x(t).toFixed(1) + "," + p.y(v).toFixed(1)).join("L")}"/>`;
    }
    for (let yr = 2004; yr <= 2026; yr += 4) s += text(x(Date.UTC(yr, 0)), 374, yr, "middle");
    s += `<g id="cross" visibility="hidden"><line y1="28" y2="354" stroke="var(--mark)"/><circle r="4" fill="var(--accent)" stroke="#fff"/><circle r="4" fill="var(--text2)" stroke="#fff"/></g><rect class="hit" x="${L}" y="0" width="${W - L - R}" height="360"/></svg>`;
    el.innerHTML = s;
    const cross = $("cross"), [ln, c1, c2] = cross.children, hit = el.querySelector(".hit");
    hit.onpointermove = e => {
      const px = e.clientX - el.getBoundingClientRect().left;
      const t = t0 + (px - L) / (W - L - R) * (t1 - t0);
      const a = at(stance, t), b = at(ffr, t), X = x(t);
      cross.setAttribute("visibility", "visible");
      ln.setAttribute("x1", X); ln.setAttribute("x2", X);
      c1.setAttribute("cx", X); c1.setAttribute("cy", panels[0].y(a[1]));
      c2.setAttribute("cx", X); c2.setAttribute("cy", panels[1].y(b[1]));
      const when = new Date(t).toLocaleDateString("en-US", { month: "short", year: "numeric", timeZone: "UTC" });
      show(e, `<b>${when}</b>Tone ${signed(a[1], 3)}<br>Funds rate ${b[1].toFixed(2)}%`);
    };
    hit.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); hide(); };
  }

  // Sortable table
  const HZ = { near: 0, medium: 1, long: 2 };
  const cols = [
    ["Measure", m => m.name, m => m.name, ""],
    ["Source", m => m.family, m => m.family, "cap"],
    ["Horizon", m => HZ[m.horizon], m => m.horizon, "cap"],
    ["Effect", m => m.coef, m => k(m.coef), "num"],
    ["t-stat", m => Math.abs(m.t), m => signed(m.t, 2), "num"],
    ["p-value", m => m.p, m => pval(m.p), "num"],
    ["Same sign", m => m.same, m => pct(m.same), "num"],
    ["Documents", m => m.n, m => m.n.toLocaleString("en-US"), "num"],
    ["Since", m => +m.start, m => m.start, "num"],
  ];
  let sort = 4, dir = -1;
  function drawTable() {
    $("thead").innerHTML = cols.map((c, i) => `<th class="${c[3] === "num" ? "num" : ""}"${i === sort ? ` aria-sort="${dir > 0 ? "ascending" : "descending"}"` : ""}><button data-i="${i}">${c[0]}${i === sort ? (dir > 0 ? " ↑" : " ↓") : ""}</button></th>`).join("");
    const key = cols[sort][1];
    $("tbody").innerHTML = [...D.measures].sort((a, b) => (key(a) > key(b) ? 1 : key(a) < key(b) ? -1 : 0) * dir)
      .map(m => `<tr class="${sig(m) ? "sig" : ""}">${cols.map(c => `<td class="${c[3]}">${c[2](m)}</td>`).join("")}</tr>`).join("");
  }
  $("thead").onclick = e => {
    const b = e.target.closest("button");
    if (!b) return;
    const i = +b.dataset.i;
    if (i === sort) dir = -dir; else { sort = i; dir = cols[i][3] === "num" && i !== 5 ? -1 : 1; }
    drawTable();
    $("thead").querySelector(`[data-i="${i}"]`).focus();
  };

  const draw = () => { drawCoef(); drawTime(); };
  drawTable(); draw();
  addEventListener("resize", draw);
})();
