/* NewsSense AI — Editorial Intelligence Front End (Vanilla JS, no build step).
   Preserves all FastAPI endpoints, hash routing, and ML/NLP workflows. */
"use strict";

// Project credits shown on the About page. Edit these for your submission.
const PROJECT = {
  title: "NewsSense AI: Comparative Analysis of Traditional, Neural, and Transformer-Based Techniques for Intelligent News Classification",
  team: ["Umm-e-Aimen (FA23-BCS-027)", "Team member 2 (registration no.)"],
  course: "Natural Language Processing, semester project",
  supervisor: "Miss Tehreem Khalil",
  university: "COMSATS University Islamabad, Attock Campus",
};

const CATS = ["World", "Sports", "Business", "Sci/Tech"];
const CAT_HEX = ["#2563EB", "#0D9488", "#D97706", "#7C3AED"];
const MODEL_HEX = { "TF-IDF + SVM": "#3730A3", "fastText": "#0D9488", "BERT": "#1E1B4B" };
const KEY_FAMILY = {
  svm_unigram: "TF-IDF + SVM",
  svm_bigram: "TF-IDF + SVM",
  fasttext_unigram: "fastText",
  fasttext_bigram: "fastText",
  bert: "BERT",
};
const KEY_LABEL = {
  svm_unigram: "TF-IDF + SVM (unigrams)",
  svm_bigram: "TF-IDF + SVM (uni+bigrams)",
  fasttext_unigram: "fastText (unigrams)",
  fasttext_bigram: "fastText (bigrams)",
  bert: "BERT (fine-tuned)",
};
const PAGE_TITLES = {
  classify: "Classify News",
  desk: "Live Desk",
  review: "Review Queue",
  improve: "Routing & Retraining",
  results: "Model Results",
  about: "About Project",
};
const SAMPLES = [
  "Apple reports record revenue after strong iPhone sales.",
  "Technology company announces a major financial investment in AI.",
  "Pakistan beat Australia by five wickets to win the tri-series final in Lahore.",
  "UN Security Council meets to discuss a ceasefire proposal for the region.",
  "NASA probe sends back the first close-up images of a distant asteroid.",
  "Oil prices climb as investors worry about supply cuts by major producers.",
];

const state = {
  status: null,
  metrics: null,
  charts: [],
  queueIndex: 0,
  keyHandler: null,
  deskTimer: null,
};

// ---------- DOM & Formatting Helpers ----------
function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

function svgIcon(paths, size = 17) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.9");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = paths;
  return svg;
}

const pct = (x, d = 0) => (x === null || x === undefined ? "–" : (100 * x).toFixed(d) + "%");
const fix = (x, d = 4) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
const secs = (s) => (s === null || s === undefined ? "–" : s < 60 ? `${s.toFixed(1)} s` : `${(s / 60).toFixed(1)} min`);
const ratio = (r) => (r >= 10 ? `${r.toFixed(0)}×` : `${r.toFixed(r >= 1 ? 1 : 2)}×`);
const sec = (i) => h("span", { class: `sec s${i}` }, h("span", { class: "sq" }), CATS[i]);
const ago = (iso) => {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  return s < 60 ? "just now" : s < 3600 ? `${Math.round(s / 60)} min ago` : s < 86400 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} d ago`;
};

async function api(path, body, method) {
  const opts = body === undefined
    ? { method: method || "GET" }
    : { method: method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let res;
  try {
    res = await fetch(path, opts);
  } catch (_) {
    throw new Error("The NewsSense server is not running. Start it with RUN_ME.bat.");
  }
  let data = null;
  try { data = await res.json(); } catch (_) { /* non-JSON */ }
  if (!res.ok) {
    let msg = data && data.detail ? data.detail : `Request failed (${res.status})`;
    if (Array.isArray(msg)) msg = msg.map((d) => d.msg).join("; ");
    throw new Error(msg);
  }
  return data;
}

function toast(msg, isError) {
  document.querySelectorAll(".toast").forEach((t) => t.remove());
  const t = h("div", { class: "toast" + (isError ? " err" : ""), role: "status", "aria-live": "polite" }, msg);
  document.body.append(t);
  setTimeout(() => t.remove(), isError ? 6000 : 3200);
}

function destroyCharts() {
  state.charts.forEach((c) => c.destroy());
  state.charts = [];
}

function chart(canvas, config) {
  if (typeof Chart === "undefined") return null;
  Chart.defaults.font.family = '"Inter", "Public Sans", system-ui, sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.color = "#475569";
  Chart.defaults.borderColor = "#E8ECF2";

  const opts = config.options || {};
  opts.plugins = opts.plugins || {};
  opts.plugins.tooltip = Object.assign({
    backgroundColor: "#141328",
    titleColor: "#FFFFFF",
    bodyColor: "#FFFFFF",
    padding: 11,
    cornerRadius: 10,
    displayColors: true,
  }, opts.plugins.tooltip || {});
  config.options = opts;

  const c = new Chart(canvas, config);
  state.charts.push(c);
  return c;
}

function pbar(probs, thin) {
  return h("div", {
    class: "pbar" + (thin ? " thin" : ""),
    role: "img",
    "aria-label": probs.map((p, i) => `${CATS[i]} ${pct(p)}`).join(", "),
  }, probs.map((p, i) => h("span", {
    class: `s${i}`,
    style: `width:${(100 * p).toFixed(2)}%`,
    title: `${CATS[i]}: ${pct(p, 1)}`,
  })));
}

const hasModel = () => Boolean(state.status && state.status.deployed);

function noModels() {
  return h("div", { class: "notice" },
    h("h2", { style: "margin-bottom:6px" }, "No trained models available"),
    h("p", { class: "muted", style: "margin:0" },
      "Double-click ", h("code", {}, "RUN_ME.bat"), " or run ", h("code", {}, "python scripts/train.py"), ", then reload this page."));
}

// ---------- Sidebar Collapse & Mobile Drawer ----------
function initShellControls() {
  const shell = document.getElementById("shell");
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("drawer-backdrop");
  const openBtn = document.getElementById("nav-toggle");
  const closeBtn = document.getElementById("drawer-close");
  const collapseBtn = document.getElementById("collapse-toggle");
  const contentWrap = document.getElementById("content-wrap");
  const mq = window.matchMedia("(max-width: 900px)");

  if (localStorage.getItem("ns_sidebar_collapsed") === "1") {
    shell.classList.add("collapsed");
    collapseBtn.setAttribute("aria-expanded", "false");
  }

  collapseBtn.addEventListener("click", () => {
    const collapsed = shell.classList.toggle("collapsed");
    collapseBtn.setAttribute("aria-expanded", String(!collapsed));
    localStorage.setItem("ns_sidebar_collapsed", collapsed ? "1" : "0");
  });

  function syncRole() {
    if (mq.matches) {
      if (!sidebar.classList.contains("open")) sidebar.setAttribute("role", "dialog");
    } else {
      closeDrawer(false);
      sidebar.removeAttribute("role");
      sidebar.removeAttribute("aria-modal");
    }
  }

  function openDrawer() {
    if (!mq.matches) return;
    sidebar.classList.add("open");
    sidebar.setAttribute("role", "dialog");
    sidebar.setAttribute("aria-modal", "true");
    backdrop.hidden = false;
    requestAnimationFrame(() => backdrop.classList.add("open"));
    contentWrap.inert = true;
    openBtn.setAttribute("aria-expanded", "true");
    closeBtn.focus();
  }

  function closeDrawer(restoreFocus = true) {
    if (!sidebar.classList.contains("open")) return;
    sidebar.classList.remove("open");
    sidebar.removeAttribute("aria-modal");
    backdrop.classList.remove("open");
    contentWrap.inert = false;
    openBtn.setAttribute("aria-expanded", "false");
    setTimeout(() => { if (!sidebar.classList.contains("open")) backdrop.hidden = true; }, 220);
    if (restoreFocus && mq.matches) openBtn.focus();
  }

  openBtn.addEventListener("click", openDrawer);
  closeBtn.addEventListener("click", () => closeDrawer(true));
  backdrop.addEventListener("click", () => closeDrawer(true));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && sidebar.classList.contains("open")) closeDrawer(true);
  });
  sidebar.querySelectorAll(".nav a").forEach((a) => {
    a.addEventListener("click", () => { if (mq.matches) closeDrawer(false); });
  });
  mq.addEventListener("change", syncRole);
  syncRole();
}

// ---------- Sidebar & Header Status ----------
async function refreshStatus() {
  try { state.status = await api("/api/status"); } catch (_) { state.status = null; }
  const s = state.status;
  const box = document.getElementById("system-status");
  const count = document.getElementById("queue-count");
  const dot = document.getElementById("sys-dot");
  const topbarStatus = document.getElementById("topbar-status");

  if (!s) {
    dot.className = "sys-dot err";
    box.replaceChildren(h("dt", {}, "Server"), h("dd", {}, "Offline"));
    topbarStatus.replaceChildren(h("span", { class: "sys-pill" }, "Server offline"));
    return;
  }

  dot.className = s.deployed ? "sys-dot ok" : "sys-dot err";
  count.hidden = !s.counts.pending;
  count.textContent = s.counts.pending;

  box.replaceChildren(
    h("dt", {}, "Model"), h("dd", {}, s.deployed ? s.deployed.family : "None"),
    h("dt", {}, "Threshold"), h("dd", { class: "num" }, s.threshold ? s.threshold.toFixed(2) : "–"),
    h("dt", {}, "In Review"), h("dd", { class: "num" }, s.counts.pending));

  topbarStatus.replaceChildren(
    h("span", { class: "sys-pill num" }, "Verified: ", h("strong", {}, s.counts.verified.toLocaleString())),
    s.counts.pending
      ? h("a", { class: "sys-pill num", href: "#/review", style: "text-decoration:none; color:var(--danger); font-weight:600" }, `${s.counts.pending} in review`)
      : h("span", { class: "sys-pill" }, "Queue clear"));
}

// ---------- Page 1: Classify News ----------
function renderClassify(main) {
  const s = state.status;
  const c = s.counts;
  const input = h("textarea", {
    class: "story-input",
    id: "article",
    placeholder: "Paste a news headline or full article text here...",
    "aria-label": "News article text",
  });
  const counter = h("span", { class: "num" }, "0 words · 0 characters");
  const go = h("button", { class: "btn", type: "button", onclick: run }, "Classify Article");
  const clearBtn = h("button", {
    class: "btn ghost",
    type: "button",
    onclick: () => {
      input.value = "";
      updateCounter();
      renderEmptyPred();
      analysisBox.replaceChildren();
      input.focus();
    },
  }, "Clear");

  const predCard = h("section", { class: "card", "aria-live": "polite" });
  const recentCard = h("section", { class: "card compact" });
  const analysisBox = h("div", { "aria-live": "polite" });

  function updateCounter() {
    const val = input.value;
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;
    counter.textContent = `${words} ${words === 1 ? "word" : "words"} · ${val.length} characters`;
  }
  input.addEventListener("input", updateCounter);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run();
  });

  function renderEmptyPred() {
    predCard.replaceChildren(
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Prediction Result"),
          h("p", { class: "card-sub" }, "Calibrated category & confidence routing"))),
      h("div", { class: "pred-empty" },
        h("div", { class: "pred-empty-icon" },
          svgIcon('<path d="M12 3l1.9 5.8a2 2 0 0 0 1.3 1.3L21 12l-5.8 1.9a2 2 0 0 0-1.3 1.3L12 21l-1.9-5.8a2 2 0 0 0-1.3-1.3L3 12l5.8-1.9a2 2 0 0 0 1.3-1.3L12 3z"/>', 24)),
        h("h3", {}, "Ready for Analysis"),
        h("p", {}, "Submit an article or select a sample chip to view calibrated probabilities, confidence routing, and explanations.")));
  }

  main.append(
    h("header", { class: "page-head" },
      h("div", { class: "page-head-text" },
        h("h1", {}, "News Intelligence"),
        h("p", {}, "Classify, understand and manage news articles."))),
    ...(!hasModel() ? [noModels()] : [
      h("div", { class: "kpi-grid" },
        h("div", { class: "kpi-card card-highlight" },
          h("div", { class: "deco-rings" }),
          h("div", { class: "kpi-top" },
            h("span", { class: "k" }, "Active Model"),
            h("span", { class: "kpi-icon" }, svgIcon('<path d="M12 2v4"/><path d="m16.2 7.8 2.9-2.9"/><path d="M18 12h4"/><path d="m16.2 16.2 2.9 2.9"/><path d="M12 18v4"/><path d="m4.9 19.1 2.9-2.9"/><path d="M2 12h4"/><path d="m4.9 4.9 2.9 2.9"/>', 16))),
          h("div", { class: "v", style: "font-size:21px" }, s.deployed.family),
          h("div", { class: "sub num" }, `Val. Macro-F1 ${fix(s.deployed.val_macro_f1, 4)}`)),
        h("div", { class: "kpi-card" },
          h("div", { class: "kpi-top" },
            h("span", { class: "k" }, "Total Classified"),
            h("span", { class: "kpi-icon" }, svgIcon('<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/>', 16))),
          h("div", { class: "v num" }, c.total.toLocaleString()),
          h("div", { class: "sub num" }, c.total ? `${pct(c.auto / c.total)} auto-filed` : "No articles yet")),
        h("div", { class: "kpi-card" },
          h("div", { class: "kpi-top" },
            h("span", { class: "k" }, "Pending Review"),
            h("span", { class: "kpi-icon" }, svgIcon('<polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>', 16))),
          h("div", { class: "v num" + (c.pending ? " alert" : "") }, c.pending.toLocaleString()),
          h("div", { class: "sub" }, h("a", { href: "#/review" }, "Open review queue"))),
        h("div", { class: "kpi-card" },
          h("div", { class: "kpi-top" },
            h("span", { class: "k" }, "Verified Labels"),
            h("span", { class: "kpi-icon" }, svgIcon('<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>', 16))),
          h("div", { class: "v num" }, c.verified.toLocaleString()),
          h("div", { class: "sub" }, "Stored for retraining"))),

      h("div", { class: "bento-classify" },
        h("section", { class: "card" },
          h("div", { class: "card-head" },
            h("div", {},
              h("h2", { class: "card-title" }, "Analyze an Article"),
              h("p", { class: "card-sub" }, `Paste text below. ${s.deployed.family} routes uncertain stories to human review.`))),
          input,
          h("div", { class: "input-meta" }, counter, h("span", {}, "Ctrl+Enter to classify")),
          h("div", { class: "samples" },
            h("div", { class: "samples-head" }, "Quick Samples"),
            h("div", { class: "sample-list" },
              SAMPLES.map((t) => h("button", {
                class: "sample-chip",
                type: "button",
                onclick: () => { input.value = t; updateCounter(); run(); },
              }, t)))),
          h("div", { class: "row" }, go, clearBtn)),
        h("div", { class: "bento-stack" },
          predCard,
          recentCard)),
      analysisBox,
    ])
  );

  if (hasModel()) {
    renderEmptyPred();
    loadRecent();
  }

  async function loadRecent() {
    let items = [];
    try { items = (await api("/api/recent?limit=5")).items; } catch (_) { /* ignore */ }
    recentCard.replaceChildren(
      h("div", { class: "card-head", style: "margin-bottom:10px" },
        h("div", {},
          h("h2", { class: "card-title" }, "Recent Decisions"),
          h("p", { class: "card-sub" }, "Latest classified stories"))),
      items.length
        ? h("div", { class: "recent-list" }, items.map((it) => h("div", { class: "recent-row" },
            h("div", { class: "t" }, it.text),
            h("div", { class: "m" },
              sec(it.predicted),
              h("span", { class: "num" }, pct(it.confidence, 1)),
              h("span", { class: "spacer" }),
              h("span", { class: "badge " + it.status }, it.status === "pending" ? "Review" : it.status === "reviewed" ? "Verified" : "Auto-filed")))))
        : h("p", { class: "muted small", style: "margin:0" }, "No articles classified yet."));
  }

  async function run() {
    const text = input.value.trim();
    if (text.length < 3) {
      toast("Paste a headline or news article with at least a few words.", true);
      input.focus();
      return;
    }
    go.disabled = true;
    go.setAttribute("aria-busy", "true");
    go.replaceChildren(h("span", { class: "spin" }), "Classifying...");
    try {
      const r = await api("/api/classify", { text });
      renderPredictionCard(r);
      analysisBox.replaceChildren(renderDetailedBento(r));
      await refreshStatus();
      loadRecent();
    } catch (e) {
      toast(e.message, true);
    } finally {
      go.disabled = false;
      go.removeAttribute("aria-busy");
      go.replaceChildren("Classify Article");
    }
  }

  function renderPredictionCard(r) {
    const c = r.predicted;
    const auto = r.status === "auto";
    predCard.replaceChildren(
      h("div", { class: "card-head", style: "margin-bottom:12px" },
        h("div", {},
          h("h2", { class: "card-title" }, "Prediction Result"),
          h("p", { class: "card-sub" }, `${r.model} · ${r.latency_ms.toFixed(0)} ms`)),
        h("span", { class: "badge " + r.status }, auto ? "Auto-filed" : "Needs Review")),
      h("div", { class: "pred-box" },
        h("div", { class: "pred-cat-panel" },
          h("div", { class: `pred-cat-name s${c}` }, h("span", { class: "sq" }), CATS[c]),
          h("span", { class: "small muted" }, "Predicted Section")),
        meter(r.confidence, r.threshold)));
    predCard.classList.remove("press-flash");
    void predCard.offsetWidth;
    predCard.classList.add("press-flash");
  }
}

function meter(conf, threshold) {
  const radius = 38;
  const circ = 2 * Math.PI * radius;
  const fillBar = h("div", { class: "meter-fill", style: "width:0%" });

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "ring-svg");
  svg.setAttribute("viewBox", "0 0 92 92");
  const track = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  track.setAttribute("class", "ring-track");
  track.setAttribute("cx", "46");
  track.setAttribute("cy", "46");
  track.setAttribute("r", String(radius));
  const fillEl = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  fillEl.setAttribute("class", "ring-fill");
  fillEl.setAttribute("cx", "46");
  fillEl.setAttribute("cy", "46");
  fillEl.setAttribute("r", String(radius));
  fillEl.setAttribute("stroke-dasharray", circ.toFixed(2));
  fillEl.setAttribute("stroke-dashoffset", circ.toFixed(2));
  svg.append(track, fillEl);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    fillEl.setAttribute("stroke-dashoffset", (circ * (1 - conf)).toFixed(2));
    fillBar.style.width = `${(100 * conf).toFixed(1)}%`;
  }));

  return h("div", { class: "conf-row" },
    h("div", { class: "ring-wrap", role: "img", "aria-label": `Confidence ${pct(conf, 1)}, review threshold ${pct(threshold)}` },
      svg,
      h("div", { class: "ring-center" },
        h("div", { class: "ring-val num" }, pct(conf, 1)),
        h("div", { class: "ring-lbl" }, "Confidence"))),
    h("div", { class: "meter" },
      h("div", { class: "meter-top" },
        h("span", {}, "Review threshold"),
        h("span", { class: "num", style: "font-weight:600" }, pct(threshold))),
      h("div", { class: "meter-track" },
        fillBar,
        h("div", { class: "meter-notch", style: `left:calc(${(100 * threshold).toFixed(1)}% - 1px)` })),
      h("p", { class: "meter-note" },
        conf >= threshold ? "At or above threshold — filed automatically." : "Below threshold — routed to human review.")));
}

function renderDetailedBento(r) {
  const c = r.predicted;
  const auto = r.status === "auto";
  const why = r.explanation;
  const maxS = Math.max(1e-9, ...why.words.map((w) => Math.abs(w.s)));

  const correct = h("div", { class: "correct" },
    CATS.map((name, i) => h("button", {
      class: `sec-btn s${i}` + (i === c ? " guess" : ""),
      type: "button",
      onclick: async (e) => {
        const box = e.target.closest(".correct");
        try {
          await api("/api/review", { id: r.id, label: i });
          box.replaceChildren(
            h("span", { class: "badge auto" }, "Saved"),
            h("span", { class: "small muted" }, "Verified as ", sec(i), " for future retraining."));
          toast(i === c ? `Confirmed as ${CATS[i]}.` : `Corrected to ${CATS[i]}.`);
          refreshStatus();
        } catch (err) { toast(err.message, true); }
      },
    }, h("span", { class: "sq" }), name)));

  const ins = r.insights;
  const groups = {};
  if (ins) ins.entities.forEach((e) => { (groups[e.group] = groups[e.group] || []).push(e.text); });
  const sm = ins ? ins.summary : null;

  return h("div", { class: "bento-analysis page-enter" },
    h("section", { class: "card span-5" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Category Probabilities"),
          h("p", { class: "card-sub" }, `Calibrated scores from ${r.model}`))),
      h("div", { class: "probs" }, r.probs.map((p, i) => h("div", { class: `prob s${i}` + (i === c ? " top" : "") },
        sec(i),
        h("span", { class: "t" }, h("span", { style: `width:${(100 * p).toFixed(2)}%` })),
        h("span", { class: "num" }, pct(p, 1)))))),

    h("section", { class: "card span-7" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, `Explainable AI — Why ${CATS[why.target]}?`),
          h("p", { class: "card-sub" }, `Word occlusion impact on ${why.family}'s confidence`))),
      h("div", { class: "why-legend" },
        h("span", { class: "why-swatch" }, h("i", { style: `background:${CAT_HEX[why.target]}66` }), `Supports ${CATS[why.target]}`),
        h("span", { class: "why-swatch" }, h("span", { style: "text-decoration:underline dotted var(--danger); text-underline-offset:3px" }, "word"), `Points away`)),
      h("p", { class: "why" }, why.words.map((w) => {
        if (w.s > 0.01) {
          const a = Math.round((0.14 + 0.52 * (w.s / maxS)) * 255).toString(16).padStart(2, "0");
          return [h("mark", { style: `background:${CAT_HEX[why.target]}${a}`, title: `Confidence drops ${pct(w.s, 1)} without this word` }, w.w), " "];
        }
        if (w.s < -0.03) return [h("mark", { class: "neg", title: `Confidence rises ${pct(-w.s, 1)} without this word` }, w.w), " "];
        return w.w + " ";
      }))),

    ins ? [
      h("section", { class: "card span-6" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Named Entities & Sources"),
            h("p", { class: "card-sub" }, `Extracted via ${ins.ner_method}`))),
        ins.entities.length
          ? h("dl", { class: "ents" }, GROUP_ORDER.filter((g) => groups[g]).map((g) => [
              h("dt", {}, g),
              h("dd", {}, groups[g].map((t) => h("span", { class: "ent" + (g === "News sources" ? " src" : "") }, t))),
            ]))
          : h("p", { class: "muted small" }, "No named entities detected."),
        groups["News sources"] ? h("p", { class: "note" }, "News sources (e.g. Reuters) indicate the wire agency.") : null),

      h("section", { class: "card span-6" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Keywords & Summary"),
            h("p", { class: "card-sub" }, `Keywords via ${ins.keyword_method}`))),
        sm && sm.sentences.length
          ? h("blockquote", { class: "summary-quote" }, sm.sentences.join(" "))
          : h("p", { class: "note", style: "margin:0 0 12px" }, `Summary: ${sm.reason}.`),
        ins.keywords.length
          ? ins.keywords.map((k) => h("div", { class: "kw" },
              h("span", {}, k.term),
              h("span", { class: "t" }, h("span", { style: `width:${(100 * k.weight).toFixed(1)}%` })),
              h("span", { class: "num faint" }, k.weight.toFixed(2))))
          : h("p", { class: "muted small" }, "No keywords extracted.")),
    ] : null,

    h("section", { class: "card span-12" },
      h("div", { class: "row", style: "justify-content:space-between" },
        h("div", {},
          h("h2", { class: "card-title" }, "Human Feedback"),
          h("p", { class: "card-sub" }, auto ? "Confirm or correct the section to store a verified training label." : "Flagged for human verification — select the correct section.")),
        correct)));
}

const GROUP_ORDER = ["People", "Organisations", "Places", "Groups", "Events", "Products", "Figures", "Dates", "Names", "News sources"];

// ---------- Page 2: Live Desk ----------
function renderDesk(main) {
  const n = h("select", { "aria-label": "Number of stories per replay" },
    [10, 20, 50, 100].map((v) => h("option", { value: v, selected: v === 20 }, `${v} stories`)));
  const truth = h("input", { type: "checkbox", id: "truth" });
  const go = h("button", { class: "btn", type: "button", onclick: replay }, "Replay Stories");
  const autoBtn = h("button", { class: "btn ghost", type: "button", onclick: toggleAuto }, "Start Auto-Replay");
  const metrics = h("div");
  const trend = h("div");
  const table = h("div");
  let last = [];
  truth.addEventListener("change", () => draw(last, false));

  const batch = h("textarea", {
    class: "story-input",
    style: "min-height:110px",
    placeholder: "Paste one news story per line...",
    "aria-label": "Batch news stories",
  });
  const file = h("input", { type: "file", accept: ".csv,.txt", "aria-label": "Upload a CSV or text file" });
  file.addEventListener("change", async () => {
    const f = file.files[0];
    if (!f) return;
    const lines = (await f.text())
      .split(/\r?\n/)
      .map((l) => l.replace(/^"|"$/g, "").split(/","|\t/)[0].trim())
      .filter((l) => l.length > 2);
    batch.value = lines.slice(0, 500).join("\n");
    toast(`Loaded ${Math.min(500, lines.length)} stories from ${f.name}.`);
  });
  const batchGo = h("button", { class: "btn", type: "button", onclick: runBatch }, "Classify Batch");

  main.append(
    h("header", { class: "page-head" },
      h("div", { class: "page-head-text" },
        h("h1", {}, "Live Desk"),
        h("p", {}, "Simulated news wire replaying AG News test dataset stories, plus batch and CSV classification."))),
    ...(!hasModel() ? [noModels()] : [
      h("section", { class: "card" },
        h("div", { class: "row", style: "justify-content:space-between" },
          h("div", { class: "row" },
            go,
            autoBtn,
            n,
            h("label", { class: "inline", for: "truth" }, truth, "Show true sections (simulation)")),
          h("span", { class: "badge auto" }, "Simulated AG News Test Feed"))),
      metrics,
      trend,
      table,
      h("section", { class: "card block" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Batch & CSV Classification"),
            h("p", { class: "card-sub" }, "Paste stories (one per line) or upload a CSV/text file (first column, up to 500 stories)."))),
        batch,
        h("div", { class: "row", style: "margin-top:12px" }, batchGo, file)),
    ])
  );

  function toggleAuto() {
    if (state.deskTimer) {
      clearInterval(state.deskTimer);
      state.deskTimer = null;
      autoBtn.textContent = "Start Auto-Replay";
      autoBtn.className = "btn ghost";
    } else {
      replay();
      state.deskTimer = setInterval(replay, 5000);
      autoBtn.textContent = "Stop Auto-Replay";
      autoBtn.className = "btn danger";
    }
  }

  async function replay() {
    go.disabled = true;
    go.setAttribute("aria-busy", "true");
    try {
      const r = await api("/api/stream", { n: Number(n.value) });
      last = r.items;
      draw(last, true);
      showTrend(r.trending);
      refreshStatus();
    } catch (e) {
      if (state.deskTimer) toggleAuto();
      toast(e.message, true);
    } finally {
      go.disabled = false;
      go.removeAttribute("aria-busy");
    }
  }

  async function runBatch() {
    const texts = batch.value.split(/\n/).map((t) => t.trim()).filter(Boolean);
    if (!texts.length) { toast("Paste at least one story or upload a file.", true); return; }
    batchGo.disabled = true;
    batchGo.setAttribute("aria-busy", "true");
    batchGo.replaceChildren(h("span", { class: "spin" }), "Classifying...");
    try {
      const r = await api("/api/batch", { texts: texts.slice(0, 500) });
      last = r.items;
      draw(last, true);
      showTrend(r.trending);
      refreshStatus();
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (e) {
      toast(e.message, true);
    } finally {
      batchGo.disabled = false;
      batchGo.removeAttribute("aria-busy");
      batchGo.replaceChildren("Classify Batch");
    }
  }

  function showTrend(tr) {
    if (!tr || !tr.items.length) { trend.replaceChildren(); return; }
    const hidden = Object.entries(tr.sources_hidden);
    trend.replaceChildren(
      h("section", { class: "card block" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Trending Entities in Batch"),
            h("p", { class: "card-sub" }, "Colored by the section each entity appeared in most often"))),
        h("div", {}, tr.items.map((e) => h("span", {
          class: "ent",
          title: `${e.group}, mostly in ${CATS[e.section]} stories`,
        }, h("span", { class: `sq s${e.section}` }), e.text, h("span", { class: "faint num" }, e.count)))),
        hidden.length
          ? h("p", { class: "note" }, `Excluded wire agencies: ${hidden.map(([k, v]) => `${k} (${v})`).join(", ")}.`)
          : null));
  }

  function draw(items, fresh) {
    if (!items.length) return;
    const show = truth.checked;
    const auto = items.filter((i) => i.status === "auto");
    const gold = auto.filter((i) => i.gold !== null);
    const right = gold.filter((i) => i.gold === i.predicted).length;

    metrics.replaceChildren(
      h("div", { class: "kpi-grid", style: "margin-top:18px; margin-bottom:0" },
        h("div", { class: "kpi-card card-highlight" },
          h("div", { class: "deco-rings" }),
          h("div", { class: "kpi-top" }, h("span", { class: "k" }, "Filed Automatically")),
          h("div", { class: "v num" }, `${auto.length} / ${items.length}`),
          h("div", { class: "sub num" }, `${pct(auto.length / items.length)} coverage`)),
        h("div", { class: "kpi-card" },
          h("div", { class: "kpi-top" }, h("span", { class: "k" }, "Sent to Review")),
          h("div", { class: "v num" + (items.length - auto.length ? " alert" : "") }, items.length - auto.length),
          h("div", { class: "sub" }, h("a", { href: "#/review" }, "Review queue"))),
        h("div", { class: "kpi-card" },
          h("div", { class: "kpi-top" }, h("span", { class: "k" }, "Active Threshold")),
          h("div", { class: "v num" }, items[0].threshold.toFixed(2)),
          h("div", { class: "sub" }, items[0].model)),
        show && gold.length
          ? h("div", { class: "kpi-card" },
              h("div", { class: "kpi-top" }, h("span", { class: "k" }, "Auto-Filed Accuracy")),
              h("div", { class: "v num" }, pct(right / gold.length, 1)),
              h("div", { class: "sub" }, "Against test labels"))
          : h("div", { class: "kpi-card" },
              h("div", { class: "kpi-top" }, h("span", { class: "k" }, "Batch Size")),
              h("div", { class: "v num" }, items.length),
              h("div", { class: "sub" }, "Processed in feed"))));

    table.replaceChildren(
      h("section", { class: "card block" },
        h("div", { class: "tbl-wrap", tabindex: "0", role: "region", "aria-label": "Incoming story feed" },
          h("table", { class: "feed" },
            h("thead", {}, h("tr", {},
              h("th", {}, "Story"),
              h("th", {}, "Section"),
              h("th", { class: "n" }, "Confidence"),
              h("th", {}, "Probabilities"),
              h("th", {}, "Decision"),
              show ? h("th", {}, "True Section") : null)),
            h("tbody", {}, items.map((it, k) => h("tr", {
              class: fresh ? "new" : "",
              style: fresh ? `animation-delay:${Math.min(k, 20) * 25}ms` : "",
            },
              h("td", { class: "story" }, h("div", {}, it.text)),
              h("td", {}, sec(it.predicted)),
              h("td", { class: "n" }, pct(it.confidence, 1)),
              h("td", { style: "min-width:120px" }, pbar(it.probs, true)),
              h("td", {}, h("span", { class: "badge " + it.status }, it.status === "auto" ? "Filed" : "Review")),
              show ? h("td", {}, it.gold === null ? "–" : it.gold === it.predicted ? h("span", { class: "ok" }, "Correct") : h("span", { class: "bad" }, CATS[it.gold])) : null)))))));
  }
}

// ---------- Page 3: Review Queue ----------
async function renderReview(main) {
  main.append(
    h("header", { class: "page-head" },
      h("div", { class: "page-head-text" },
        h("h1", {}, "Review Queue"),
        h("p", {}, "Uncertain stories ordered least confident first. Verified labels are stored for retraining.")),
      h("div", { class: "kbd-guide" },
        h("span", {}, h("kbd", {}, "1"), "–", h("kbd", {}, "4"), " Assign section"),
        h("span", {}, h("kbd", {}, "J"), " / ", h("kbd", {}, "K"), " Navigate"))));

  const workspace = h("div", { "aria-live": "polite" });
  main.append(workspace);

  let items = [];
  try { items = (await api("/api/queue")).items; } catch (e) { toast(e.message, true); }
  state.queueIndex = 0;
  draw();

  function draw() {
    if (!items.length) {
      workspace.replaceChildren(
        h("div", { class: "empty-state" },
          h("div", { class: "empty-icon", "aria-hidden": "true" }, "✓"),
          h("h2", {}, "Review queue is clear"),
          h("p", {}, "No uncertain stories are waiting for human verification. Replay stories on the Live Desk or classify a new article."),
          h("div", { class: "row", style: "justify-content:center" },
            h("a", { class: "btn", href: "#/desk" }, "Open Live Desk"),
            h("a", { class: "btn ghost", href: "#/classify" }, "Classify Article"))));
      return;
    }

    const cur = items[state.queueIndex];
    const srcMap = { stream: "Wire replay", batch: "Batch", manual: "Manual input" };

    const listPane = h("div", { class: "queue-pane" },
      h("div", { class: "queue-pane-head" },
        h("span", {}, "Pending Articles"),
        h("span", { class: "badge pending num" }, `${items.length} waiting`)),
      h("div", { class: "queue-list" },
        items.map((it, idx) => {
          const on = idx === state.queueIndex;
          return h("button", {
            class: "q-item" + (on ? " on" : ""),
            type: "button",
            "data-idx": idx,
            "aria-current": on ? "true" : "false",
            onclick: () => { if (!on) { state.queueIndex = idx; draw(); } },
          },
            h("div", { class: "q-item-text" }, it.text),
            h("div", { class: "q-item-meta" },
              sec(it.predicted),
              h("span", { class: "num" }, pct(it.confidence, 1))));
        })));

    const detailPane = h("section", { class: "card review-detail" },
      h("div", { class: "row", style: "justify-content:space-between; margin-bottom:12px" },
        h("div", { class: "row" },
          h("span", { class: "badge" }, srcMap[cur.source] || cur.source),
          h("span", { class: "small muted" }, `Suggested by ${cur.model}`)),
        h("span", { class: "small muted num" }, `Item ${state.queueIndex + 1} of ${items.length}`)),

      h("div", { class: "row", style: "justify-content:space-between; align-items:center" },
        h("div", { class: "row" }, sec(cur.predicted), h("span", { class: "badge pending num" }, `${pct(cur.confidence, 1)} confidence`)),
        h("div", { class: "row" },
          h("button", {
            class: "btn ghost sm",
            type: "button",
            disabled: state.queueIndex === 0,
            onclick: () => { state.queueIndex = Math.max(0, state.queueIndex - 1); draw(); },
          }, "Prev (K)"),
          h("button", {
            class: "btn ghost sm",
            type: "button",
            disabled: state.queueIndex >= items.length - 1,
            onclick: () => { state.queueIndex = Math.min(items.length - 1, state.queueIndex + 1); draw(); },
          }, "Next (J)"))),

      h("div", { class: "review-story-body" }, cur.text),

      h("div", { style: "margin-bottom:18px" },
        h("h3", { style: "margin-bottom:10px" }, "Model Probabilities"),
        h("div", { class: "probs" }, cur.probs.map((p, i) => h("div", { class: `prob s${i}` + (i === cur.predicted ? " top" : "") },
          sec(i),
          h("span", { class: "t" }, h("span", { style: `width:${(100 * p).toFixed(2)}%` })),
          h("span", { class: "num" }, pct(p, 1)))))),

      h("div", {},
        h("h3", { style: "margin-bottom:10px" }, "Verify & File Section"),
        h("div", { class: "correct" }, CATS.map((name, i) => h("button", {
          class: `sec-btn s${i}` + (i === cur.predicted ? " guess" : ""),
          type: "button",
          onclick: () => file(state.queueIndex, i),
        }, h("span", { class: "sq" }), name, h("kbd", {}, i + 1))))));

    workspace.replaceChildren(h("div", { class: "review-split" }, listPane, detailPane));

    const activeEl = listPane.querySelector(".q-item.on");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
  }

  async function file(idx, label) {
    const it = items[idx];
    try {
      await api("/api/review", { id: it.id, label });
      const el = workspace.querySelector(`[data-idx="${idx}"]`);
      if (el) el.classList.add("out");
      toast(label === it.predicted ? `Confirmed as ${CATS[label]}.` : `Corrected to ${CATS[label]}.`);
      setTimeout(() => {
        items.splice(idx, 1);
        state.queueIndex = Math.max(0, Math.min(idx, items.length - 1));
        draw();
        refreshStatus();
      }, 190);
    } catch (e) {
      toast(e.message, true);
    }
  }

  state.keyHandler = (e) => {
    if (!items.length || ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
    if (["1", "2", "3", "4"].includes(e.key)) {
      file(state.queueIndex, Number(e.key) - 1);
    } else if (e.key === "j" || e.key === "J" || e.key === "ArrowDown") {
      state.queueIndex = Math.min(items.length - 1, state.queueIndex + 1);
      draw();
      e.preventDefault();
    } else if (e.key === "k" || e.key === "K" || e.key === "ArrowUp") {
      state.queueIndex = Math.max(0, state.queueIndex - 1);
      draw();
      e.preventDefault();
    }
  };
  document.addEventListener("keydown", state.keyHandler);
}

// ---------- Page 4: Routing & Retraining ----------
async function renderImprove(main) {
  const s = state.status;
  main.append(
    h("header", { class: "page-head" },
      h("div", { class: "page-head-text" },
        h("h1", {}, "Routing & Retraining"),
        h("p", {}, "Configure confidence-based routing and retrain the deployed model with verified human labels."))));

  if (!hasModel()) { main.append(noModels()); return; }
  const dep = s.deployed;
  const fam = dep.family;

  // Deployed Model Highlight Card
  main.append(
    h("section", { class: "card card-highlight" },
      h("div", { class: "deco-rings" }),
      h("div", { class: "row", style: "justify-content:space-between; align-items:flex-start" },
        h("div", {},
          h("h2", { class: "card-title" }, "Deployed Model Configuration"),
          h("p", { class: "card-sub" },
            dep.fallback
              ? `Fallback active: ${fam} (${dep.key}) is serving predictions.`
              : `Automatically selected rank #${dep.rank} of ${dep.compared} evaluated model families.`)),
        h("span", { class: "badge", style: "background:rgba(255,255,255,0.18); color:#fff" }, `${fam} · ${dep.key}`)),
      h("div", { class: "stats" },
        h("div", {}, h("div", { class: "v num" }, fix(dep.val_macro_f1, 4)), h("div", { class: "k" }, "Validation macro-F1")),
        h("div", {}, h("div", { class: "v num" }, pct(dep.test_accuracy, 2)), h("div", { class: "k" }, "Test accuracy")),
        h("div", {}, h("div", { class: "v num" }, s.threshold.toFixed(2)), h("div", { class: "k" }, "Current threshold")))));

  // Confidence Threshold Card
  const curve = s.threshold_curve_val || [];
  const slider = h("input", {
    type: "range",
    min: 0.25,
    max: 0.99,
    step: 0.01,
    value: s.threshold,
    "aria-label": "Confidence review threshold",
  });
  const big = h("div", { class: "big num" });
  const stats = h("div", { class: "stats" });
  const canvas = h("canvas", { "aria-label": "Validation coverage and accuracy by threshold" });
  const apply = h("button", {
    class: "btn",
    type: "button",
    onclick: async () => {
      apply.disabled = true;
      try {
        await api("/api/settings", { threshold: Number(slider.value) });
        await refreshStatus();
        toast(`Routing threshold updated to ${Number(slider.value).toFixed(2)}.`);
      } catch (e) { toast(e.message, true); }
      finally { apply.disabled = false; }
    },
  }, "Apply Threshold");
  const reset = h("button", {
    class: "btn ghost",
    type: "button",
    onclick: () => { slider.value = s.validated_threshold; update(); },
  }, `Reset to ${Number(s.validated_threshold).toFixed(2)}`);

  let ch = null;
  const nearest = (t) => curve.reduce((b, c) => (Math.abs(c.threshold - t) < Math.abs(b.threshold - t) ? c : b), curve[0] || {});
  function update() {
    const t = Number(slider.value);
    const c = nearest(t);
    big.textContent = t.toFixed(2);
    stats.replaceChildren(
      h("div", {}, h("div", { class: "v num", style: "color:var(--primary)" }, pct(c.coverage, 1)), h("div", { class: "k" }, "Filed automatically")),
      h("div", {}, h("div", { class: "v num" }, pct(c.accepted_accuracy, 1)), h("div", { class: "k" }, "Accuracy of auto-filed")),
      h("div", {}, h("div", { class: "v num", style: "color:var(--danger)" }, pct(1 - (c.coverage || 0), 1)), h("div", { class: "k" }, "Sent to editors")));
    if (ch) { ch.options.plugins.marker.value = t; ch.update("none"); }
  }
  slider.addEventListener("input", update);

  main.append(
    h("section", { class: "card block" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Confidence Threshold"),
          h("p", { class: "card-sub" },
            `Measured on validation. Target ≥ ${pct(s.target_accepted_accuracy)} auto-filed accuracy.`))),
      h("div", { class: "slider-grid" },
        h("div", {},
          h("div", { class: "small muted", style: "margin-bottom:4px" }, "Active Threshold"),
          big,
          h("div", { style: "margin:16px 0 6px" }, slider),
          h("div", { class: "row", style: "justify-content:space-between; font-size:12px; color:var(--text-muted)" },
            h("span", {}, "0.25 (More auto-filing)"),
            h("span", {}, "0.99 (Stricter review)")),
          stats,
          h("div", { class: "row", style: "margin-top:18px" }, apply, reset)),
        h("div", { class: "chart short" }, canvas))));

  ch = chart(canvas, {
    type: "line",
    data: {
      labels: curve.map((c) => c.threshold),
      datasets: [
        { label: "Filed automatically", data: curve.map((c) => c.coverage), borderColor: "#0D9488", backgroundColor: "rgba(13,148,136,0.13)", fill: true, tension: 0.35, pointRadius: 0, borderWidth: 2 },
        { label: "Accuracy of filed stories", data: curve.map((c) => c.accepted_accuracy), borderColor: "#3730A3", backgroundColor: "#3730A3", tension: 0.35, pointRadius: 0, borderWidth: 2.2 },
      ],
    },
    options: {
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { type: "linear", min: 0.25, max: 0.99, title: { display: true, text: "Threshold" } },
        y: { min: 0, max: 1, ticks: { callback: (v) => pct(v) } },
      },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 12, boxHeight: 2 } },
        marker: { value: Number(slider.value) },
        tooltip: { callbacks: { label: (x) => `${x.dataset.label}: ${pct(x.parsed.y, 1)}` } },
      },
    },
    plugins: [{
      id: "marker",
      afterDraw(c, _a, o) {
        const x = c.scales.x.getPixelForValue(o.value);
        const { top, bottom } = c.chartArea;
        const g = c.ctx;
        g.save();
        g.strokeStyle = "#B45353";
        g.lineWidth = 1.6;
        g.setLineDash([4, 3]);
        g.beginPath();
        g.moveTo(x, top);
        g.lineTo(x, bottom);
        g.stroke();
        g.restore();
      },
    }],
  });
  update();

  // Feedback & Retraining Section
  const fb = h("div");
  const versions = h("div");
  const result = h("div", { "aria-live": "polite" });

  main.append(
    h("section", { class: "card block" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Feedback Dataset & Retraining"),
          h("p", { class: "card-sub" },
            fam === "BERT"
              ? "Fine-tunes BERT on verified feedback mixed with original training samples; promotes only if validation macro-F1 holds."
              : "Retrains on the training split plus verified stories; promotes only if validation macro-F1 is at least as high."))),
      result,
      fb),
    h("section", { class: "card block" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Model Version History"),
          h("p", { class: "card-sub" }, `Saved versions for ${fam} with one-click rollback.`))),
      versions,
      h("p", { class: "note" }, "Replayed stories originate from the test set, so retrained versions are evaluated on validation only.")));

  async function loadFeedback() {
    const f = await api("/api/feedback");
    const sim = f.simulation;
    const maxC = Math.max(1, ...Object.values(f.per_class));
    const go = h("button", {
      class: "btn",
      type: "button",
      disabled: !f.total,
      onclick: async () => {
        go.disabled = true;
        go.setAttribute("aria-busy", "true");
        go.replaceChildren(h("span", { class: "spin" }), fam === "BERT" ? "Retraining BERT (1–3 min)..." : "Retraining...");
        try {
          const r = await api("/api/retrain", {});
          result.replaceChildren(
            h("div", { class: "notice " + (r.promoted ? "info" : ""), style: "margin-bottom:18px" },
              h("h3", { style: "margin-bottom:4px" }, r.promoted ? `Version ${r.version} promoted to active` : "New version rejected (validation did not improve)"),
              h("p", { class: "muted small", style: "margin:0 0 12px" },
                `Trained with ${r.n_feedback} verified stories · Evaluated on ${r.evaluated_on} · Completed in ${secs(r.seconds)}.`),
              h("div", { class: "tbl-wrap" },
                h("table", {},
                  h("thead", {}, h("tr", {}, h("th", {}, "Stage"), h("th", { class: "n" }, "Val. Accuracy"), h("th", { class: "n" }, "Val. Macro-F1"))),
                  h("tbody", {},
                    h("tr", {}, h("td", {}, "Before"), h("td", { class: "n" }, fix(r.before.accuracy)), h("td", { class: "n" }, fix(r.before.macro_f1))),
                    h("tr", { class: r.promoted ? "sel" : "" }, h("td", {}, "After"), h("td", { class: "n" }, fix(r.after.accuracy)), h("td", { class: "n" }, fix(r.after.macro_f1))))))));
          await Promise.all([loadFeedback(), loadVersions()]);
          refreshStatus();
        } catch (e) {
          toast(e.message, true);
          go.disabled = false;
          go.removeAttribute("aria-busy");
          go.replaceChildren(f.total ? `Retrain with ${f.total} Verified` : "Retrain (No Labels)");
        }
      },
    }, f.total ? `Retrain with ${f.total} Verified ${f.total === 1 ? "Story" : "Stories"}` : "Retrain (No Labels Yet)");

    fb.replaceChildren(
      h("div", { class: "two" },
        h("div", {},
          h("div", { class: "stats", style: "margin-top:0" },
            h("div", {}, h("div", { class: "v num" }, f.total), h("div", { class: "k" }, "Verified labels")),
            h("div", {}, h("div", { class: "v num" }, f.corrections), h("div", { class: "k" }, "Corrections")),
            h("div", {}, h("div", { class: "v num", style: "color:var(--primary)" }, f.new_since_last_retrain), h("div", { class: "k" }, "New since retrain"))),
          h("div", { style: "margin-top:18px" },
            CATS.map((c, i) => h("div", { class: `hbar s${i}` },
              h("span", {}, c),
              h("span", { class: "t" }, h("span", { style: `width:${(100 * f.per_class[c] / maxC).toFixed(1)}%` })),
              h("span", { class: "num faint" }, f.per_class[c])))),
          h("div", { class: "row", style: "margin-top:18px" },
            go,
            h("a", { class: "btn ghost", href: "/api/feedback.csv" }, "Export Feedback CSV"))),
        h("div", {},
          h("h3", {}, "Simulation Verification"),
          h("p", { class: "muted small", style: "margin-top:0" }, "Accuracy on replayed AG News test articles."),
          h("div", { class: "tbl-wrap" },
            h("table", {}, h("tbody", {},
              h("tr", {}, h("td", {}, "Replayed stories"), h("td", { class: "n" }, sim.stream_articles)),
              h("tr", {}, h("td", {}, "Auto-filed accuracy"), h("td", { class: "n" }, pct(sim.auto_accuracy_vs_gold, 1))),
              h("tr", {}, h("td", {}, "Reviewer agreement"), h("td", { class: "n" }, pct(sim.reviewer_agreement_with_gold, 1)))))),
          f.recent.length
            ? h("div", { style: "margin-top:16px" },
                h("h3", {}, "Latest Verified Labels"),
                h("div", { class: "recent-list" }, f.recent.slice(0, 3).map((r) => h("div", { class: "recent-row" },
                  h("div", { class: "t" }, r.text),
                  h("div", { class: "m" },
                    sec(r.verified),
                    r.verified !== r.predicted ? h("span", {}, `was ${CATS[r.predicted]}`) : h("span", {}, "confirmed"),
                    h("span", { class: "spacer" }),
                    h("span", {}, ago(r.reviewed_at)))))))
            : null)));
  }

  async function loadVersions() {
    const v = (await api("/api/versions")).items;
    versions.replaceChildren(
      h("div", { class: "tbl-wrap" },
        h("table", {},
          h("thead", {}, h("tr", {},
            h("th", {}, "Version"),
            h("th", {}, "Created"),
            h("th", { class: "n" }, "Labels"),
            h("th", { class: "n" }, "Val. Accuracy"),
            h("th", { class: "n" }, "Val. Macro-F1"),
            h("th", {}, "Status / Action"))),
          h("tbody", {}, v.map((r) => h("tr", { class: r.active ? "sel" : "" },
            h("td", {}, r.note === "original" ? `v${r.id} (original)` : `v${r.id}`),
            h("td", { class: "faint" }, r.created_at.replace("T", " ")),
            h("td", { class: "n" }, r.n_feedback),
            h("td", { class: "n" }, fix(r.val_accuracy)),
            h("td", { class: "n" }, fix(r.val_macro_f1)),
            h("td", {}, r.active
              ? h("span", { class: "badge auto" }, "Active")
              : h("button", {
                  class: "btn ghost sm",
                  type: "button",
                  onclick: async () => {
                    try {
                      await api(`/api/versions/${r.id}/activate`, {});
                      toast(`Activated version v${r.id}.`);
                      await loadVersions();
                      refreshStatus();
                    } catch (e) { toast(e.message, true); }
                  },
                }, "Activate"))))))));
  }

  try { await Promise.all([loadFeedback(), loadVersions()]); } catch (e) { toast(e.message, true); }
}

// ---------- Page 5: Model Results ----------
async function renderResults(main) {
  main.append(
    h("header", { class: "page-head" },
      h("div", { class: "page-head-text" },
        h("h1", {}, "Model Results"),
        h("p", {}, "Measured on the official AG News test set (7,600 stories). Hyperparameters, temperatures, and thresholds were tuned on validation."))));

  let m;
  try { m = state.metrics || (state.metrics = await api("/api/metrics")); }
  catch (_) { main.append(noModels()); return; }

  const models = m.models;
  const fams = m.families;
  const famKeys = Object.keys(fams);
  const byKey = Object.fromEntries(models.map((x) => [x.model_key, x]));
  const dep = state.status && state.status.deployed;

  // Family Summary KPI Cards
  main.append(
    h("div", { class: "kpi-grid" }, famKeys.map((f) => {
      const x = byKey[fams[f].key];
      const isDep = dep && dep.family === f;
      return h("div", { class: "kpi-card" + (isDep ? " card-highlight" : "") },
        isDep ? h("div", { class: "deco-rings" }) : null,
        h("div", { class: "kpi-top" },
          h("span", { class: "k" }, f),
          isDep ? h("span", { class: "badge", style: "background:rgba(255,255,255,0.18); color:#fff" }, "Deployed") : null),
        h("div", { class: "v num" }, pct(x.test_accuracy, 2)),
        h("div", { class: "sub num" }, `F1 ${fix(x.test_macro_f1, 3)} · ${secs(x.train_time_s)} · ${x.model_size_mb.toFixed(0)} MB`));
    })));

  // Research Answer
  const a = m.research_answer;
  if (a) {
    const simple = KEY_LABEL[a.best_simple];
    main.append(
      h("section", { class: "card answer-card block" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Is BERT Worth Its Extra Cost?"),
            h("p", { class: "card-sub" }, `Compared against the strongest baseline on validation (${simple})`))),
        h("ul", {},
          h("li", {}, `Accuracy: ${a.accuracy_gain_points >= 0 ? "+" : ""}${a.accuracy_gain_points.toFixed(2)} percentage points` +
            (a.errors_removed_share >= 0 ? `, eliminating ${pct(a.errors_removed_share)} of its errors.` : `, with ${pct(-a.errors_removed_share)} more errors.`)),
          h("li", {}, `McNemar's test: BERT alone right on ${a.only_bert_correct} stories, ${simple} alone on ${a.only_simple_correct} (${a.p_value < 1e-4 ? "p < 0.0001" : "p = " + a.p_value.toFixed(4)} — ${a.p_value < 0.05 ? "statistically significant" : "not statistically significant"}).`),
          h("li", {}, `Resource cost: ${ratio(a.train_time_ratio)} training time, ${ratio(a.cpu_inference_ratio)} CPU latency per story, ${ratio(a.size_ratio)} disk size.`)),
        h("p", { class: "note" }, "High-throughput CPU deployments favor TF-IDF + SVM or fastText; error-sensitive or review-routed workflows favor BERT.")));
  }

  // All Models Table
  main.append(
    h("section", { class: "card block" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Model Variant Comparison"),
          h("p", { class: "card-sub" }, "Highlighted rows are the family variants selected on validation. Intervals are 95% bootstrap CIs."))),
      h("div", { class: "tbl-wrap", tabindex: "0", role: "region", "aria-label": "Model variant comparison table" },
        h("table", {},
          h("thead", {}, h("tr", {}, ["Model", "Val. Acc", "Test Acc", "95% CI", "Test Macro-F1", "Training", "CPU / 1k", "Size"].map((t, i) => h("th", { class: i ? "n" : "" }, t)))),
          h("tbody", {}, models.map((x) => h("tr", { class: x.selected ? "sel" : "" },
            h("td", {}, KEY_LABEL[x.model_key] || x.model_key, x.selected ? h("span", { class: "tag" }, "Selected") : null),
            h("td", { class: "n" }, pct(x.val_accuracy, 2)),
            h("td", { class: "n" }, pct(x.test_accuracy, 2)),
            h("td", { class: "n faint" }, `${pct(x.test_accuracy_ci95[0], 1)} – ${pct(x.test_accuracy_ci95[1], 1)}`),
            h("td", { class: "n" }, fix(x.test_macro_f1)),
            h("td", { class: "n" }, secs(x.train_time_s) + (x.infer_device !== "CPU" ? " (GPU)" : "")),
            h("td", { class: "n" }, `${(x.infer_ms_per_1k / 1000).toFixed(2)} s` + (x.infer_device !== "CPU" ? " (GPU)" : "")),
            h("td", { class: "n" }, `${x.model_size_mb.toFixed(0)} MB`))))))));

  // Charts 1: Accuracy vs Speed & Per-Category F1
  const cost = h("canvas", { "aria-label": "Accuracy against CPU speed" });
  const per = h("canvas", { "aria-label": "F1 score per category" });
  const avg = CATS.map((c) => famKeys.reduce((t, f) => t + byKey[fams[f].key].per_class[c].f1, 0) / Math.max(1, famKeys.length));
  const worst = avg.indexOf(Math.min(...avg));

  main.append(
    h("section", { class: "two block" },
      h("div", { class: "card" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Accuracy vs. Inference Speed"),
            h("p", { class: "card-sub" }, "CPU seconds per 1,000 stories (log scale)"))),
        h("div", { class: "chart" }, cost)),
      h("div", { class: "card" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Per-Category F1 Score"),
            h("p", { class: "card-sub" }, `Most challenging category: ${CATS[worst]} (F1 ${fix(avg[worst], 3)})`))),
        h("div", { class: "chart" }, per))));

  chart(cost, {
    type: "scatter",
    data: {
      datasets: models.map((x) => ({
        label: KEY_LABEL[x.model_key],
        backgroundColor: MODEL_HEX[KEY_FAMILY[x.model_key]] + (x.selected ? "" : "77"),
        pointRadius: 7,
        pointHoverRadius: 9,
        pointStyle: x.model_key.includes("unigram") ? "rectRot" : "circle",
        data: [{ x: (x.infer_ms_per_1k_cpu || x.infer_ms_per_1k) / 1000, y: x.test_accuracy }],
      })),
    },
    options: {
      maintainAspectRatio: false,
      scales: {
        x: { type: "logarithmic", title: { display: true, text: "Seconds per 1,000 stories (CPU)" } },
        y: { ticks: { callback: (v) => pct(v, 1) } },
      },
      plugins: {
        legend: { position: "bottom", labels: { usePointStyle: true, boxWidth: 8 } },
        tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${pct(c.parsed.y, 2)}, ${c.parsed.x.toFixed(2)} s` } },
      },
    },
  });

  chart(per, {
    type: "bar",
    data: {
      labels: CATS,
      datasets: famKeys.map((f) => ({
        label: f,
        backgroundColor: MODEL_HEX[f],
        data: CATS.map((c) => byKey[fams[f].key].per_class[c].f1),
        borderRadius: 6,
      })),
    },
    options: {
      maintainAspectRatio: false,
      scales: {
        y: {
          min: Math.max(0, Math.min(...famKeys.flatMap((f) => CATS.map((c) => byKey[fams[f].key].per_class[c].f1))) - 0.04),
          max: 1,
        },
      },
      plugins: {
        legend: { position: "bottom", labels: { boxWidth: 10, usePointStyle: true } },
        tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${fix(c.parsed.y, 3)}` } },
      },
    },
  });

  // Confusion Matrices
  const cmBox = h("div");
  const tabs = h("div", { class: "seg", role: "group", "aria-label": "Select model confusion matrix", style: "margin-bottom:16px" });
  function showCm(f) {
    tabs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.f === f)));
    const cm = byKey[fams[f].key].confusion;
    const g = h("div", { class: "cm", role: "table", "aria-label": `Confusion matrix for ${f}` },
      h("div", { class: "h" }, ""),
      CATS.map((c) => h("div", { class: "h" }, c)));
    cm.forEach((row, i) => {
      const tot = row.reduce((s, v) => s + v, 0) || 1;
      g.append(h("div", { class: "h rh" }, CATS[i]));
      row.forEach((v, j) => {
        const share = v / tot;
        const bg = i === j
          ? `rgba(55, 48, 163, ${(0.09 + 0.82 * share).toFixed(3)})`
          : `rgba(220, 38, 38, ${Math.min(0.68, share * 5).toFixed(3)})`;
        const dark = (i === j && share > 0.5) || (i !== j && share > 0.08);
        g.append(h("div", {
          style: `background:${bg}; color:${dark ? "#fff" : "var(--text-primary)"}`,
          title: `True ${CATS[i]}, predicted ${CATS[j]}: ${v} (${pct(share, 1)})`,
        }, v));
      });
    });
    cmBox.replaceChildren(g, h("p", { class: "note" }, "Rows represent true sections; columns represent predictions. Indigo cells are correct; crimson cells are errors."));
  }
  famKeys.forEach((f) => tabs.append(h("button", { type: "button", "data-f": f, onclick: () => showCm(f) }, f)));
  main.append(
    h("section", { class: "card block" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Confusion Matrices"),
          h("p", { class: "card-sub" }, "Test-set error breakdown by model family"))),
      tabs,
      cmBox));
  if (famKeys.length) showCm(famKeys[0]);

  // Charts 2: Calibration & Routing
  const rel = h("canvas", { "aria-label": "Reliability diagram" });
  const cov = h("canvas", { "aria-label": "Automation coverage against accuracy" });
  main.append(
    h("section", { class: "two block" },
      h("div", { class: "card" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Probability Calibration"),
            h("p", { class: "card-sub" }, "Reliability diagram after temperature scaling on validation"))),
        h("div", { class: "chart" }, rel),
        h("p", { class: "note" }, famKeys.map((f) => `${f}: ECE ${fix(fams[f].ece_test_before, 3)} → ${fix(fams[f].ece_test_after, 3)} (T=${fix(fams[f].temperature, 2)})`).join("; ") + ".")),
      h("div", { class: "card" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Routing Trade-off (Validation)"),
            h("p", { class: "card-sub" }, "Share filed automatically vs. accuracy of auto-filed stories"))),
        h("div", { class: "chart" }, cov))));

  chart(rel, {
    type: "scatter",
    data: {
      datasets: [
        { label: "Perfect calibration", type: "line", data: [{ x: 0.25, y: 0.25 }, { x: 1, y: 1 }], borderColor: "#CBD5E1", borderDash: [5, 4], pointRadius: 0, borderWidth: 1.5 },
        ...famKeys.map((f) => ({
          label: f,
          type: "line",
          showLine: true,
          tension: 0.3,
          borderColor: MODEL_HEX[f],
          backgroundColor: MODEL_HEX[f],
          borderWidth: 2.2,
          pointRadius: 3.5,
          data: fams[f].reliability_test.map((b) => ({ x: b.confidence, y: b.accuracy })),
        })),
      ],
    },
    options: {
      maintainAspectRatio: false,
      scales: {
        x: { min: 0.25, max: 1, title: { display: true, text: "Confidence" } },
        y: { min: 0.25, max: 1, title: { display: true, text: "Accuracy" } },
      },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, boxHeight: 2 } } },
    },
  });

  chart(cov, {
    type: "scatter",
    data: {
      datasets: famKeys.map((f, idx) => ({
        label: f,
        type: "line",
        showLine: true,
        tension: 0.35,
        fill: idx === 0,
        borderColor: MODEL_HEX[f],
        backgroundColor: idx === 0 ? "rgba(55, 48, 163, 0.14)" : MODEL_HEX[f],
        pointRadius: 0,
        borderWidth: 2.2,
        data: fams[f].threshold_curve_val.filter((c) => c.accepted_accuracy !== null).map((c) => ({ x: c.coverage, y: c.accepted_accuracy })),
      })),
    },
    options: {
      maintainAspectRatio: false,
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: "Filed automatically" }, ticks: { callback: (v) => pct(v) } },
        y: { suggestedMin: 0.9, max: 1, title: { display: true, text: "Accuracy of filed stories" }, ticks: { callback: (v) => pct(v, 1) } },
      },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, boxHeight: 2 } } },
    },
  });

  // Routing on Test Set Table
  main.append(
    h("section", { class: "card block" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, `Confidence Routing on Test Set (Target ${pct(m.target_accepted_accuracy)})`),
          h("p", { class: "card-sub" }, "Thresholds chosen on validation and applied once to the test set"))),
      h("div", { class: "tbl-wrap" },
        h("table", {},
          h("thead", {}, h("tr", {}, ["Model", "Threshold", "Auto-Filed", "Auto-Filed Acc", "Sent to Review", "Acc with Review"].map((t, i) => h("th", { class: i ? "n" : "" }, t)))),
          h("tbody", {}, famKeys.map((f) => {
            const r = fams[f].routing_test;
            return h("tr", {},
              h("td", {}, f, fams[f].target_met_on_val ? null : h("span", { class: "faint small" }, " (target not met)")),
              h("td", { class: "n" }, fix(fams[f].threshold, 2)),
              h("td", { class: "n" }, pct(r.coverage, 1)),
              h("td", { class: "n" }, pct(r.accepted_accuracy, 2)),
              h("td", { class: "n" }, r.sent_to_review),
              h("td", { class: "n" }, pct(r.system_accuracy_with_review, 2)));
          })))),
      h("p", { class: "note" }, "Accuracy with review assumes human editors label every routed story accurately.")));

  // McNemar Significance Tests
  main.append(
    h("section", { class: "card block" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Statistical Significance (McNemar's Test)"),
          h("p", { class: "card-sub" }, "Evaluates discordant predictions between model pairs (p < 0.05 is statistically significant)"))),
      h("div", { class: "tbl-wrap" },
        h("table", {},
          h("thead", {}, h("tr", {}, ["Model A", "Model B", "Only A Right", "Only B Right", "p-value", "Result"].map((t, i) => h("th", { class: i > 1 && i < 5 ? "n" : "" }, t)))),
          h("tbody", {}, m.mcnemar.map((r) => h("tr", {},
            h("td", {}, KEY_LABEL[r.a]),
            h("td", {}, KEY_LABEL[r.b]),
            h("td", { class: "n" }, r.only_a),
            h("td", { class: "n" }, r.only_b),
            h("td", { class: "n" }, r.p_value < 1e-4 ? "< 0.0001" : r.p_value.toFixed(4)),
            h("td", {}, r.p_value < 0.05 ? h("span", { class: "badge auto" }, "Significant") : h("span", { class: "badge" }, "Not significant")))))))));

  // SVM Top Features
  if (Object.keys(m.svm_top_features || {}).length) {
    main.append(
      h("section", { class: "card block" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "Strongest SVM Features"),
            h("p", { class: "card-sub" }, "Highest-weighted n-grams per category"))),
        h("div", { class: "words" }, CATS.map((c, i) =>
          h("div", { class: "words-col" },
            h("h3", {}, sec(i)),
            h("ol", {}, m.svm_top_features[c].map((w) => h("li", {}, w))))))));
  }

  // BERT History
  if (m.bert_history && m.bert_history.epoch && m.bert_history.epoch.length) {
    const bh = m.bert_history;
    main.append(
      h("section", { class: "card block" },
        h("div", { class: "card-head" }, h("h2", { class: "card-title" }, "BERT Training Progression")),
        h("div", { class: "tbl-wrap", style: "max-width:520px" },
          h("table", {},
            h("thead", {}, h("tr", {}, ["Epoch", "Val. Accuracy", "Val. Macro-F1"].map((t, i) => h("th", { class: i ? "n" : "" }, t)))),
            h("tbody", {}, bh.epoch.map((e, i) => h("tr", {},
              h("td", {}, e),
              h("td", { class: "n" }, pct(bh.val_accuracy[i], 2)),
              h("td", { class: "n" }, fix(bh.val_macro_f1[i])))))))));
  }

  // Literature Context
  main.append(
    h("section", { class: "card block" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Published Literature Context"),
          h("p", { class: "card-sub" }, "Reported by original papers under their own experimental protocols (shown separately from our results)"))),
      h("div", { class: "tbl-wrap" },
        h("table", {},
          h("thead", {}, h("tr", {}, h("th", {}, "Paper"), h("th", {}, "Method"), h("th", { class: "n" }, "Reported Accuracy"))),
          h("tbody", {}, m.literature.map((r) => h("tr", {},
            h("td", {}, r.source),
            h("td", {}, r.method),
            h("td", { class: "n" }, `${r.accuracy.toFixed(2)}%`))))))));
}

// ---------- Page 6: About Project ----------
async function renderAbout(main) {
  let m = state.metrics;
  if (!m) { try { m = state.metrics = await api("/api/metrics"); } catch (_) { m = null; } }
  const d = (m && m.dataset) || {};
  const dep = state.status && state.status.deployed;
  const link = (href, text) => h("a", { href, target: "_blank", rel: "noopener" }, text);

  const steps = [
    ["News Article", "Title and description are cleaned and normalized."],
    ["Text Processing", "Tokenization / TF-IDF or subword encoding is applied."],
    ["Trained Classifier", `${dep ? dep.family : "The deployed model"} scores all four sections.`],
    ["Calibration", "Temperature scaling aligns confidence with true accuracy."],
    ["Confidence Routing", "High-confidence items auto-file; uncertain items route to review."],
    ["Human Review", "Editors confirm or correct labels in the Review Queue."],
    ["Verified Feedback", "Human decisions are persisted in SQLite."],
    ["Guarded Retraining", "Retrained models promote only if validation F1 holds or improves."],
  ];

  main.append(
    h("header", { class: "page-head" },
      h("div", { class: "page-head-text" },
        h("h1", {}, "About Project"),
        h("p", {}, PROJECT.title))),

    h("section", { class: "card" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "System Architecture & Pipeline"),
          h("p", { class: "card-sub" }, "End-to-end flow from raw news text to human-in-the-loop retraining"))),
      h("ol", { class: "pipeline" }, steps.map(([title, desc], idx) =>
        h("li", { class: "pipeline-step" },
          h("span", { class: "pipeline-num num" }, idx + 1),
          h("b", {}, title),
          h("span", {}, desc))))),

    h("section", { class: "card block" },
      h("div", { class: "card-head" },
        h("div", {},
          h("h2", { class: "card-title" }, "Evaluated Model Families"),
          h("p", { class: "card-sub" }, "Three NLP paradigms trained on identical splits; the highest validation macro-F1 family is deployed"))),
      h("div", { class: "tbl-wrap" },
        h("table", {}, h("tbody", {},
          h("tr", {}, h("td", {}, h("strong", {}, "TF-IDF + Linear SVM")), h("td", { class: "muted" }, "Weights informative unigrams and bigrams and separates categories with a maximum-margin hyperplane. Fast and directly interpretable.")),
          h("tr", {}, h("td", {}, h("strong", {}, "fastText")), h("td", { class: "muted" }, "Averages learned word and n-gram embeddings followed by a linear classifier. Compact neural baseline.")),
          h("tr", {}, h("td", {}, h("strong", {}, "Fine-tuned BERT")), h("td", { class: "muted" }, "Pre-trained Transformer using bidirectional self-attention, fine-tuned on AG News for contextual understanding.")))))),

    h("section", { class: "card block" },
      h("div", { class: "card-head" }, h("h2", { class: "card-title" }, "Related Work & Contributions")),
      h("div", { class: "tbl-wrap" },
        h("table", {},
          h("thead", {}, h("tr", {}, h("th", {}, "Research Area"), h("th", {}, "Reference"), h("th", {}, "NewsSense Contribution"))),
          h("tbody", {},
            h("tr", {}, h("td", {}, "AG News benchmarks"), h("td", { class: "muted" }, "TF-IDF, CNNs, fastText, ULMFiT, BERT (", link("https://nlpprogress.com/english/text_classification.html", "NLP-progress"), ")"),
              h("td", {}, "Measures training time, CPU latency, model size, and McNemar significance after removing train/test overlap.")),
            h("tr", {}, h("td", {}, "LLM prompting"), h("td", { class: "muted" }, "Zero-shot classification (", link("https://arxiv.org/abs/2406.08660", "Bucher & Martini, 2024"), ")"),
              h("td", {}, "Fine-tuned compact models outperform zero-shot prompting on fixed-taxonomy news classification at lower cost.")),
            h("tr", {}, h("td", {}, "Newsroom tagging"), h("td", { class: "muted" }, "IPTC Media Topics & NYT workflow (", link("https://iptc.org/news/metadata-and-the-tagging-process-at-the-new-york-times/", "IPTC"), ")"),
              h("td", {}, "Combines calibrated confidence routing with human verification and guarded retraining.")))))),

    h("section", { class: "two block" },
      h("div", { class: "card" },
        h("div", { class: "card-head" },
          h("div", {},
            h("h2", { class: "card-title" }, "AG News Dataset"),
            h("p", { class: "card-sub" }, "Four balanced sections: World, Sports, Business, Sci/Tech"))),
        h("div", { class: "tbl-wrap" },
          h("table", {}, h("tbody", {},
            h("tr", {}, h("td", {}, "Training split"), h("td", { class: "n" }, (d.train || 0).toLocaleString())),
            h("tr", {}, h("td", {}, "Validation split"), h("td", { class: "n" }, (d.val || 0).toLocaleString())),
            h("tr", {}, h("td", {}, "Test split"), h("td", { class: "n" }, (d.test || 0).toLocaleString())),
            h("tr", {}, h("td", {}, "Leakage & cleaning"), h("td", { class: "n" }, `${d.removed_conflicting ?? "–"} conflicting, ${d.removed_duplicates ?? "–"} dupes, ${d.removed_test_overlap ?? "–"} overlap`)))))),
      h("div", { class: "card" },
        h("div", { class: "card-head" }, h("h2", { class: "card-title" }, "Methodology & Ground Rules")),
        h("ul", { style: "margin:4px 0 0; padding-left:18px; color:var(--text-secondary)" },
          h("li", { style: "margin-bottom:7px" }, "Hyperparameters, temperatures, and routing thresholds are tuned strictly on validation."),
          h("li", { style: "margin-bottom:7px" }, "The official test set is reserved for final comparative evaluation."),
          h("li", { style: "margin-bottom:7px" }, "Human corrections are stored in SQLite and only update weights upon retraining."),
          h("li", {}, "Published literature results are reported separately from measured experiments.")))),

    h("section", { class: "card block" },
      h("div", { class: "row", style: "justify-content:space-between" },
        h("div", {},
          h("h2", { class: "card-title" }, "Project Team & Documentation"),
          h("p", { style: "margin:6px 0 3px; font-weight:600" }, PROJECT.team.join(" · ")),
          h("p", { class: "muted small", style: "margin:0" }, `${PROJECT.course}, supervised by ${PROJECT.supervisor} · ${PROJECT.university}`)),
        h("a", { class: "btn ghost sm", href: "/docs", target: "_blank", rel: "noopener" }, "Open Swagger Docs (/docs)"))));
}

// ---------- Router ----------
const PAGES = {
  classify: renderClassify,
  desk: renderDesk,
  review: renderReview,
  improve: renderImprove,
  results: renderResults,
  about: renderAbout,
};

async function route() {
  const page = (location.hash.replace(/^#\/?/, "") || "classify").split("?")[0];
  destroyCharts();
  if (state.keyHandler) {
    document.removeEventListener("keydown", state.keyHandler);
    state.keyHandler = null;
  }
  if (state.deskTimer) {
    clearInterval(state.deskTimer);
    state.deskTimer = null;
  }

  document.querySelectorAll(".nav a").forEach((a) => {
    if (a.dataset.page === page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });

  const title = PAGE_TITLES[page] || "Classify News";
  document.getElementById("topbar-title").textContent = title;
  document.title = `NewsSense AI — ${title}`;

  const main = document.getElementById("main");
  main.replaceChildren();
  main.classList.remove("page-enter");
  void main.offsetWidth;
  main.classList.add("page-enter");

  if (!state.status) await refreshStatus();
  if (!state.status) {
    main.append(
      h("div", { class: "notice" },
        h("h2", { style: "margin-bottom:6px" }, "NewsSense Server Offline"),
        h("p", { class: "muted", style: "margin:0" },
          "Start the backend with ", h("code", {}, "RUN_ME.bat"), " or ",
          h("code", {}, "python -m uvicorn app.main:app --port 8000"), " and reload this page.")));
    return;
  }

  await (PAGES[page] || renderClassify)(main);
  observeSunsetReveal(main);
  updateSunsetScroll();
}

/* ---------- Sunset Scroll & Reveal Animations ---------- */
let revealObserver = null;

function updateSunsetScroll() {
  const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  const pct = Math.min(1, Math.max(0, window.scrollY / maxScroll));
  document.documentElement.style.setProperty("--scroll-pct", pct.toFixed(4));
  document.documentElement.style.setProperty("--scroll-y", `${window.scrollY.toFixed(1)}px`);
}

function observeSunsetReveal(root) {
  if (!root) return;
  const targets = root.querySelectorAll(".page-head, .kpi-card, .card, .pipeline-step");
  if (!targets.length) return;

  if (typeof IntersectionObserver === "undefined" || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    targets.forEach((el) => el.classList.add("is-visible"));
    return;
  }

  if (revealObserver) revealObserver.disconnect();
  revealObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-visible");
        revealObserver.unobserve(entry.target);
      }
    });
  }, { threshold: 0.06, rootMargin: "0px 0px -24px 0px" });

  targets.forEach((el, idx) => {
    el.classList.add("sunset-reveal");
    el.style.setProperty("--reveal-delay", `${Math.min(idx, 6) * 55}ms`);
    revealObserver.observe(el);
  });
}

function initSunsetScroll() {
  let ticking = false;
  window.addEventListener("scroll", () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      updateSunsetScroll();
      ticking = false;
    });
  }, { passive: true });
  window.addEventListener("resize", updateSunsetScroll, { passive: true });
  updateSunsetScroll();
}

/* ---------- Live Newsroom Wire Ticker & Dateline ---------- */
const WIRE_DISPATCHES = [
  { cat: 0, sec: "World", text: "European envoys convene in Geneva for emergency maritime trade corridor talks" },
  { cat: 2, sec: "Business", text: "Semiconductor shares rally 4.2% after quarterly data-center demand beats forecasts" },
  { cat: 1, sec: "Sports", text: "Champions League quarterfinal draw sets up rematch between Madrid and Munich" },
  { cat: 3, sec: "Sci/Tech", text: "Open-weights reasoning model cuts inference latency in half on edge GPUs" },
  { cat: 0, sec: "World", text: "United Nations climate panel releases updated coastal resilience blueprint" },
  { cat: 2, sec: "Business", text: "Central bank holds benchmark rate steady as core inflation cools for third month" },
  { cat: 1, sec: "Sports", text: "Olympic track trials see two national sprint records broken in final heat" },
  { cat: 3, sec: "Sci/Tech", text: "Space agency confirms deep-space optical relay achieved 10 Gbps downlink" },
];

function initNewsWire() {
  const dateEl = document.getElementById("wire-date-text");
  if (dateEl) {
    const now = new Date();
    const fmt = now.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" }).toUpperCase();
    dateEl.textContent = `WIRE · ${fmt}`;
  }

  const track = document.getElementById("news-ticker-track");
  if (!track) return;

  const items = [...WIRE_DISPATCHES, ...WIRE_DISPATCHES];
  items.forEach((item, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ticker-item";
    btn.title = "Click to load and classify this wire story";

    const tag = document.createElement("span");
    tag.className = "ticker-tag";
    tag.style.setProperty("--c", CAT_HEX[item.cat]);
    tag.textContent = item.sec;

    const txt = document.createElement("span");
    txt.textContent = item.text;

    btn.append(tag, txt);
    btn.addEventListener("click", async () => {
      if ((location.hash.replace(/^#\/?/, "") || "classify").split("?")[0] !== "classify") {
        location.hash = "#/classify";
        await new Promise((r) => setTimeout(r, 80));
      }
      const input = document.getElementById("story-input");
      if (input) {
        input.value = item.text;
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.focus();
      }
      const submitBtn = document.getElementById("classify-btn");
      if (submitBtn && !submitBtn.disabled) submitBtn.click();
    });

    track.append(btn);
    if (idx < items.length - 1) {
      const sep = document.createElement("span");
      sep.className = "ticker-sep";
      sep.setAttribute("aria-hidden", "true");
      sep.textContent = "•";
      track.append(sep);
    }
  });
}

function initCardSpotlight() {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  document.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    const card = e.target && e.target.closest(".card");
    if (!card) return;
    const rect = card.getBoundingClientRect();
    card.style.setProperty("--mx", `${(e.clientX - rect.left).toFixed(1)}px`);
    card.style.setProperty("--my", `${(e.clientY - rect.top).toFixed(1)}px`);
  }, { passive: true });
}

window.addEventListener("hashchange", () => {
  route();
  document.getElementById("main").focus({ preventScroll: true });
  window.scrollTo(0, 0);
});

initShellControls();
initSunsetScroll();
initNewsWire();
initCardSpotlight();
refreshStatus().then(route);
