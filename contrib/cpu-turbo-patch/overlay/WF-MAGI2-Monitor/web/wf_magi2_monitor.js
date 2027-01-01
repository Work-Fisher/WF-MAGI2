import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const LAYERS = 40;
const STORE_KEY = "wf-magi2-monitor-v1";

const S = {
  active: false,
  done: false,
  error: "",
  promptId: null,
  steps: 0,
  max: 0,
  value: 0,
  lastT: 0,
  first: null,
  boundaries: {},
  stepTimes: [],
  execStart: 0,
};

function now() { return performance.now() / 1000; }
function fmt(sec) {
  if (sec == null || !isFinite(sec) || sec < 0) return "--";
  const t = Math.round(sec);
  return Math.floor(t / 60) + ":" + String(t % 60).padStart(2, "0");
}
function nodeType(id) {
  try {
    const g = app && app.graph;
    if (!g || id == null) return "";
    let n = null;
    if (typeof g.getNodeById === "function") n = g.getNodeById(Number(id)) || g.getNodeById(id);
    if (!n && g._nodes_by_id) n = g._nodes_by_id[id] || g._nodes_by_id[Number(id)];
    if (!n && Array.isArray(g.nodes)) n = g.nodes.find((x) => String(x.id) === String(id));
    return (n && n.type) || "";
  } catch (e) { return ""; }
}

let ui = null;
let LIVE = null;
let saved = {};
try { saved = JSON.parse(localStorage.getItem(STORE_KEY) || "{}") || {}; } catch (e) { saved = {}; }

function saveState() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify({ left: ui.left, top: ui.top, collapsed: ui.collapsed })); } catch (e) {}
}

function buildUI() {
  const root = document.createElement("div");
  root.id = "wf-magi2-monitor";
  root.innerHTML = `
<style>
#wf-magi2-monitor{position:fixed;right:16px;bottom:16px;width:268px;z-index:99990;color:#e7edf7;
 font:12px/1.45 system-ui,"Segoe UI","Microsoft YaHei",sans-serif;background:rgba(16,20,28,.93);
 border:1px solid #37445c;border-radius:12px;box-shadow:0 8px 28px rgba(0,0,0,.45);user-select:none;overflow:hidden}
#wf-magi2-monitor.collapsed .m-body{display:none}
#wf-magi2-monitor .m-head{display:flex;align-items:center;gap:8px;padding:8px 10px;cursor:move;background:rgba(255,255,255,.04)}
#wf-magi2-monitor .m-dot{width:8px;height:8px;border-radius:50%;background:#6b7688;flex:none}
#wf-magi2-monitor.running .m-dot{background:#43d17c;box-shadow:0 0 8px #43d17c}
#wf-magi2-monitor.done .m-dot{background:#4aa8ff}
#wf-magi2-monitor.error .m-dot{background:#ff5d5d}
#wf-magi2-monitor .m-title{font-weight:600;flex:1;letter-spacing:.3px}
#wf-magi2-monitor .m-btn{border:1px solid #46536b;background:transparent;color:#cbd6e6;border-radius:6px;width:22px;height:20px;line-height:14px;cursor:pointer;padding:0;font-size:14px}
#wf-magi2-monitor .m-body{padding:8px 10px 10px}
#wf-magi2-monitor .m-state{font-size:11px;color:#9fb0c7;margin-bottom:6px}
#wf-magi2-monitor .m-big{display:flex;align-items:baseline;gap:6px;margin-bottom:6px}
#wf-magi2-monitor .m-big b{font-size:20px;color:#fff;font-variant-numeric:tabular-nums}
#wf-magi2-monitor .m-big span{color:#9fb0c7}
#wf-magi2-monitor .m-sub{color:#9fb0c7;font-size:11px;margin-left:auto}
#wf-magi2-monitor .m-bar{height:6px;border-radius:3px;background:#263041;overflow:hidden;margin-bottom:8px}
#wf-magi2-monitor .m-bar i{display:block;height:100%;width:0%;background:linear-gradient(90deg,#3a86ff,#43d17c);transition:width .4s}
#wf-magi2-monitor .m-grid{display:grid;grid-template-columns:1fr 1fr;gap:4px 10px;margin-bottom:8px}
#wf-magi2-monitor .m-grid div{display:flex;justify-content:space-between;color:#9fb0c7;font-size:11px}
#wf-magi2-monitor .m-grid b{color:#e7edf7;font-variant-numeric:tabular-nums;font-weight:600}
#wf-magi2-monitor .m-steps{display:flex;flex-wrap:wrap;gap:4px;min-height:18px}
#wf-magi2-monitor .m-chip{font-size:10px;padding:1px 5px;border-radius:4px;background:#1e2838;color:#a9bad0;font-variant-numeric:tabular-nums}
#wf-magi2-monitor .m-chip.cur{background:#1f3b2c;color:#7ee2a8}
#wf-magi2-monitor .m-foot{margin-top:6px;font-size:10px;color:#6d7b90}
</style>
<div class="m-head" data-drag>
  <span class="m-dot"></span><span class="m-title">MAGI-2 监控</span>
  <button class="m-btn" data-collapse title="折叠/展开">–</button>
</div>
<div class="m-body">
  <div class="m-state" data-state>等待 MAGI-2 采样…</div>
  <div class="m-big"><span>步</span><b data-step>--</b><span>/ --</span><span class="m-sub" data-pct></span></div>
  <div class="m-bar"><i data-bar></i></div>
  <div class="m-big"><span>层</span><b data-layer>--</b><span>/ 40</span></div>
  <div class="m-grid">
    <div><span>本步已用</span><b data-cur>--</b></div>
    <div><span>上一步</span><b data-last>--</b></div>
    <div><span>采样总用</span><b data-total>--</b></div>
    <div><span>预计剩余</span><b data-eta>--</b></div>
  </div>
  <div class="m-steps" data-steps></div>
  <div class="m-foot">WF-MAGI2 原生 · 40 层/步 · 前端监听，不占后端</div>
</div>`;
  document.body.appendChild(root);
  const q = (s) => root.querySelector(s);
  const o = {
    root, q, left: null, top: null, collapsed: !!saved.collapsed,
  };
  if (o.collapsed) root.classList.add("collapsed");
  q("[data-collapse]").onclick = (ev) => {
    ev.stopPropagation();
    o.collapsed = !o.collapsed;
    root.classList.toggle("collapsed", o.collapsed);
    saveState();
  };
  // drag
  const head = q("[data-drag]");
  head.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || ev.target.closest("button")) return;
    ev.preventDefault();
    head.setPointerCapture(ev.pointerId);
    const r = root.getBoundingClientRect();
    const dx = ev.clientX - r.left, dy = ev.clientY - r.top;
    const move = (e2) => {
      const x = Math.max(4, Math.min(window.innerWidth - r.width - 4, e2.clientX - dx));
      const y = Math.max(4, Math.min(window.innerHeight - 40, e2.clientY - dy));
      root.style.left = x + "px"; root.style.top = y + "px";
      root.style.right = "auto"; root.style.bottom = "auto";
      o.left = x; o.top = y;
    };
    const up = (e2) => {
      try { head.releasePointerCapture(ev.pointerId); } catch (e) {}
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      saveState();
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  });
  if (typeof saved.left === "number" && typeof saved.top === "number") {
    root.style.left = saved.left + "px"; root.style.top = saved.top + "px";
    root.style.right = "auto"; root.style.bottom = "auto";
    o.left = saved.left; o.top = saved.top;
  }
  return o;
}

function ensureUI() { if (!ui) ui = buildUI(); return ui; }

function resetSession(pid) {
  S.active = false; S.done = false; S.error = "";
  S.promptId = pid || null;
  S.steps = 0; S.max = 0; S.value = 0; S.lastT = 0; S.first = null;
  S.boundaries = {}; S.stepTimes = []; S.execStart = 0;
}

function stepTimes() {
  const out = [];
  for (let k = 1; k <= S.steps; k++) {
    if (S.boundaries[k] != null && S.boundaries[k - 1] != null) out.push(S.boundaries[k] - S.boundaries[k - 1]);
    else out.push(null);
  }
  return out;
}

function secPerLayer() {
  if (S.boundaries[0] != null && S.value > 0) return Math.max(0.001, (S.lastT - S.boundaries[0]) / S.value);
  if (S.first && S.lastT > S.first.t && S.value > S.first.v) return (S.lastT - S.first.t) / (S.value - S.first.v);
  return null;
}

function render() {
  if (!ui) return;
  if (LIVE && LIVE.updated && (Date.now() / 1000 - LIVE.updated < 12)) { renderLive(); return; }
  const q = ui.q;
  const t = now();
  const root = ui.root;
  root.classList.toggle("running", S.active && !S.done && !S.error);
  root.classList.toggle("done", S.done);
  root.classList.toggle("error", !!S.error);
  const stateEl = q("[data-state]");
  if (S.error) stateEl.textContent = "出错: " + S.error;
  else if (S.done) stateEl.textContent = "采样完成 " + (S.boundaries[0] != null && S.boundaries[S.steps] != null ? "· 总计 " + fmt(S.boundaries[S.steps] - S.boundaries[0]) : "");
  else if (S.active) stateEl.textContent = "采样中" + (S.promptId ? " · #" + String(S.promptId).slice(0, 8) : "");
  else stateEl.textContent = "等待 MAGI-2 采样…";

  if (!S.active && !S.done) {
    q("[data-step]").textContent = "--";
    q("[data-layer]").textContent = "--";
    q("[data-pct]").textContent = "";
    q("[data-bar]").style.width = "0%";
    q("[data-cur]").textContent = "--"; q("[data-last]").textContent = "--";
    q("[data-total]").textContent = "--"; q("[data-eta]").textContent = "--";
    q("[data-steps]").innerHTML = "";
    return;
  }
  const v = S.value;
  const doneLayers = Math.min(v, S.max);
  const curStep = S.done ? S.steps : Math.min(S.steps, Math.floor(doneLayers / LAYERS) + 1);
  const inStep = S.done ? LAYERS : (doneLayers % LAYERS);
  const showLayer = S.done ? LAYERS : (inStep === 0 ? 0 : inStep);
  q("[data-step]").textContent = String(curStep);
  q("[data-step]").nextElementSibling.textContent = "/ " + S.steps;
  q("[data-layer]").textContent = String(showLayer);
  q("[data-pct]").textContent = (S.max ? ((doneLayers / S.max) * 100).toFixed(1) + "%" : "");
  q("[data-bar]").style.width = (S.done ? 100 : (inStep / LAYERS) * 100) + "%";

  const b0 = S.boundaries[0];
  const stepStart = S.boundaries[curStep - 1];
  const curElapsed = S.done ? (S.boundaries[S.steps] ?? t) - (S.boundaries[S.steps - 1] ?? S.boundaries[S.steps] ?? t) : (stepStart != null ? t - stepStart : null);
  q("[data-cur]").textContent = fmt(curElapsed);
  const times = stepTimes();
  q("[data-last]").textContent = curStep >= 2 ? fmt(times[curStep - 2]) : "--";
  q("[data-total]").textContent = b0 != null ? fmt((S.done ? (S.boundaries[S.steps] ?? t) : t) - b0) : "--";
  const spl = secPerLayer();
  q("[data-eta]").textContent = S.done ? "0:00" : (spl != null ? fmt(Math.max(0, S.max - doneLayers) * spl) : "--");

  // step chips
  const chips = [];
  for (let k = 1; k <= S.steps; k++) {
    let txt;
    if (times[k - 1] != null) txt = "步" + k + " " + fmt(times[k - 1]);
    else if (k === curStep && S.active && !S.done) txt = "步" + k + " …";
    else txt = "步" + k + " --";
    chips.push('<span class="m-chip' + (k === curStep && !S.done ? " cur" : "") + '">' + txt + "</span>");
  }
  q("[data-steps]").innerHTML = chips.join("");
}

function onExecStart() {
  resetSession(null);
  S.execStart = 0;
  ensureUI(); render();
}

function onProgress(ev) {
  const d = (ev && ev.detail) || {};
  const max = Number(d.max), value = Number(d.value);
  if (!isFinite(max) || !isFinite(value) || max < LAYERS || max % LAYERS !== 0) return;
  const steps = Math.round(max / LAYERS);
  if (steps < 1 || steps > 500) return;
  const ty = nodeType(d.node);
  if (ty && ty !== "WFMAGI2Sampler") return;
  const pid = d.prompt_id || null;
  if (S.done && S.promptId === pid && S.max === max) return;
  const t = now();
  if (!S.active || S.done || S.promptId !== pid || S.max !== max) {
    resetSession(pid);
    S.max = max; S.steps = steps; S.active = true;
  }
  const v = Math.floor(value);
  if (S.first == null) {
    S.first = { v, t };
    S.value = v; S.lastT = t;
    if (v > 0) S.boundaries[0] = t - (v / Math.max(1, steps * LAYERS)) * 0; // unknown yet; fixed on next event
    render();
    return;
  }
  if (v <= S.value) { render(); return; }
  const prevV = S.value, prevT = S.lastT;
  // interpolate boundary crossings between prevV and v
  const firstB = Math.floor((prevV) / LAYERS) * LAYERS;
  for (let b = firstB + LAYERS; b <= v; b += LAYERS) {
    if (b > prevV && b <= v) {
      const tc = prevT + ((b - prevV) / (v - prevV)) * (t - prevT);
      const k = Math.round(b / LAYERS);
      if (S.boundaries[k] == null) S.boundaries[k] = tc;
    }
  }
  S.value = v; S.lastT = t;
  // refine boundary 0 from the first two distinct values
  if (S.boundaries[0] == null && S.first.v > 0 && v > S.first.v) {
    const rate = (t - S.first.t) / (v - S.first.v);
    S.boundaries[0] = S.first.t - S.first.v * rate;
  }
  if (v >= S.max) {
    S.done = true;
    if (S.boundaries[S.steps] == null) S.boundaries[S.steps] = t;
    S.active = false;
  }
  render();
}

function onDone() {
  if (S.active && !S.done) {
    S.done = true;
    const t = now();
    if (S.value < S.max) { S.value = S.max; }
    if (S.boundaries[S.steps] == null) S.boundaries[S.steps] = t;
    if (S.boundaries[0] == null && S.boundaries[1] != null) {
      const rate = secPerLayer() || 0;
      S.boundaries[0] = S.boundaries[1] - LAYERS * rate;
    }
    S.active = false;
    render();
  }
}
function onError(ev) {
  if (!S.active) return;
  const d = (ev && ev.detail) || {};
  S.active = false; S.error = (d.exception_message || "执行中断").slice(0, 60);
  render();
}

function renderLive() {
  const q = ui.q;
  const ep = Date.now() / 1000;
  const root = ui.root;
  const steps = Math.max(1, LIVE.steps || 1);
  const layers = Math.max(1, LIVE.layers || 40);
  const completed = Math.min(steps * layers, LIVE.completed_layers || 0);
  const done = LIVE.state === "done";
  const stepTimes = LIVE.step_times || [];
  const curStep = done ? steps : Math.min(steps, Math.floor(completed / layers) + 1);
  const inStep = done ? layers : completed % layers;
  root.classList.toggle("running", !done);
  root.classList.toggle("done", done);
  root.classList.remove("error");
  q("[data-state]").textContent = done ? "采样完成（实时状态）" : "采样中（实时状态 · 含 API 任务）";
  q("[data-step]").textContent = String(curStep);
  q("[data-step]").nextElementSibling.textContent = "/ " + steps;
  q("[data-layer]").textContent = String(done ? layers : inStep);
  q("[data-pct]").textContent = ((completed / (steps * layers)) * 100).toFixed(1) + "%";
  q("[data-bar]").style.width = (done ? 100 : (inStep / layers) * 100) + "%";
  const stepStart = LIVE.step_start || ep;
  const curElapsed = done ? (stepTimes.length ? stepTimes[stepTimes.length - 1] : 0) : Math.max(0, ep - stepStart);
  q("[data-cur]").textContent = fmt(curElapsed);
  const lastIdx = curStep >= 2 ? curStep - 2 : -1;
  q("[data-last]").textContent = lastIdx >= 0 && stepTimes[lastIdx] != null ? fmt(stepTimes[lastIdx]) : "--";
  let totalElapsed;
  if (done) totalElapsed = stepTimes.reduce((a, b) => a + (b || 0), 0);
  else totalElapsed = Math.max(0, ep - (LIVE.sample_start || ep));
  q("[data-total]").textContent = fmt(totalElapsed);
  let eta = "--";
  if (done) eta = "0:00";
  else {
    const n = stepTimes.length;
    let per = null;
    if (n >= 1) per = stepTimes.reduce((a, b) => a + (b || 0), 0) / n;
    else if (completed > 0) per = totalElapsed / (completed / layers);
    if (per != null) {
      const remainingSteps = steps - n - (inStep ? 1 : 0);
      eta = fmt(Math.max(0, remainingSteps * per + (inStep ? (1 - inStep / layers) * per : 0)));
    }
  }
  q("[data-eta]").textContent = eta;
  const chips = [];
  for (let k = 1; k <= steps; k++) {
    let txt;
    if (stepTimes[k - 1] != null) txt = "步" + k + " " + fmt(stepTimes[k - 1]);
    else if (k === curStep && !done) txt = "步" + k + " …";
    else txt = "步" + k + " --";
    chips.push('<span class="m-chip' + (k === curStep && !done ? " cur" : "") + '">' + txt + "</span>");
  }
  q("[data-steps]").innerHTML = chips.join("");
}

async function pollStatus() {
  try {
    const r = await fetch("/wf_magi2_monitor/status", { cache: "no-store" });
    if (!r.ok) return;
    const d = await r.json();
    const fresh = d && d.updated && (Date.now() / 1000 - d.updated < 12);
    LIVE = (fresh && (d.state === "sampling" || d.state === "done")) ? d : null;
    ensureUI();
    render();
  } catch (e) { LIVE = null; }
}

app.registerExtension({
  name: "wf-magi2.monitor",
  setup() {
    ensureUI();
    render();
    pollStatus();
    setInterval(pollStatus, 1000);
    api.addEventListener("execution_start", onExecStart);
    api.addEventListener("progress", onProgress);
    api.addEventListener("executing", (ev) => {
      const d = (ev && ev.detail) || {};
      if (d.node == null && S.active) onDone();
    });
    api.addEventListener("execution_success", onDone);
    api.addEventListener("execution_error", onError);
    api.addEventListener("execution_interrupted", onError);
    setInterval(() => { if (S.active && !S.done) render(); }, 500);
  },
});
