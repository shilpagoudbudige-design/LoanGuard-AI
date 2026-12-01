/* LoanGuard AI dashboard (plain JavaScript, Bootstrap 5, Chart.js) */
const COLORS = { "Low Risk": "#2e7d6b", "Medium Risk": "#e0a800", "High Risk": "#c0392b" };
const charts = {};
const fmt = (n, d = 0) => Number(n).toLocaleString(undefined, { maximumFractionDigits: d });
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const badgeClass = (c) => "badge-" + c.split(" ")[0].toLowerCase();

async function api(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch (e) { /* ignore */ }
  if (!res.ok) {
    let msg = body && body.detail ? body.detail : "Request failed (" + res.status + ")";
    if (Array.isArray(msg)) msg = msg.map((m) => (m.loc || []).slice(-1) + ": " + m.msg).join("; ");
    throw new Error(msg);
  }
  return body;
}
function showAlert(msg, type = "danger") {
  document.getElementById("alertBox").innerHTML = `<div class="alert alert-${type} alert-dismissible"><span>${esc(msg)}</span><button class="btn-close" data-bs-dismiss="alert"></button></div>`;
}
function drawChart(id, config) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(document.getElementById(id), config);
}

/* ---------- navigation ---------- */
document.querySelectorAll("#tabs button").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll("section[id^=view-]").forEach((s) => s.classList.add("d-none"));
  document.getElementById("view-" + btn.dataset.view).classList.remove("d-none");
  ({ dashboard: loadDashboard, applications: loadApplications, model: loadModel }[btn.dataset.view] || (() => {}))();
}));

/* ---------- dashboard ---------- */
async function loadDashboard() {
  try {
    const a = await api("/api/analytics");
    const cards = [
      ["Total applications", a.total_applications, ""], ["Low-risk", a.low_risk, "low"],
      ["Medium-risk", a.medium_risk, "med"], ["High-risk", a.high_risk, "high"],
      ["Avg default probability", fmt(a.average_default_probability, 1) + "%", ""],
      ["Avg risk score", fmt(a.average_risk_score, 0), ""],
    ];
    document.getElementById("statCards").innerHTML = cards.map(([t, v, c]) =>
      `<div class="col-6 col-lg-2"><div class="card lg-card stat ${c}"><div class="card-body py-3"><div class="text-muted small">${t}</div><div class="num">${v}</div></div></div></div>`).join("");
    drawChart("chRisk", { type: "doughnut", data: { labels: ["Low", "Medium", "High"],
      datasets: [{ data: [a.low_risk, a.medium_risk, a.high_risk], backgroundColor: Object.values(COLORS) }] },
      options: { plugins: { legend: { position: "bottom" } } } });
    drawChart("chHist", { type: "bar", data: { labels: a.probability_histogram.map((_, i) => `${i * 10}-${i * 10 + 10}%`),
      datasets: [{ label: "Applications", data: a.probability_histogram, backgroundColor: "#13315c" }] },
      options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } } });
    drawChart("chPurpose", { type: "bar", data: { labels: a.by_purpose.map((p) => p.purpose.replace("_", " ")),
      datasets: [{ label: "Avg default probability (%)", data: a.by_purpose.map((p) => p.avg_default_probability), backgroundColor: "#2e7d6b" }] },
      options: { indexAxis: "y", plugins: { legend: { display: false } } } });
    const m = a.model_summary;
    document.getElementById("modelSummary").innerHTML = m ? `
      <p class="mb-2"><b>${esc(m.best_model)}</b> · calibration: ${esc(m.calibration)} · trained ${esc(m.trained_at.slice(0, 10))}</p>
      <table class="table table-sm mb-1"><tbody>
        <tr><td>ROC-AUC</td><td>${m.metrics.roc_auc.toFixed(3)}</td><td>PR-AUC</td><td>${m.metrics.pr_auc.toFixed(3)}</td></tr>
        <tr><td>Precision</td><td>${m.metrics.precision.toFixed(3)}</td><td>Recall</td><td>${m.metrics.recall.toFixed(3)}</td></tr>
        <tr><td>F1-score</td><td>${m.metrics.f1.toFixed(3)}</td><td>Accuracy</td><td>${m.metrics.accuracy.toFixed(3)}</td></tr></tbody></table>
      <div class="text-muted">Precision/recall use a decision threshold of ${m.metrics.threshold.toFixed(2)} chosen on training data.</div>`
      : `<div class="text-danger">Model not loaded. Run the training step (see README).</div>`;
    if (!m) showAlert("The model is not trained yet. Run: python -m ml.train", "warning");
  } catch (e) { showAlert(e.message); }
}

/* ---------- assessment form ---------- */
const EXAMPLES = {
  low: { applicant_name: "Low-risk example", age: 45, annual_income: 120000, employment_length: 12, loan_amount: 10000, loan_term: 36,
    interest_rate: 7, debt_to_income: 15, credit_score: 790, num_existing_loans: 1, num_credit_inquiries: 0, previous_delinquencies: 0,
    revolving_utilization: 10, monthly_debt_payments: 1200, loan_purpose: "car", home_ownership: "OWN" },
  high: { applicant_name: "High-risk example", age: 24, annual_income: 28000, employment_length: 0.5, loan_amount: 18000, loan_term: 60,
    interest_rate: 26, debt_to_income: 62, credit_score: 480, num_existing_loans: 6, num_credit_inquiries: 7, previous_delinquencies: 4,
    revolving_utilization: 95, monthly_debt_payments: 1300, loan_purpose: "small_business", home_ownership: "RENT" },
};
function fillExample(kind) {
  const f = document.getElementById("loanForm");
  Object.entries(EXAMPLES[kind]).forEach(([k, v]) => { f.elements[k].value = v; });
}
document.getElementById("loanForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const form = ev.target;
  if (!form.checkValidity()) { form.classList.add("was-validated"); showAlert("Please fill every required field with valid values.", "warning"); return; }
  const payload = {};
  new FormData(form).forEach((v, k) => { payload[k] = v === "" ? null : (["loan_purpose", "home_ownership", "applicant_name"].includes(k) ? v : Number(v)); });
  if (!payload.applicant_name) delete payload.applicant_name;
  const btn = document.getElementById("btnPredict");
  btn.disabled = true; btn.textContent = "Assessing...";
  try {
    const res = await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    document.getElementById("alertBox").innerHTML = "";
    renderResult(res, document.getElementById("resultCol"), "chGauge", "chFactors");
  } catch (e) { showAlert(e.message); }
  finally { btn.disabled = false; btn.textContent = "Assess risk"; }
});

function renderResult(r, container, gaugeId, factorId) {
  const c = COLORS[r.risk_category];
  container.innerHTML = `
  <div class="card lg-card"><div class="card-body">
    <div class="d-flex justify-content-between align-items-start">
      <div><h5 class="mb-1">${esc(r.applicant_name || "Applicant")} <small class="text-muted">· #${r.application_id}</small></h5>
        <span class="badge ${badgeClass(r.risk_category)} fs-6">${esc(r.risk_category)}</span></div>
      <button class="btn btn-sm btn-outline-secondary no-print" onclick="window.print()">Print report</button>
    </div>
    <div class="row mt-3 align-items-center">
      <div class="col-md-5"><div class="gauge-wrap"><canvas id="${gaugeId}"></canvas>
        <div class="gauge-text"><div class="score" style="color:${c}">${r.risk_score}</div><div class="small text-muted">of 1000</div></div></div></div>
      <div class="col-md-7">
        <div class="row text-center g-2">
          <div class="col-6"><div class="p-2 bg-light rounded"><div class="small text-muted">Default probability</div><div class="fs-4 fw-bold" style="color:#c0392b">${fmt(r.default_probability, 1)}%</div></div></div>
          <div class="col-6"><div class="p-2 bg-light rounded"><div class="small text-muted">Repayment probability</div><div class="fs-4 fw-bold" style="color:#2e7d6b">${fmt(r.repayment_probability, 1)}%</div></div></div>
        </div>
        <div class="small text-muted mt-2">Score = 1000 × (1 − default probability). Higher is safer.</div>
      </div>
    </div>
    <h6 class="mt-4">Key factors behind this estimate</h6>
    <canvas id="${factorId}" height="${Math.max(80, r.top_factors.length * 34)}"></canvas>
    <ul class="small mt-2 mb-3">${r.top_factors.map((f) => `<li class="${f.effect_points > 0 ? "factor-up" : "factor-down"}">${esc(f.text)}</li>`).join("")}</ul>
    <div class="small text-muted mb-3">Factor effects show how the model's estimate changes versus a typical applicant. They describe the model, not proven real-world causes.</div>
    <h6>Personalised risk assessment report</h6>
    <div class="report-text">${esc(r.report)}</div>
    <div class="small text-muted mt-2">${esc(r.disclaimer)}</div>
  </div></div>`;
  drawChart(gaugeId, { type: "doughnut", data: { datasets: [{ data: [r.risk_score, 1000 - r.risk_score], backgroundColor: [c, "#e5e8ee"], borderWidth: 0 }] },
    options: { rotation: -90, circumference: 180, cutout: "75%", plugins: { legend: { display: false }, tooltip: { enabled: false } } } });
  drawChart(factorId, { type: "bar", data: { labels: r.top_factors.map((f) => f.label),
    datasets: [{ data: r.top_factors.map((f) => f.effect_points), backgroundColor: r.top_factors.map((f) => (f.effect_points > 0 ? "#c0392b" : "#2e7d6b")) }] },
    options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: "Change in default probability (percentage points)" } } } } });
}

/* ---------- applications ---------- */
async function loadApplications() {
  try {
    const cat = document.getElementById("filterCat").value;
    const d = await api("/api/applications?limit=100" + (cat ? "&risk_category=" + encodeURIComponent(cat) : ""));
    document.getElementById("appRows").innerHTML = d.items.length ? d.items.map((a) => `
      <tr><td>${a.application_id}</td><td>${esc(String(a.created_at).replace("T", " ").slice(0, 16))}</td><td>${esc(a.applicant_name || "-")}</td>
      <td>${fmt(a.loan_amount)}</td><td>${esc(a.loan_purpose.replace("_", " "))}</td><td>${fmt(a.default_probability, 1)}%</td><td>${a.risk_score}</td>
      <td><span class="badge ${badgeClass(a.risk_category)}">${esc(a.risk_category)}</span></td>
      <td><button class="btn btn-sm btn-outline-primary" onclick="openDetail(${a.application_id})">View</button></td></tr>`).join("")
      : `<tr><td colspan="9" class="text-center text-muted py-4">No assessments yet. Use "New Assessment".</td></tr>`;
  } catch (e) { showAlert(e.message); }
}
document.getElementById("filterCat").addEventListener("change", loadApplications);
async function openDetail(id) {
  try {
    const r = await api("/api/applications/" + id);
    const body = document.getElementById("detailBody");
    renderResult(r, body, "chGaugeM", "chFactorsM");
    new bootstrap.Modal(document.getElementById("detailModal")).show();
  } catch (e) { showAlert(e.message); }
}

/* ---------- model insights ---------- */
async function loadModel() {
  try {
    const m = await api("/api/model-info");
    const rows = Object.entries(m.comparison).map(([name, c]) => {
      const t = c.test_at_0_5 || c["test_at_0.5"];
      return `<tr class="${name === m.best_model ? "table-success" : ""}"><td>${esc(name)}${name === m.best_model ? " ✔" : ""}</td>
        <td>${c.cv.roc_auc.toFixed(3)}</td><td>${c.cv.pr_auc.toFixed(3)}</td><td>${c.selection_score.toFixed(3)}</td>
        <td>${t.accuracy.toFixed(3)}</td><td>${t.precision.toFixed(3)}</td><td>${t.recall.toFixed(3)}</td><td>${t.f1.toFixed(3)}</td><td>${t.roc_auc.toFixed(3)}</td></tr>`;
    }).join("");
    document.getElementById("compareTable").innerHTML = `<table class="table table-sm"><thead><tr><th>Model</th><th>CV ROC-AUC</th><th>CV PR-AUC</th><th>Selection score</th>
      <th colspan="5" class="text-center">Test set at threshold 0.5: Acc / Prec / Recall / F1 / ROC-AUC</th></tr></thead><tbody>${rows}</tbody></table>
      <div class="text-muted">The best model is chosen from cross-validation on training data (mean of ROC-AUC and PR-AUC), never from accuracy alone and never from the test set.</div>`;
    const imp = m.permutation_importance.slice(0, 10);
    drawChart("chImp", { type: "bar", data: { labels: imp.map((i) => i.feature), datasets: [{ data: imp.map((i) => i.importance), backgroundColor: "#13315c" }] },
      options: { indexAxis: "y", plugins: { legend: { display: false } } } });
    document.getElementById("scoreExplain").textContent = m.score_explanation;
    document.getElementById("modelFacts").innerHTML = `Imbalance handling: ${esc(m.class_imbalance_handling)}<br>Risk bands: Low &lt; ${m.thresholds.low_risk_max * 100}%, Medium up to ${m.thresholds.high_risk_min * 100}%, High above.<br>Training rows: ${m.n_train}, test rows: ${m.n_test}, default rate ${(m.default_rate * 100).toFixed(1)}%.`;
    const plots = [["roc_curves", "ROC curves"], ["pr_curves", "Precision-recall curves"], ["confusion_matrix", "Confusion matrix"],
      ["calibration_curve", "Calibration"], ["xgboost_importance", "XGBoost importance"], ["correlation_heatmap", "Correlations"], ["shap_summary", "SHAP summary"]];
    document.getElementById("plots").innerHTML = plots.map(([f, t]) =>
      `<div class="col-md-4"><div class="small fw-bold">${t}</div><img class="img-fluid border rounded" src="/artifacts/plots/${f}.png" alt="${t}" onerror="this.parentElement.style.display='none'"></div>`).join("");
  } catch (e) { showAlert(e.message); }
}

loadDashboard();
