const state = { predict: null, rank: null };

const ids = (flow) => ({
  input: document.querySelector(`#${flow}-input`),
  empty: document.querySelector(`#${flow}-empty`),
  result: document.querySelector(`#${flow}-result`),
  error: document.querySelector(`#${flow}-error`),
  button: document.querySelector(`[data-run="${flow}"]`),
});

async function loadExample(flow) {
  const response = await fetch(`/test_data/${flow === "predict" ? "predict_impression" : "rank_candidates"}.json`);
  const data = await response.json();
  state[flow] = data;
  ids(flow).input.value = JSON.stringify(data, null, 2);
  clearOutput(flow);
}

function clearOutput(flow) {
  const elements = ids(flow);
  elements.empty.classList.remove("hidden");
  elements.result.classList.add("hidden");
  elements.error.classList.add("hidden");
}

function showError(flow, payload) {
  const elements = ids(flow);
  elements.empty.classList.add("hidden");
  elements.result.classList.add("hidden");
  elements.error.classList.remove("hidden");
  const schema = payload.example_schema
    ? `<p>Expected schema:</p><pre>${escapeHtml(JSON.stringify(payload.example_schema, null, 2))}</pre>`
    : "";
  elements.error.innerHTML = `<strong>Input warning</strong><div>${escapeHtml(payload.error || "Unknown error")}</div>${schema}`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;",
  })[char]);
}

const percent = (value) => `${(value * 100).toFixed(2)}%`;
const decimal = (value) => value == null ? "—" : Number(value).toFixed(5);

function renderPrediction(data) {
  const elements = ids("predict");
  elements.empty.classList.add("hidden");
  elements.error.classList.add("hidden");
  elements.result.classList.remove("hidden");
  document.querySelector("#probability-value").textContent = percent(data.prediction.p_click);
  document.querySelector("#probability-bar").style.width = percent(data.prediction.p_click);
  document.querySelector("#raw-value").textContent = decimal(data.prediction.raw_pctr);
  document.querySelector("#no-click-value").textContent = percent(data.prediction.p_no_click);
  document.querySelector("#character-value").textContent = data.character_known ? "Known" : "Unseen";
  document.querySelector("#predict-json").textContent = JSON.stringify(data, null, 2);
}

function renderRanking(data) {
  const elements = ids("rank");
  elements.empty.classList.add("hidden");
  elements.error.classList.add("hidden");
  elements.result.classList.remove("hidden");
  document.querySelector("#winner-id").textContent = data.winner?.candidate_id || "No eligible candidate";
  document.querySelector("#winner-score").textContent = data.winner
    ? `pCTR ${decimal(data.winner.pctr)} · final score ${decimal(data.winner.final_score)}`
    : "All candidates were filtered";
  const s = data.summary;
  document.querySelector("#rank-summary").textContent = `${s.eligible_count} eligible · ${s.excluded_count} excluded · ${s.candidate_count} total`;
  document.querySelector("#rank-table").innerHTML = data.ranked_candidates.map((item) => `
    <tr>
      <td>${item.rank ?? "—"}</td>
      <td>${escapeHtml(item.candidate_id)}</td>
      <td>${decimal(item.pctr)}</td>
      <td>${decimal(item.final_score)}</td>
      <td class="${item.eligible ? "status-ok" : "status-out"}">${item.eligible ? "eligible" : "excluded"}</td>
    </tr>`).join("");
  document.querySelector("#rank-json").textContent = JSON.stringify(data, null, 2);
}

async function run(flow) {
  const elements = ids(flow);
  elements.button.disabled = true;
  elements.error.classList.add("hidden");
  let body;
  try {
    body = JSON.parse(elements.input.value);
  } catch (error) {
    showError(flow, { error: `Invalid JSON: ${error.message}`, example_schema: state[flow] });
    elements.button.disabled = false;
    return;
  }
  try {
    const response = await fetch(`/api/${flow}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) showError(flow, data);
    else if (flow === "predict") renderPrediction(data);
    else renderRanking(data);
  } catch (error) {
    showError(flow, { error: `Could not reach the local demo server: ${error.message}` });
  } finally {
    elements.button.disabled = false;
  }
}

document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab, .panel").forEach((item) => item.classList.remove("active"));
  tab.classList.add("active");
  document.querySelector(`#${tab.dataset.tab}-panel`).classList.add("active");
}));
document.querySelectorAll("[data-load]").forEach((button) => button.addEventListener("click", () => loadExample(button.dataset.load)));
document.querySelectorAll("[data-run]").forEach((button) => button.addEventListener("click", () => run(button.dataset.run)));

Promise.all([loadExample("predict"), loadExample("rank")]);
