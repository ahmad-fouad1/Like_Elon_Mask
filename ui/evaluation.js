const REPORT_SOURCES = [
  "evaluation-results.json",
  "../evaluation/results.json",
  "/evaluation/results.json",
];

const MODEL_ORDER = ["base", "lora", "gguf"];
const MODEL_LABELS = {
  base: "Original Qwen3-1.7B",
  lora: "Fine-tuned FP16",
  gguf: "Quantized GGUF Q4_K_M",
};
const QUANTIZATION_KEYS = [
  "original_qwen3_1_7b",
  "fine_tuned_fp16",
  "quantized_gguf_q4_k_m",
];

const els = {
  state: document.getElementById("report-state"),
  stateText: document.getElementById("report-state-text"),
  notice: document.getElementById("report-notice"),
  reload: document.getElementById("reload-report"),
  summary: document.getElementById("report-summary"),
  dataset: document.getElementById("summary-dataset"),
  records: document.getElementById("summary-records"),
  split: document.getElementById("summary-split"),
  source: document.getElementById("summary-source"),
  lossSection: document.getElementById("loss-section"),
  lossGrid: document.getElementById("loss-grid"),
  qualitySection: document.getElementById("quality-section"),
  qualityTable: document.getElementById("quality-table"),
  accuracyNote: document.getElementById("accuracy-note"),
  quantizationSection: document.getElementById("quantization-section"),
  quantizationTable: document.getElementById("quantization-table"),
};

function setState(state, message) {
  els.state.dataset.state = state;
  els.stateText.textContent = message;
}

function showNotice(message, state = "warning") {
  els.notice.textContent = message;
  els.notice.dataset.state = state;
  els.notice.hidden = false;
}

function clearNotice() {
  els.notice.textContent = "";
  els.notice.hidden = true;
}

function formatNumber(value, digits = 2) {
  if (value == null || value === "") return "-";
  const number = Number(value);
  if (!Number.isFinite(number)) return String(value);
  return number.toFixed(digits).replace(/\.00$/, "");
}

function formatScore(value) {
  if (value == null || value === "") return "-";
  const number = Number(value);
  if (!Number.isFinite(number)) return String(value);
  return `${(number <= 1 ? number * 100 : number).toFixed(1)}%`;
}

function formatMetric(key, value) {
  if (value == null || value === "") return "-";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value !== "number") return String(value);
  if (/rouge|bert|exact|accuracy|quality|relevance|completeness/i.test(key)) {
    return formatScore(value);
  }
  if (/tps|throughput/i.test(key)) return `${formatNumber(value, 2)} tok/s`;
  if (/latency|ttft/i.test(key)) return `${formatNumber(value, 1)} ms`;
  if (/memory/i.test(key)) return `${formatNumber(value, 1)} MB`;
  if (/loss|perplexity/i.test(key)) return formatNumber(value, 3);
  return formatNumber(value, 2);
}

function cleanDataset(value) {
  return String(value || "Not specified").replace(/^.*[\\/]/, "");
}

function toModelEntries(models) {
  if (Array.isArray(models)) {
    return models.map((model) => [model.key || model.name || "model", model]);
  }
  if (models && typeof models === "object") return Object.entries(models);
  return [];
}

function modelValue(report, key) {
  const quantized = report.quantization_evaluation?.[key];
  if (quantized) return quantized;
  const sourceKey = { original_qwen3_1_7b: "base", fine_tuned_fp16: "lora", quantized_gguf_q4_k_m: "gguf" }[key];
  return report.models?.[sourceKey] || null;
}

function appendCell(row, value, className = "") {
  const cell = document.createElement("td");
  if (className) cell.className = className;
  cell.textContent = value;
  row.appendChild(cell);
}

function renderSummary(report, source) {
  els.dataset.textContent = cleanDataset(report.dataset);
  els.records.textContent = String(report.records ?? "Not specified");
  els.split.textContent = report.group_holdout ? "Group-disjoint holdout" : "Official test split";
  els.source.textContent = source;
  els.summary.hidden = false;
}

function renderLoss(report) {
  els.lossGrid.innerHTML = "";
  const entries = [
    ["fine_tuned_fp16", "Fine-tuned FP16"],
    ["quantized_gguf_q4_k_m", "Quantized GGUF Q4_K_M"],
  ];
  entries.forEach(([key, label]) => {
    const metrics = modelValue(report, key);
    if (!metrics) return;
    const card = document.createElement("article");
    card.className = `loss-card model-${key}`;
    const kicker = document.createElement("span");
    kicker.className = "card-kicker";
    kicker.textContent = key.replaceAll("_", " ").toUpperCase();
    const title = document.createElement("h3");
    title.textContent = label;
    const facts = document.createElement("div");
    facts.className = "loss-facts";
    [["Test loss", "test_loss"], ["Perplexity", "perplexity"]].forEach(([name, metric]) => {
      const fact = document.createElement("div");
      const labelElement = document.createElement("span");
      labelElement.textContent = name;
      const valueElement = document.createElement("strong");
      valueElement.textContent = formatMetric(metric, metrics[metric]);
      fact.append(labelElement, valueElement);
      facts.appendChild(fact);
    });
    card.append(kicker, title, facts);
    els.lossGrid.appendChild(card);
  });
  els.lossSection.hidden = !els.lossGrid.childElementCount;
}

function renderQuality(report) {
  els.qualityTable.innerHTML = "";
  const entries = toModelEntries(report.models).filter(([key]) => MODEL_ORDER.includes(key));
  entries.forEach(([key, metrics]) => {
    const row = document.createElement("tr");
    appendCell(row, metrics.label || MODEL_LABELS[key] || key, "model-name");
    appendCell(row, formatScore(metrics.rouge_l));
    appendCell(row, formatScore(metrics.bert_score_f1));
    appendCell(row, formatScore(metrics.exact_match));
    appendCell(row, formatScore(metrics.accuracy));
    els.qualityTable.appendChild(row);
  });
  els.qualitySection.hidden = !entries.length;
  els.accuracyNote.textContent = report.accuracy_definition
    ? `Accuracy definition: ${report.accuracy_definition}`
    : "Accuracy is reported from the saved evaluation JSON.";
}

function renderQuantization(report) {
  els.quantizationTable.innerHTML = "";
  const rows = [
    ["Response Quality", "response_quality"],
    ["Accuracy", "accuracy"],
    ["Relevance", "relevance"],
    ["Completeness", "completeness"],
    ["Generation Speed (TPS)", "generation_speed_tps"],
    ["Memory Consumption", "memory_consumption_mb"],
    ["Latency", "latency_ms"],
    ["TTFT", "ttft_ms"],
    ["Throughput", "throughput_tps"],
  ];
  const hasModel = QUANTIZATION_KEYS.some((key) => modelValue(report, key));
  rows.forEach(([label, metric]) => {
    const row = document.createElement("tr");
    appendCell(row, label, "metric-name");
    QUANTIZATION_KEYS.forEach((key) => {
      const value = modelValue(report, key)?.[metric];
      appendCell(row, formatMetric(metric, value));
    });
    els.quantizationTable.appendChild(row);
  });
  els.quantizationSection.hidden = !hasModel;
}

function renderReport(report, source) {
  renderSummary(report, source);
  renderLoss(report);
  renderQuality(report);
  renderQuantization(report);
}

async function fetchReport() {
  setState("loading", "Loading saved report");
  clearNotice();
  for (const source of REPORT_SOURCES) {
    try {
      const response = await fetch(source, { cache: "no-store" });
      if (!response.ok) continue;
      const report = await response.json();
      if (!report || typeof report !== "object") continue;
      renderReport(report, source);
      setState("ok", "Saved report loaded");
      return;
    } catch (error) {
      // Try the next supported location. The page is usable before the first
      // background evaluation has produced its JSON file.
    }
  }
  setState("error", "Report JSON not found");
  showNotice(
    "No saved evaluation JSON was found yet. Run the evaluation pipeline once, then reload this page. The UI does not start evaluation itself.",
    "error",
  );
  els.summary.hidden = true;
  els.lossSection.hidden = true;
  els.qualitySection.hidden = true;
  els.quantizationSection.hidden = true;
}

els.reload.addEventListener("click", fetchReport);
fetchReport();
