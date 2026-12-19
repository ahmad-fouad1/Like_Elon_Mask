const REPORT_SOURCES = [
  "evaluation-results.json",
  "../evaluation/results.json",
  "/evaluation/results.json",
];

const MODEL_LABELS = {
  base: "Base Qwen3 1.7B",
  lora: "Fine-tuned LoRA",
  gguf: "Fine-tuned Q4_K_M GGUF",
};

const PRIORITIES = [
  {
    number: "01",
    title: "Test Loss + Perplexity",
    purpose: "Check generalization",
    keys: ["test_loss_perplexity", "test_loss", "loss_perplexity", "generalization"],
  },
  {
    number: "02",
    title: "Human / LLM Evaluation",
    purpose: "Measure response quality",
    keys: ["human_llm_evaluation", "human_llm", "human_evaluation", "llm_evaluation"],
  },
  {
    number: "03",
    title: "Persona Consistency",
    purpose: "Check whether fine-tuning achieved its goal",
    keys: ["persona_consistency", "persona"],
  },
  {
    number: "04",
    title: "FP16 vs Q4_K_M Comparison",
    purpose: "Measure quantization impact",
    keys: ["fp16_vs_q4_k_m", "fp16_vs_q4", "quantization", "quantization_comparison"],
  },
  {
    number: "05",
    title: "MMLU + TruthfulQA",
    purpose: "Check general capabilities and truthfulness",
    keys: ["mmlu_truthfulqa", "mmlu_and_truthfulqa", "general_capabilities", "benchmarks"],
  },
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
  scorecard: document.getElementById("scorecard-section"),
  scorecardGrid: document.getElementById("scorecard-grid"),
  priorities: document.getElementById("priority-list"),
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

function humanize(value) {
  return String(value)
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function formatNumber(value, digits = 2) {
  if (value == null || value === "") return "-";
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits).replace(/\.00$/, "") : String(value);
}

function formatMetric(key, value) {
  if (value == null || value === "") return "-";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value !== "number") return String(value);
  if (/_rate$|_f1$|^score$|accuracy|consistency|quality|truthful/i.test(key)) {
    return `${(value <= 1 ? value * 100 : value).toFixed(1)}%`;
  }
  if (/latency/i.test(key)) return `${formatNumber(value, 1)} ms`;
  if (/loss|perplexity/i.test(key)) return formatNumber(value, 3);
  return formatNumber(value, 2);
}

function toModelEntries(models) {
  if (Array.isArray(models)) {
    return models.map((model) => [model.key || model.name || "model", model]);
  }
  if (models && typeof models === "object") return Object.entries(models);
  return [];
}

function scalarFacts(value, prefix = "", output = []) {
  if (value == null) return output;
  if (Array.isArray(value)) {
    value.forEach((item, index) => scalarFacts(item, `${prefix} ${index + 1}`, output));
    return output;
  }
  if (typeof value === "object") {
    Object.entries(value).forEach(([key, item]) => {
      scalarFacts(item, prefix ? `${prefix} / ${key}` : key, output);
    });
    return output;
  }
  output.push({ key: prefix, value });
  return output;
}

function appendFact(container, label, value) {
  const fact = document.createElement("div");
  fact.className = "report-fact";
  const labelElement = document.createElement("span");
  labelElement.textContent = humanize(label);
  const valueElement = document.createElement("strong");
  valueElement.textContent = String(value);
  fact.append(labelElement, valueElement);
  container.appendChild(fact);
}

function findNestedValue(report, keys) {
  const containers = [
    report,
    report.evaluations,
    report.evaluation_sections,
    report.sections,
    report.metrics,
  ];
  for (const container of containers) {
    if (!container || typeof container !== "object") continue;
    for (const key of keys) {
      if (Object.prototype.hasOwnProperty.call(container, key)) return container[key];
    }
  }
  if (keys.includes("test_loss_perplexity")) {
    const value = {};
    if (report.test_loss != null) value.test_loss = report.test_loss;
    if (report.perplexity != null) value.perplexity = report.perplexity;
    if (Object.keys(value).length) return value;
  }
  if (keys.includes("human_llm_evaluation")) {
    const value = {};
    if (report.human_score != null) value.human_score = report.human_score;
    if (report.llm_score != null) value.llm_score = report.llm_score;
    if (Object.keys(value).length) return value;
  }
  if (keys.includes("mmlu_truthfulqa")) {
    const value = {};
    if (report.mmlu != null) value.mmlu = report.mmlu;
    if (report.truthfulqa != null) value.truthfulqa = report.truthfulqa;
    if (Object.keys(value).length) return value;
  }
  return null;
}

function createEmptyState(text) {
  const empty = document.createElement("div");
  empty.className = "report-empty";
  empty.textContent = text;
  return empty;
}

function renderScorecard(report) {
  const entries = toModelEntries(report.models);
  els.scorecardGrid.innerHTML = "";
  if (!entries.length) {
    els.scorecard.hidden = true;
    return;
  }

  entries.forEach(([key, metrics], index) => {
    const card = document.createElement("article");
    card.className = `scorecard-card model-${key}`;
    card.style.setProperty("--delay", `${index * 70}ms`);

    const header = document.createElement("div");
    header.className = "scorecard-header";
    const kicker = document.createElement("span");
    kicker.className = "card-kicker";
    kicker.textContent = String(key).toUpperCase();
    const title = document.createElement("h3");
    title.textContent = metrics.label || MODEL_LABELS[key] || humanize(key);
    header.append(kicker, title);

    const facts = document.createElement("div");
    facts.className = "scorecard-facts";
    [
      ["success_rate", "Successful responses"],
      ["token_f1", "Token F1"],
      ["rouge_l_f1", "ROUGE-L F1"],
      ["latency_ms_mean", "Mean latency"],
      ["latency_ms_p95", "P95 latency"],
      ["answer_tokens_mean", "Mean answer length"],
    ].forEach(([metric, label]) => {
      if (!(metric in metrics)) return;
      const fact = document.createElement("div");
      fact.className = "report-fact";
      const labelElement = document.createElement("span");
      labelElement.textContent = label;
      const valueElement = document.createElement("strong");
      valueElement.textContent = formatMetric(metric, metrics[metric]);
      fact.append(labelElement, valueElement);
      facts.appendChild(fact);
    });

    const footer = document.createElement("div");
    footer.className = "scorecard-footer";
    footer.textContent = `${metrics.successful ?? 0}/${metrics.evaluated ?? 0} successful · ${metrics.failed ?? 0} failed`;
    card.append(header, facts, footer);
    els.scorecardGrid.appendChild(card);
  });
  els.scorecard.hidden = false;
}

function renderPrioritySections(report) {
  els.priorities.innerHTML = "";
  PRIORITIES.forEach((priority) => {
    const section = document.createElement("article");
    section.className = "priority-card";

    const number = document.createElement("span");
    number.className = "priority-number";
    number.textContent = priority.number;
    const content = document.createElement("div");
    content.className = "priority-content";
    const heading = document.createElement("div");
    heading.className = "priority-heading";
    const title = document.createElement("h3");
    title.textContent = priority.title;
    const purpose = document.createElement("span");
    purpose.textContent = priority.purpose;
    heading.append(title, purpose);
    content.appendChild(heading);

    const value = findNestedValue(report, priority.keys);
    if (value == null) {
      content.appendChild(
        createEmptyState("Not present in the saved JSON yet. Add this evaluation section to populate the report."),
      );
    } else if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
      const facts = document.createElement("div");
      facts.className = "priority-facts";
      appendFact(facts, "Result", formatMetric(priority.keys[0], value));
      content.appendChild(facts);
    } else {
      const facts = document.createElement("div");
      facts.className = "priority-facts";
      scalarFacts(value).forEach((fact) => appendFact(facts, fact.key, formatMetric(fact.key, fact.value)));
      content.appendChild(facts.childElementCount ? facts : createEmptyState("No scalar metrics found in this section."));
    }
    section.append(number, content);
    els.priorities.appendChild(section);
  });
}

function renderReport(report, source) {
  const dataset = report.dataset || report.metadata?.dataset || "Not specified";
  const records = report.records ?? report.metadata?.records ?? "Not specified";
  const split = report.group_holdout ? "Group-disjoint holdout" : "Official test split";
  els.dataset.textContent = String(dataset).replace(/^.*[\\/]/, "");
  els.records.textContent = String(records);
  els.split.textContent = split;
  els.source.textContent = source;
  els.summary.hidden = false;
  renderScorecard(report);
  renderPrioritySections(report);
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
      // Try the next supported location. The page is also usable before the
      // first background evaluation has produced its JSON file.
    }
  }
  setState("error", "Report JSON not found");
  showNotice(
    "No saved evaluation JSON was found yet. Run the evaluation pipeline once, then reload this page. The UI does not start the evaluation itself.",
    "error",
  );
  els.summary.hidden = true;
  els.scorecard.hidden = true;
}

els.reload.addEventListener("click", fetchReport);
renderPrioritySections({});
fetchReport();
