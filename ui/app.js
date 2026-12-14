const CONFIG = {
  apiUrl: localStorage.getItem("elonApiBaseUrl") || "http://localhost:8000",
};

const els = {
  question: document.getElementById("question"),
  maxTokens: document.getElementById("max-tokens"),
  tokensValue: document.getElementById("tokens-value"),
  temperature: document.getElementById("temperature"),
  temperatureValue: document.getElementById("temperature-value"),
  seed: document.getElementById("seed"),
  compare: document.getElementById("compare-button"),
  buttonLabel: document.getElementById("button-label"),
  error: document.getElementById("request-error"),
  grid: document.getElementById("results-grid"),
  subtitle: document.getElementById("results-subtitle"),
  badge: document.getElementById("run-badge"),
  healthPill: document.getElementById("health-pill"),
  healthText: document.getElementById("health-text"),
  apiUrl: document.getElementById("api-url"),
};

els.apiUrl.value = CONFIG.apiUrl;

function api(path) {
  return `${CONFIG.apiUrl.replace(/\/$/, "")}${path}`;
}

function setHealth(state, text) {
  els.healthPill.dataset.state = state;
  els.healthText.textContent = text;
}

function showError(message) {
  els.error.textContent = message;
  els.error.hidden = false;
}

function clearError() {
  els.error.textContent = "";
  els.error.hidden = true;
}

function formatLatency(value) {
  return value == null ? "-" : `${Math.round(value)} ms`;
}

function modelDescription(key) {
  return {
    base: "Un-fine-tuned reference model",
    lora: "Adapter trained on Elon interview Q&A",
    gguf: "Merged Q4_K_M CPU export",
  }[key] || "Model variant";
}

function renderCards(results) {
  els.grid.innerHTML = "";
  results.forEach((result, index) => {
    const card = document.createElement("article");
    card.className = `model-card model-${result.key}`;
    card.style.setProperty("--delay", `${index * 80}ms`);

    const header = document.createElement("div");
    header.className = "card-header";
    header.innerHTML = `<div><span class="card-kicker">${String(result.key).toUpperCase()}</span><h3></h3><p></p></div><span class="card-status"></span>`;
    header.querySelector("h3").textContent = result.label;
    header.querySelector("p").textContent = modelDescription(result.key);
    const status = header.querySelector(".card-status");
    status.textContent = result.status === "ok" ? "READY" : "ERROR";
    status.dataset.state = result.status;

    const answer = document.createElement("div");
    answer.className = "answer";
    if (result.status === "ok") {
      answer.textContent = result.answer || "The model returned an empty answer.";
    } else {
      answer.textContent = result.error || "This model could not be reached.";
      answer.classList.add("answer-error");
    }

    const meta = document.createElement("div");
    meta.className = "card-meta";
    meta.innerHTML = `<span>Latency</span><strong>${formatLatency(result.latency_ms)}</strong><span class="meta-divider"></span><span>Source</span><strong class="source-id"></strong>`;
    meta.querySelector(".source-id").textContent = result.model_id || "not reported";

    card.append(header, answer, meta);
    els.grid.appendChild(card);
  });
}

async function checkHealth() {
  setHealth("loading", "Checking API");
  try {
    const response = await fetch(api("/health"));
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || `Health check failed (${response.status})`);
    const loaded = (data.models || []).filter((model) => model.status === "loaded").length;
    const total = (data.models || []).length || 3;
    setHealth(data.status === "ok" ? "ok" : "degraded", `${loaded}/${total} models ready`);
  } catch (error) {
    setHealth("error", "API unavailable");
  }
}

async function compareModels() {
  const question = els.question.value.trim();
  if (!question) {
    showError("Enter a question before comparing the models.");
    els.question.focus();
    return;
  }

  clearError();
  els.compare.disabled = true;
  els.buttonLabel.textContent = "Running three inferences...";
  els.badge.textContent = "RUNNING";
  els.badge.dataset.state = "running";
  els.subtitle.textContent = "Each model is receiving the same prompt and settings.";

  const seed = els.seed.value.trim();
  const payload = {
    question,
    max_new_tokens: Number(els.maxTokens.value),
    temperature: Number(els.temperature.value),
    ...(seed ? { seed: Number(seed) } : {}),
  };

  try {
    const response = await fetch(api("/compare"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || `Comparison failed (${response.status})`);
    renderCards(data.results || []);
    const successCount = (data.results || []).filter((item) => item.status === "ok").length;
    els.badge.textContent = `${successCount}/3 COMPLETE`;
    els.badge.dataset.state = successCount === 3 ? "ok" : "degraded";
    els.subtitle.textContent = `Same question compared across ${data.results.length} model variants.`;
    checkHealth();
  } catch (error) {
    els.badge.textContent = "FAILED";
    els.badge.dataset.state = "error";
    showError(`Could not reach the comparison API. ${error.message} Check the API URL and make sure FastAPI is running.`);
  } finally {
    els.compare.disabled = false;
    els.buttonLabel.textContent = "Compare all three models";
  }
}

document.querySelectorAll(".prompt-chip").forEach((button) => {
  button.addEventListener("click", () => {
    els.question.value = button.dataset.prompt;
    els.question.focus();
  });
});
els.maxTokens.addEventListener("input", () => {
  els.tokensValue.textContent = els.maxTokens.value;
});
els.temperature.addEventListener("input", () => {
  els.temperatureValue.textContent = Number(els.temperature.value).toFixed(2);
});
els.compare.addEventListener("click", compareModels);
els.question.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") compareModels();
});
document.getElementById("save-api").addEventListener("click", () => {
  const value = els.apiUrl.value.trim().replace(/\/$/, "");
  CONFIG.apiUrl = value || "http://localhost:8000";
  els.apiUrl.value = CONFIG.apiUrl;
  localStorage.setItem("elonApiBaseUrl", CONFIG.apiUrl);
  clearError();
  checkHealth();
});

checkHealth();
