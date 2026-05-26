const form = document.querySelector("#reviewForm");
const reviewer = document.querySelector("#reviewer");
const endpointField = document.querySelector("#endpointField");
const runButton = document.querySelector("#runReview");
const serverStatus = document.querySelector("#serverStatus");
const loadSample = document.querySelector("#loadSample");
const paperText = document.querySelector("#paperText");
const paperFile = document.querySelector("#paperFile");
const decisionBand = document.querySelector("#decisionBand");
const decisionValue = document.querySelector("#decisionValue");
const confidenceValue = document.querySelector("#confidenceValue");
const summaryText = document.querySelector("#summaryText");
const strengthList = document.querySelector("#strengthList");
const weaknessList = document.querySelector("#weaknessList");
const questionList = document.querySelector("#questionList");
const dreamGrid = document.querySelector("#dreamGrid");
const evidenceList = document.querySelector("#evidenceList");
const markdownText = document.querySelector("#markdownText");
const metricTemplate = document.querySelector("#metricTemplate");
const evidenceTemplate = document.querySelector("#evidenceTemplate");

reviewer.addEventListener("change", () => {
  endpointField.classList.toggle("is-visible", reviewer.value === "openreviewer");
});

loadSample.addEventListener("click", async () => {
  setStatus("Loading sample");
  const response = await fetch("/api/sample");
  const payload = await response.json();
  paperText.value = payload.text || "";
  paperFile.value = "";
  setStatus("Sample loaded");
});

document.querySelectorAll("[data-view]").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll("[data-view]").forEach((item) => item.classList.remove("is-active"));
    document.querySelectorAll(".view").forEach((item) => item.classList.remove("is-active"));
    document.querySelectorAll(`[data-view="${tab.dataset.view}"]`).forEach((item) => item.classList.add("is-active"));
    document.querySelector(`#${tab.dataset.view}View`).classList.add("is-active");
  });
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const formData = new FormData(form);
  if (!paperFile.files.length && !paperText.value.trim()) {
    setStatus("Add paper text or file");
    paperText.focus();
    return;
  }

  runButton.disabled = true;
  setStatus("Reviewing");
  try {
    const response = await fetch("/api/review", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Review failed");
    }
    renderReview(payload.review, payload.markdown);
    setStatus("Review complete");
  } catch (error) {
    setStatus(error.message || "Review failed");
  } finally {
    runButton.disabled = false;
  }
});

function renderReview(review, markdown) {
  decisionValue.textContent = review.decision;
  confidenceValue.textContent = `${Math.round((review.confidence || 0) * 100)}%`;
  decisionBand.classList.toggle("accept", review.decision.includes("Accept"));
  decisionBand.classList.toggle("reject", review.decision.includes("Reject"));
  summaryText.textContent = review.summary || "";
  summaryText.classList.remove("empty");
  renderItems(strengthList, review.strengths || []);
  renderItems(weaknessList, review.weaknesses || []);
  renderItems(questionList, review.questions || []);
  renderMetrics(review.dream_assessment || []);
  renderEvidence(review.evidence_trace || []);
  markdownText.textContent = markdown || "";
}

function renderItems(container, items) {
  container.replaceChildren();
  items.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    container.append(li);
  });
}

function renderMetrics(metrics) {
  dreamGrid.replaceChildren();
  metrics.forEach((metric) => {
    const node = metricTemplate.content.cloneNode(true);
    node.querySelector("h3").textContent = metric.name;
    node.querySelector(".metric-top span").textContent = Number(metric.score).toFixed(2);
    node.querySelector(".meter i").style.width = `${Math.max(0, Math.min(1, metric.score)) * 100}%`;
    node.querySelector(".evidence").textContent = `Evidence: ${(metric.evidence_chunk_ids || []).join(", ") || "none"}`;
    const list = node.querySelector("ul");
    (metric.findings || []).forEach((finding) => {
      const li = document.createElement("li");
      li.textContent = finding;
      list.append(li);
    });
    dreamGrid.append(node);
  });
}

function renderEvidence(items) {
  evidenceList.replaceChildren();
  items.forEach((item) => {
    const node = evidenceTemplate.content.cloneNode(true);
    const dot = node.querySelector(".support-dot");
    dot.classList.toggle("supported", Boolean(item.supported));
    node.querySelector("h3").textContent = item.supported ? "Supported" : "Unsupported";
    node.querySelector("p").textContent = item.claim;
    node.querySelector("small").textContent = `Evidence: ${(item.evidence_chunk_ids || []).join(", ") || "none"}. ${item.note}`;
    evidenceList.append(node);
  });
}

function setStatus(message) {
  serverStatus.textContent = message;
}
