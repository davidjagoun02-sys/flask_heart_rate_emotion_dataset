const form = document.querySelector("#prediction-form");
const submitButton = document.querySelector("#submit-button");
const formError = document.querySelector("#form-error");
const resultPanel = document.querySelector("#result");
const historyKey = "emotion-prediction-history-v1";

function reportHistoryWarning(message) {
  const notice = document.querySelector("#history-warning");
  notice.textContent = message;
  notice.hidden = !message;
}

function readHistory() {
  try {
    const raw = localStorage.getItem(historyKey);
    if (raw === null) {
      return [];
    }
    const stored = JSON.parse(raw);
    if (!Array.isArray(stored)) {
      throw new TypeError("Le format de l’historique est invalide.");
    }
    return stored;
  } catch (error) {
    reportHistoryWarning("L’historique local est inaccessible ou invalide dans ce navigateur.");
    return [];
  }
}

function renderHistory() {
  const history = readHistory();
  const table = document.querySelector("#history-table");
  const body = document.querySelector("#history-body");
  const empty = document.querySelector("#empty-history");
  const clearButton = document.querySelector("#clear-history");
  body.replaceChildren();
  table.hidden = history.length === 0;
  empty.hidden = history.length > 0;
  clearButton.hidden = history.length === 0;

  for (const entry of history) {
    const row = document.createElement("tr");
    const values = [
      new Date(entry.timestamp).toLocaleString(),
      `${entry.heart_rate} bpm`,
      entry.model_name,
      entry.prediction_label,
      `${Math.round(entry.confidence * 100)} %`,
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    body.append(row);
  }
}

function renderResult(data) {
  document.querySelector("#result-title").textContent = data.prediction_label;
  document.querySelector("#result-meta").textContent =
    `${data.heart_rate} bpm · ${data.model_name}`;

  const predicted = data.probabilities.find((item) => item.class === data.prediction);
  const confidence = predicted ? predicted.probability : 0;
  document.querySelector("#confidence").textContent = `${Math.round(confidence * 100)} %`;
  document.querySelector("#gauge").style.setProperty("--value", `${confidence * 100}%`);

  const chart = document.querySelector("#probability-chart");
  chart.replaceChildren();
  for (const item of data.probabilities) {
    const row = document.createElement("div");
    row.className = `bar-row${item.class === data.prediction ? " is-predicted" : ""}`;
    const label = document.createElement("span");
    label.className = "bar-label";
    label.textContent = item.label;
    const track = document.createElement("span");
    track.className = "bar-track";
    const fill = document.createElement("span");
    fill.className = "bar-fill";
    fill.style.width = `${Math.max(0, Math.min(100, item.probability * 100))}%`;
    track.append(fill);
    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = `${(item.probability * 100).toFixed(1)} %`;
    row.append(label, track, value);
    chart.append(row);
  }
  resultPanel.hidden = false;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  formError.hidden = true;
  submitButton.disabled = true;
  submitButton.textContent = "Analyse en cours…";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        heart_rate: document.querySelector("#heart-rate").value,
        model: document.querySelector("#model").value,
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "La prédiction n’a pas pu être calculée.");
    }

    renderResult(data);
    const predicted = data.probabilities.find((item) => item.class === data.prediction);
    try {
      const history = readHistory();
      history.unshift({
        timestamp: new Date().toISOString(),
        heart_rate: data.heart_rate,
        model_name: data.model_name,
        prediction_label: data.prediction_label,
        confidence: predicted ? predicted.probability : 0,
      });
      localStorage.setItem(historyKey, JSON.stringify(history.slice(0, 20)));
      reportHistoryWarning("");
    } catch (error) {
      reportHistoryWarning("La prédiction a réussi, mais l’historique n’a pas pu être enregistré dans ce navigateur.");
    }
    renderHistory();
  } catch (error) {
    formError.textContent = error.message || "Une erreur inattendue est survenue.";
    formError.hidden = false;
  } finally {
    submitButton.disabled = false;
    submitButton.innerHTML = 'Analyser la fréquence <span aria-hidden="true">→</span>';
  }
});

document.querySelector("#clear-history").addEventListener("click", () => {
  try {
    localStorage.removeItem(historyKey);
    reportHistoryWarning("");
    renderHistory();
  } catch (error) {
    reportHistoryWarning("L’historique n’a pas pu être effacé dans ce navigateur.");
  }
});

renderHistory();
