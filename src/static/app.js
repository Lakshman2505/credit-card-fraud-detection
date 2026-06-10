// Global variables for Chart.js instances to allow re-rendering
let hourlyChart = null;
let categoryChart = null;
let rocChart = null;
let importanceChart = null;

// DOM Elements
const algorithmSelect = document.getElementById("algorithm-select");
const rfParams = document.getElementById("rf-params");
const dtParams = document.getElementById("dt-params");
const lrParams = document.getElementById("lr-params");

// Tab Switching logic
const tabButtons = document.querySelectorAll(".tab-btn");
const tabPanes = document.querySelectorAll(".tab-pane");

tabButtons.forEach(btn => {
    btn.addEventListener("click", () => {
        if (btn.disabled) return;
        
        tabButtons.forEach(b => b.classList.remove("active"));
        tabPanes.forEach(p => p.classList.remove("active"));
        
        btn.classList.add("active");
        const tabId = btn.getAttribute("data-tab");
        document.getElementById(tabId).classList.add("active");
    });
});

// Dynamic Hyperparameters Forms visibility
algorithmSelect.addEventListener("change", (e) => {
    const alg = e.target.value;
    rfParams.classList.add("hidden");
    dtParams.classList.add("hidden");
    lrParams.classList.add("hidden");
    
    if (alg === "random_forest") {
        rfParams.classList.remove("hidden");
    } else if (alg === "decision_tree") {
        dtParams.classList.remove("hidden");
    } else if (alg === "logistic_regression") {
        lrParams.classList.remove("hidden");
    }
});

// Connect range sliders to visual text labels
const setupSlider = (sliderId, labelId) => {
    const slider = document.getElementById(sliderId);
    const label = document.getElementById(labelId);
    if (slider && label) {
        slider.addEventListener("input", (e) => {
            label.textContent = e.target.value;
        });
    }
};

setupSlider("rf-estimators", "rf-estimators-val");
setupSlider("rf-depth", "rf-depth-val");
setupSlider("dt-depth", "dt-depth-val");
setupSlider("dt-split", "dt-split-val");
setupSlider("lr-c", "lr-c-val");

// Check if a model is already trained/active on system load
async function checkActiveModel() {
    try {
        const res = await fetch("/api/active-model");
        const data = await res.json();
        
        if (data.status === "ready") {
            updateModelStatus(data.metadata);
            renderModelEvaluation(data.metadata);
        }
    } catch (err) {
        console.error("Failed to fetch active model details", err);
    }
}

// Update Header status card
function updateModelStatus(metadata) {
    const badge = document.getElementById("model-status-card");
    const statusText = document.getElementById("model-status-text");
    const predictBtn = document.getElementById("btn-predict");
    
    badge.className = "model-status-badge ready";
    
    // Format algorithm name
    const rawAlg = metadata.algorithm;
    let name = "Unknown";
    if (rawAlg === "random_forest") name = "Random Forest";
    else if (rawAlg === "decision_tree") name = "Decision Tree";
    else if (rawAlg === "logistic_regression") name = "Logistic Regression";
    
    statusText.innerHTML = `Active Model: <strong>${name}</strong> (F1: ${(metadata.metrics.f1 * 100).toFixed(1)}%)`;
    
    // Enable prediction button in sandbox
    predictBtn.disabled = false;
}

// Fetch general dataset distributions and build charts
async function loadDatasetStats() {
    try {
        const res = await fetch("/api/stats");
        const stats = await res.json();
        
        // 1. Render Hourly Chart
        const hourlyCtx = document.getElementById("chart-hourly").getContext("2d");
        const hours = stats.hourly_distribution.map(d => d.hour);
        const hourRates = stats.hourly_distribution.map(d => d.rate);
        
        hourlyChart = new Chart(hourlyCtx, {
            type: 'bar',
            data: {
                labels: hours.map(h => `${h}:00`),
                datasets: [{
                    label: 'Fraud Rate (%)',
                    data: hourRates,
                    backgroundColor: 'rgba(0, 229, 255, 0.4)',
                    borderColor: '#00e5ff',
                    borderWidth: 1.5,
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, ticks: { color: '#94a3b8' } },
                    y: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, ticks: { color: '#94a3b8' } }
                }
            }
        });
        
        // 2. Render Category Chart
        const catCtx = document.getElementById("chart-categories").getContext("2d");
        // Sort categories by fraud rate for layout
        const sortedCats = [...stats.category_distribution].sort((a, b) => b.rate - a.rate);
        const catLabels = sortedCats.map(d => d.category);
        const catRates = sortedCats.map(d => d.rate);
        
        categoryChart = new Chart(catCtx, {
            type: 'bar',
            data: {
                labels: catLabels.map(c => c.replace('_', ' ')),
                datasets: [{
                    label: 'Fraud Rate (%)',
                    data: catRates,
                    backgroundColor: 'rgba(255, 159, 10, 0.4)',
                    borderColor: '#ff9f0a',
                    borderWidth: 1.5,
                    borderRadius: 4
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, ticks: { color: '#94a3b8' } },
                    y: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, ticks: { color: '#94a3b8' } }
                }
            }
        });
        
    } catch (err) {
        console.error("Failed to load dataset stats", err);
    }
}

// Training Form submission
const trainingForm = document.getElementById("training-form");
const btnTrain = document.getElementById("btn-train");
const trainSpinner = document.getElementById("train-spinner");

trainingForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    
    // UI Loading state
    btnTrain.disabled = true;
    trainSpinner.classList.remove("hidden");
    
    const formData = new FormData(trainingForm);
    const algorithm = formData.get("algorithm");
    const sampling_strategy = formData.get("sampling_strategy");
    
    // Assemble hyperparameters
    const hyperparams = {};
    if (algorithm === "random_forest") {
        hyperparams.n_estimators = formData.get("n_estimators");
        hyperparams.max_depth = formData.get("max_depth");
        hyperparams.class_weight = formData.get("class_weight") || "none";
    } else if (algorithm === "decision_tree") {
        hyperparams.max_depth = formData.get("max_depth");
        hyperparams.min_samples_split = formData.get("min_samples_split");
    } else if (algorithm === "logistic_regression") {
        hyperparams.C = formData.get("C");
        hyperparams.class_weight = formData.get("class_weight") || "none";
    }
    
    try {
        const res = await fetch("/api/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                algorithm,
                sampling_strategy,
                hyperparams
            })
        });
        
        const data = await res.json();
        if (data.error) {
            alert(`Training Failed: ${data.error}`);
            return;
        }
        
        // Success
        updateModelStatus(data.metadata);
        renderModelEvaluation(data.metadata);
        
        // Enable and switch to Evaluation Tab
        const resultsTabBtn = document.getElementById("results-tab-btn");
        resultsTabBtn.disabled = false;
        resultsTabBtn.click();
        
    } catch (err) {
        console.error("Network error during training", err);
        alert("A connection error occurred during training.");
    } finally {
        btnTrain.disabled = false;
        trainSpinner.classList.add("hidden");
    }
});

// Render all metrics, confusion matrix, ROC curve and feature importances
function renderModelEvaluation(metadata) {
    const metrics = metadata.metrics;
    const cm = metadata.confusion_matrix;
    const rocPoints = metadata.roc_curve;
    const importances = metadata.feature_importances;
    
    // 1. Text scores
    document.getElementById("metric-f1").textContent = (metrics.f1 * 100).toFixed(1) + "%";
    document.getElementById("metric-auc").textContent = metrics.roc_auc.toFixed(3);
    document.getElementById("metric-precision").textContent = (metrics.precision * 100).toFixed(1) + "%";
    document.getElementById("metric-recall").textContent = (metrics.recall * 100).toFixed(1) + "%";
    
    // 2. Confusion matrix counts
    document.getElementById("cm-tn").textContent = cm.tn.toLocaleString();
    document.getElementById("cm-fp").textContent = cm.fp.toLocaleString();
    document.getElementById("cm-fn").textContent = cm.fn.toLocaleString();
    document.getElementById("cm-tp").textContent = cm.tp.toLocaleString();
    
    // Calculate color strengths for confusion matrix cells based on row percentages
    const row1Total = cm.tn + cm.fp;
    const row2Total = cm.fn + cm.tp;
    
    const tnPercent = row1Total > 0 ? cm.tn / row1Total : 0;
    const fpPercent = row1Total > 0 ? cm.fp / row1Total : 0;
    const fnPercent = row2Total > 0 ? cm.fn / row2Total : 0;
    const tpPercent = row2Total > 0 ? cm.tp / row2Total : 0;
    
    document.getElementById("cm-tn-cell").style.backgroundColor = `rgba(52, 199, 89, ${0.05 + tnPercent * 0.25})`;
    document.getElementById("cm-fp-cell").style.backgroundColor = `rgba(255, 59, 48, ${0.05 + fpPercent * 0.25})`;
    document.getElementById("cm-fn-cell").style.backgroundColor = `rgba(255, 59, 48, ${0.05 + fnPercent * 0.25})`;
    document.getElementById("cm-tp-cell").style.backgroundColor = `rgba(168, 85, 247, ${0.05 + tpPercent * 0.25})`;
    
    // 3. Render ROC Curve Chart
    const rocCtx = document.getElementById("chart-roc").getContext("2d");
    if (rocChart) rocChart.destroy();
    
    const fprVals = rocPoints.map(p => p.fpr);
    const tprVals = rocPoints.map(p => p.tpr);
    
    rocChart = new Chart(rocCtx, {
        type: 'line',
        data: {
            labels: fprVals,
            datasets: [
                {
                    label: 'Model ROC',
                    data: tprVals,
                    borderColor: '#a855f7',
                    borderWidth: 2.5,
                    fill: true,
                    backgroundColor: 'rgba(168, 85, 247, 0.15)',
                    pointRadius: 0,
                    tension: 0.1
                },
                {
                    label: 'Random Chance',
                    data: [0, 1],
                    borderColor: 'rgba(255, 255, 255, 0.15)',
                    borderWidth: 1.5,
                    borderDash: [5, 5],
                    pointRadius: 0,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    type: 'linear',
                    min: 0,
                    max: 1,
                    title: { display: true, text: 'False Positive Rate', color: '#94a3b8', font: { size: 10 } },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#94a3b8' }
                },
                y: {
                    min: 0,
                    max: 1,
                    title: { display: true, text: 'True Positive Rate', color: '#94a3b8', font: { size: 10 } },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#94a3b8' }
                }
            }
        }
    });
    
    // 4. Render Feature Importance Chart
    const impCtx = document.getElementById("chart-importance").getContext("2d");
    if (importanceChart) importanceChart.destroy();
    
    const impLabels = importances.map(i => i.feature.replace('category_', '').replace('gender_', 'gender: '));
    const impValues = importances.map(i => i.importance);
    
    // Color bar differently based on coefficient direction for Logistic Regression
    const barColors = importances.map(i => {
        if (metadata.algorithm === 'logistic_regression') {
            return i.direction === 1 ? 'rgba(255, 59, 48, 0.55)' : 'rgba(52, 199, 89, 0.55)';
        }
        return 'rgba(0, 229, 255, 0.55)';
    });
    
    const borderColors = importances.map(i => {
        if (metadata.algorithm === 'logistic_regression') {
            return i.direction === 1 ? '#ff3b30' : '#34c759';
        }
        return '#00e5ff';
    });
    
    importanceChart = new Chart(impCtx, {
        type: 'bar',
        data: {
            labels: impLabels,
            datasets: [{
                data: impValues,
                backgroundColor: barColors,
                borderColor: borderColors,
                borderWidth: 1.5,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Importance Strength', color: '#94a3b8', font: { size: 10 } },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#94a3b8' }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#94a3b8', font: { size: 10 } }
                }
            }
        }
    });
}

// Sandbox Prediction Form submission
const sandboxForm = document.getElementById("sandbox-form");
const btnPredict = document.getElementById("btn-predict");
const predictSpinner = document.getElementById("predict-spinner");
const sbEmptyState = document.getElementById("sb-empty-state");
const sbOutputCard = document.getElementById("sb-output-card");

sandboxForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    
    btnPredict.disabled = true;
    predictSpinner.classList.remove("hidden");
    
    const amt = document.getElementById("sb-amt").value;
    const category = document.getElementById("sb-category").value;
    const age = document.getElementById("sb-age").value;
    const hour = document.getElementById("sb-hour").value;
    const day_of_week = document.getElementById("sb-day").value;
    const distance_km = document.getElementById("sb-distance").value;
    const gender = document.getElementById("sb-gender").value;
    
    try {
        const res = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                amt, category, age, hour, day_of_week, distance_km, gender
            })
        });
        
        const data = await res.json();
        if (data.error) {
            alert(`Prediction Failed: ${data.error}`);
            return;
        }
        
        // Show results card
        sbEmptyState.classList.add("hidden");
        sbOutputCard.classList.remove("hidden");
        
        // Setup classes
        const outputPanel = document.getElementById("sb-output-card");
        const verdictBanner = document.getElementById("sb-verdict-banner");
        const verdictLabel = document.getElementById("sb-verdict-label");
        const verdictSub = document.getElementById("sb-verdict-sub text");
        const riskBadge = document.getElementById("sb-risk-badge");
        const gaugeFill = document.getElementById("sb-gauge-fill");
        const riskPctText = document.getElementById("sb-risk-pct");
        
        const prob = data.probability;
        const pred = data.prediction;
        
        // Update Verdict UI
        if (pred === 1) {
            outputPanel.className = "prediction-output-card fraudulent";
            verdictLabel.textContent = "FRAUD RISK";
            verdictSub.textContent = "Model flagged transaction as suspicious.";
        } else {
            outputPanel.className = "prediction-output-card legitimate";
            verdictLabel.textContent = "LEGITIMATE";
            verdictSub.textContent = "Model classified transaction as safe.";
        }
        
        // Update Risk Badge
        riskPctText.textContent = `${(prob * 100).toFixed(1)}%`;
        if (prob < 0.25) {
            riskBadge.textContent = "Low Risk";
            riskBadge.className = "risk-badge low";
            gaugeFill.setAttribute("stroke", "#34c759");
        } else if (prob < 0.70) {
            riskBadge.textContent = "Medium Risk";
            riskBadge.className = "risk-badge medium";
            gaugeFill.setAttribute("stroke", "#ff9f0a");
        } else {
            riskBadge.textContent = "High Risk";
            riskBadge.className = "risk-badge high";
            gaugeFill.setAttribute("stroke", "#ff3b30");
        }
        
        // Semi-circle SVG stroke-dashoffset animation
        // total path length is 126
        const maxOffset = 126;
        const offset = maxOffset - (prob * maxOffset);
        gaugeFill.style.strokeDashoffset = offset;
        
    } catch (err) {
        console.error("Prediction API error", err);
        alert("Failed to connect to the prediction server.");
    } finally {
        btnPredict.disabled = false;
        predictSpinner.classList.add("hidden");
    }
});

// App Entry Point
window.addEventListener("DOMContentLoaded", () => {
    loadDatasetStats();
    checkActiveModel();
});
