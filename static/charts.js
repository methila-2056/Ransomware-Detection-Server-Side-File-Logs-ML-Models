/**
 * Chart rendering for the AI-Based Ransomware Detection and Real-Time File
 * Encryption Alert System.
 *
 * Chart.js is loaded from a CDN. That is a deliberate trade-off rather than an
 * oversight: vendoring a charting library would add a build step and a large
 * committed artefact, while the dashboard is a local monitoring tool. The
 * consequence is that the charts need network access on first load; if it fails,
 * the tables the dashboard already renders remain fully functional and the chart
 * canvases show a fallback message rather than breaking the page.
 *
 * Every series here is read from /api/charts, which in turn reads
 * results/model_results.json. No number is computed in the browser, so what is
 * displayed is exactly what was recorded.
 */

const CHART_PALETTE = [
  '#4f9dff', '#ffb454', '#5fd98a', '#ff7b72', '#c39bff', '#7ee787',
];

let charts = {};

function palette(i) {
  return CHART_PALETTE[i % CHART_PALETTE.length];
}

function ensureCanvas(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  // Chart.js refuses to render into a canvas that already has a chart attached.
  if (charts[id]) {
    charts[id].destroy();
    delete charts[id];
  }
  const ctx = el.getContext('2d');
  ctx.clearRect(0, 0, el.width, el.height);
  return ctx;
}

function showFallback(id, message) {
  const el = document.getElementById(id);
  if (el && el.parentElement) {
    let note = el.parentElement.querySelector('.chart-fallback');
    if (!note) {
      note = document.createElement('p');
      note.className = 'chart-fallback';
      el.parentElement.appendChild(note);
    }
    note.textContent = message;
    note.style.display = 'block';
  }
}

function clearFallback(id) {
  const el = document.getElementById(id);
  if (!el || !el.parentElement) return;
  const note = el.parentElement.querySelector('.chart-fallback');
  if (note) note.style.display = 'none';
}

function baseOptions(extra) {
  return Object.assign({
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    interaction: { mode: 'nearest', intersect: false },
    plugins: {
      legend: { labels: { color: '#c9d1d9', boxWidth: 12, font: { size: 11 } } },
      tooltip: {
        backgroundColor: '#0d1117',
        borderColor: '#30363d',
        borderWidth: 1,
        titleColor: '#e6edf3',
        bodyColor: '#c9d1d9',
      },
    },
    scales: {
      x: {
        grid: { color: 'rgba(48,54,61,0.5)' },
        ticks: { color: '#8b949e', font: { size: 10 } },
      },
      y: {
        grid: { color: 'rgba(48,54,61,0.5)' },
        ticks: { color: '#8b949e', font: { size: 10 } },
      },
    },
  }, extra || {});
}

function renderROC(models) {
  const id = 'rocChart';
  const ctx = ensureCanvas(id);
  if (!ctx) return;
  if (!window.Chart) { showFallback(id, 'Chart library unavailable.'); return; }

  // Diagonal reference: a random classifier.
  const datasets = [{
    label: 'Random',
    data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
    borderColor: '#484f58',
    borderDash: [4, 4],
    borderWidth: 1,
    pointRadius: 0,
    fill: false,
  }];

  models.forEach((m, i) => {
    if (!m.ROC || !m.ROC.x || m.ROC.x.length === 0) return;
    datasets.push({
      label: `${m.Model} (AUC ${(m.AUC || 0).toFixed(4)})`,
      data: m.ROC.x.map((x, k) => ({ x, y: m.ROC.y[k] })),
      borderColor: palette(i),
      backgroundColor: 'transparent',
      borderWidth: 2,
      pointRadius: 0,
      tension: 0.1,
      fill: false,
    });
  });

  if (datasets.length === 1) { showFallback(id, 'No ROC data recorded.'); return; }
  clearFallback(id);

  charts[id] = new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: baseOptions({
      scales: {
        x: {
          type: 'linear', min: 0, max: 1,
          title: { display: true, text: 'False positive rate', color: '#8b949e' },
          grid: { color: 'rgba(48,54,61,0.5)' },
          ticks: { color: '#8b949e', font: { size: 10 } },
        },
        y: {
          type: 'linear', min: 0, max: 1,
          title: { display: true, text: 'True positive rate', color: '#8b949e' },
          grid: { color: 'rgba(48,54,61,0.5)' },
          ticks: { color: '#8b949e', font: { size: 10 } },
        },
      },
    }),
  });
}

function renderPR(models) {
  const id = 'prChart';
  const ctx = ensureCanvas(id);
  if (!ctx) return;
  if (!window.Chart) { showFallback(id, 'Chart library unavailable.'); return; }

  const datasets = models
    .filter(m => m.PR && m.PR.x && m.PR.x.length > 0)
    .map((m, i) => ({
      label: `${m.Model} (AP ${(m.AveragePrecision || 0).toFixed(4)})`,
      data: m.PR.x.map((x, k) => ({ x, y: m.PR.y[k] })),
      borderColor: palette(i),
      backgroundColor: 'transparent',
      borderWidth: 2,
      pointRadius: 0,
      tension: 0.1,
      fill: false,
    }));

  if (datasets.length === 0) { showFallback(id, 'No PR data recorded.'); return; }
  clearFallback(id);

  charts[id] = new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: baseOptions({
      scales: {
        x: {
          type: 'linear', min: 0, max: 1,
          title: { display: true, text: 'Recall', color: '#8b949e' },
          grid: { color: 'rgba(48,54,61,0.5)' },
          ticks: { color: '#8b949e', font: { size: 10 } },
        },
        y: {
          type: 'linear', min: 0, max: 1,
          title: { display: true, text: 'Precision', color: '#8b949e' },
          grid: { color: 'rgba(48,54,61,0.5)' },
          ticks: { color: '#8b949e', font: { size: 10 } },
        },
      },
    }),
  });
}

function renderMetrics(models) {
  const id = 'metricsChart';
  const ctx = ensureCanvas(id);
  if (!ctx) return;
  if (!window.Chart) { showFallback(id, 'Chart library unavailable.'); return; }

  const labels = models.map(m => m.Model);
  const datasets = [
    { key: 'Accuracy', label: 'Accuracy' },
    { key: 'Sensitivity', label: 'Sensitivity (recall)' },
    { key: 'Specificity', label: 'Specificity (TNR)' },
    { key: 'F1', label: 'F1 score' },
  ].map((spec, i) => ({
    label: spec.label,
    data: models.map(m => m[spec.key]),
    backgroundColor: palette(i),
    borderColor: palette(i),
    borderWidth: 1,
  }));

  if (models.length === 0) { showFallback(id, 'No results recorded.'); return; }
  clearFallback(id);

  charts[id] = new Chart(ctx, {
    type: 'bar',
    data: { labels, datasets },
    options: baseOptions({
      scales: {
        x: { grid: { display: false }, ticks: { color: '#8b949e', font: { size: 10 } } },
        y: {
          min: 0, max: 1,
          title: { display: true, text: 'Rate', color: '#8b949e' },
          grid: { color: 'rgba(48,54,61,0.5)' },
          ticks: { color: '#8b949e', font: { size: 10 } },
        },
      },
    }),
  });
}

function renderSweep(model) {
  const id = 'sweepChart';
  const ctx = ensureCanvas(id);
  if (!ctx) return;
  if (!window.Chart) { showFallback(id, 'Chart library unavailable.'); return; }
  if (!model || !model.Sweep || model.Sweep.length === 0) {
    showFallback(id, 'No threshold sweep recorded.');
    return;
  }
  clearFallback(id);

  const points = model.Sweep.map(r => ({
    x: r.threshold,
    y: r.sensitivity,
  }));

  charts[id] = new Chart(ctx, {
    type: 'line',
    data: {
      datasets: [
        {
          label: `${model.Model} sensitivity`,
          data: points,
          borderColor: '#4f9dff',
          backgroundColor: 'rgba(79,157,255,0.12)',
          borderWidth: 2,
          pointRadius: 3,
          fill: true,
          tension: 0,
        },
        {
          label: 'Paper fixed threshold 0.5',
          data: [{ x: 0.5, y: model.Sensitivity },
                 { x: 0.5, y: 0 }],
          borderColor: '#ff7b72',
          borderDash: [4, 4],
          borderWidth: 1,
          pointRadius: 0,
          fill: false,
        },
        {
          label: 'Selected threshold',
          data: [{ x: model.SelectedThreshold, y: model.Sensitivity },
                 { x: model.SelectedThreshold, y: 0 }],
          borderColor: '#5fd98a',
          borderWidth: 1,
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: baseOptions({
      scales: {
        x: {
          min: 0, max: 1,
          title: { display: true, text: 'Decision threshold', color: '#8b949e' },
          grid: { color: 'rgba(48,54,61,0.5)' },
          ticks: { color: '#8b949e', font: { size: 10 } },
        },
        y: {
          min: 0, max: 1,
          title: { display: true, text: 'Sensitivity', color: '#8b949e' },
          grid: { color: 'rgba(48,54,61,0.5)' },
          ticks: { color: '#8b949e', font: { size: 10 } },
        },
      },
    }),
  });
}

function renderScale(scale) {
  const id = 'scaleChart';
  const ctx = ensureCanvas(id);
  if (!ctx) return;
  if (!window.Chart) { showFallback(id, 'Chart library unavailable.'); return; }
  if (!scale || !scale.Models) { showFallback(id, 'No scale study recorded.'); return; }
  clearFallback(id);

  const names = Object.keys(scale.Models);
  const datasets = names.map((name, i) => ({
    label: name,
    data: scale.Models[name].map(p => ({ x: p.Windows, y: p.Sensitivity })),
    borderColor: palette(i),
    backgroundColor: 'transparent',
    borderWidth: 2,
    pointRadius: 3,
    tension: 0.1,
  }));

  if (scale.BasePaper) {
    datasets.push({
      label: `Base paper (${scale.BasePaper.Sensitivity}, 2.5M entries)`,
      data: [{ x: scale.BasePaper.LogEntries || 2500000,
               y: scale.BasePaper.Sensitivity }],
      borderColor: '#ffb454',
      backgroundColor: 'transparent',
      borderWidth: 2,
      pointRadius: 6,
      pointStyle: 'crossRot',
      fill: false,
    });
  }

  charts[id] = new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: baseOptions({
      scales: {
        x: {
          type: 'logarithmic',
          title: { display: true, text: 'Trace windows (log scale)',
                   color: '#8b949e' },
          grid: { color: 'rgba(48,54,61,0.5)' },
          ticks: { color: '#8b949e', font: { size: 10 } },
        },
        y: {
          title: { display: true, text: 'Sensitivity at threshold 0.5',
                   color: '#8b949e' },
          grid: { color: 'rgba(48,54,61,0.5)' },
          ticks: { color: '#8b949e', font: { size: 10 } },
        },
      },
    }),
  });
}

async function loadCharts() {
  if (!document.getElementById('rocChart')) return;
  try {
    const response = await fetch('/api/charts');
    if (!response.ok) throw new Error(`status ${response.status}`);
    const data = await response.json();
    if (data.error) throw new Error(data.error);

    renderROC(data.models);
    renderPR(data.models);
    renderMetrics(data.models);

    // The threshold sweep belongs to one model; the lowest-cost one is the one
    // an operator would deploy, so that is the curve shown.
    let best = null;
    data.models.forEach(m => {
      if (!best || (m.TotalCost || Infinity) < (best.TotalCost || Infinity)) best = m;
    });
    renderSweep(best);
    renderScale(data.scale);
  } catch (err) {
    ['rocChart', 'prChart', 'metricsChart', 'sweepChart', 'scaleChart']
      .forEach(id => showFallback(id, `Charts unavailable: ${err.message}`));
  }
}

document.addEventListener('DOMContentLoaded', loadCharts);
window.addEventListener('resize', () => {
  Object.values(charts).forEach(c => { try { c.resize(); } catch (e) { /* ignore */ } });
});
