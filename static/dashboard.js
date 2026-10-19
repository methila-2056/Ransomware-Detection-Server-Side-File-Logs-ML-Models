// Dashboard JavaScript - AI-Based Ransomware Detection and Real-Time File Encryption Alert System
// Based on: Aranyi et al. (2026), J. Inf. Secur., 8

var isMonitoring = false;
var pollTimer = null;
var lastAlertTime = 0;
var API = '';

function $(id) { return document.getElementById(id); }

// ── Init ────────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', function() {
    fetchStatus();
    fetchModelResults();
    pollTimer = setInterval(function() {
        fetchStatus();
        fetchPrediction();
        fetchHistory();
    }, 1500);
});

// ── API ─────────────────────────────────────────────────────────────────────

function fetchStatus() {
    fetch(API + '/api/status')
        .then(function(r) { return r.json(); })
        .then(function(d) {
            isMonitoring = d.monitoring;
            renderStatus(d);
            renderButtons();
        })
        .catch(function() {});
}

function fetchPrediction() {
    if (!isMonitoring) return;
    fetch(API + '/api/current-prediction')
        .then(function(r) { return r.json(); })
        .then(function(d) { renderDetection(d); })
        .catch(function() {});
}

function fetchModelResults() {
    fetch(API + '/api/model-results')
        .then(function(r) { return r.json(); })
        .then(function(d) {
            renderModelTable(d);
            renderConfusionMatrices(d);
            renderCostBars(d);
        })
        .catch(function() {});
}

function fetchHistory() {
    fetch(API + '/api/detection-history?limit=40')
        .then(function(r) { return r.json(); })
        .then(function(d) { renderHistory(d); })
        .catch(function() {});
}

// ── Render: Status Strip ────────────────────────────────────────────────────

function renderStatus(d) {
    var dot = $('monitorDot');
    var ms = $('monitoringStatus');
    if (d.monitoring) {
        ms.textContent = 'RUNNING';
        dot.className = 'strip-dot active';
    } else {
        ms.textContent = 'STOPPED';
        dot.className = 'strip-dot stopped';
    }
    $('modelName').textContent = d.model_loaded ? d.model_name : 'Not loaded';
    $('lastUpdate').textContent = new Date().toLocaleTimeString();
}

function renderButtons() {
    $('btnStartMonitor').disabled = isMonitoring;
    $('btnStopMonitor').disabled = !isMonitoring;
    $('btnNormal').disabled = !isMonitoring;
    $('btnRansomware').disabled = !isMonitoring;
}

// ── Render: Detection ───────────────────────────────────────────────────────

function renderDetection(d) {
    var panel = $('detectionPanel');
    var label = $('detectionLabel');
    var fill = $('confidenceFill');
    var conf = $('confidenceValue');
    var icon = $('detectionIcon');

    var isRansom = d.label === 'RANSOMWARE';

    label.textContent = isRansom ? 'RANSOMWARE' : 'NORMAL';
    label.className = 'detection-label ' + (isRansom ? 'ransom' : 'normal');
    panel.className = 'card detection-card ' + (isRansom ? 'ransom' : 'normal');

    var pct = Math.round((d.confidence || 0) * 100);
    fill.style.width = pct + '%';
    fill.className = 'confidence-fill' + (isRansom ? ' ransom' : '');
    conf.textContent = pct + '%';

    var cc = d.create_count || 0;
    var rc = d.rename_count || 0;
    var dc = d.delete_count || 0;

    $('createCount').textContent = cc;
    $('renameCount').textContent = rc;
    $('deleteCount').textContent = dc;

    $('createBar').style.width = Math.min(cc * 1.5, 100) + '%';
    $('renameBar').style.width = Math.min(rc * 2, 100) + '%';
    $('deleteBar').style.width = Math.min(dc * 3, 100) + '%';

    if (isRansom && (Date.now() - lastAlertTime > 5000)) {
        lastAlertTime = Date.now();
        flashAlert();
    }
}

// ── Render: Model Table ─────────────────────────────────────────────────────

function renderModelTable(results) {
    var body = $('modelResultsBody');
    if (!results || results.length === 0) {
        body.innerHTML = '<tr><td colspan="8" class="loading-cell">No results. Run training first.</td></tr>';
        return;
    }

    var bestIdx = 0;
    var bestCost = Infinity;
    for (var i = 0; i < results.length; i++) {
        var cost = results[i]['Total Cost'];
        if (cost < bestCost) {
            bestCost = cost;
            bestIdx = i;
        }
    }

    var html = '';
    for (var i = 0; i < results.length; i++) {
        var r = results[i];
        var isBest = i === bestIdx;
        html += '<tr class="' + (isBest ? 'best-row' : '') + '">';
        html += '<td>' + r.Model + (isBest ? '<span class="best-badge">BEST</span>' : '') + '</td>';
        html += '<td>' + (r.Accuracy * 100).toFixed(2) + '%</td>';
        html += '<td>' + (r.Precision * 100).toFixed(2) + '%</td>';
        html += '<td>' + (r.Recall * 100).toFixed(2) + '%</td>';
        html += '<td>' + (r['F1 Score'] * 100).toFixed(2) + '%</td>';
        html += '<td>' + (r['ROC AUC'] !== undefined ? r['ROC AUC'].toFixed(4) : '--') + '</td>';
        html += '<td>' + r['Total Cost'] + '</td>';
        html += '<td>' + r['Avg Latency (ms)'].toFixed(2) + ' ms</td>';
        html += '</tr>';
    }
    body.innerHTML = html;
}

// ── Render: Confusion Matrices ──────────────────────────────────────────────

function renderConfusionMatrices(results) {
    var grid = $('confusionMatrixGrid');
    if (!results || results.length === 0) {
        grid.innerHTML = '<div class="empty-state">Train models to view confusion matrices.</div>';
        return;
    }

    var html = '';
    for (var i = 0; i < results.length; i++) {
        var r = results[i];
        var cm = r['Confusion Matrix'];
        if (!cm || cm.length < 2) continue;
        var tn = cm[0][0], fp = cm[0][1], fn = cm[1][0], tp = cm[1][1];

        html += '<div class="cm-card">';
        html += '<h3>' + r.Model + '</h3>';
        html += '<table class="cm-table">';
        html += '<tr><th></th><th>Pred Normal</th><th>Pred Ransom</th></tr>';
        html += '<tr><th>Act Normal</th><td class="cm-tn">' + tn + '</td><td class="cm-fp">' + fp + '</td></tr>';
        html += '<tr><th>Act Ransom</th><td class="cm-fn">' + fn + '</td><td class="cm-tp">' + tp + '</td></tr>';
        html += '</table>';
        html += '</div>';
    }
    grid.innerHTML = html;
}

// ── Render: Cost Bars ───────────────────────────────────────────────────────

function renderCostBars(results) {
    var container = $('costBars');
    if (!results || results.length === 0) {
        container.innerHTML = '';
        return;
    }

    var maxCost = 0;
    for (var i = 0; i < results.length; i++) {
        if (results[i]['Total Cost'] > maxCost) maxCost = results[i]['Total Cost'];
    }
    if (maxCost === 0) maxCost = 1;

    var bestIdx = 0;
    var bestCost = Infinity;
    for (var i = 0; i < results.length; i++) {
        if (results[i]['Total Cost'] < bestCost) {
            bestCost = results[i]['Total Cost'];
            bestIdx = i;
        }
    }

    var html = '';
    for (var i = 0; i < results.length; i++) {
        var r = results[i];
        var pct = Math.round((r['Total Cost'] / maxCost) * 100);
        var isBest = i === bestIdx;
        html += '<div class="cost-row">';
        html += '<span class="cost-name">' + r.Model + '</span>';
        html += '<div class="cost-bar-track">';
        html += '<div class="cost-bar-fill ' + (isBest ? 'best' : 'normal') + '" style="width:' + pct + '%">' + r['Total Cost'] + '</div>';
        html += '</div>';
        html += '<span class="cost-val">' + r['Total Cost'] + '</span>';
        html += '</div>';
    }
    container.innerHTML = html;
}

// ── Render: History ─────────────────────────────────────────────────────────

function renderHistory(rows) {
    var c = $('historyContainer');
    if (!rows || rows.length === 0) {
        c.innerHTML = '<div class="empty-state">No detections yet. Start monitoring to begin.</div>';
        return;
    }

    var html = '';
    for (var i = 0; i < rows.length; i++) {
        var r = rows[i];
        var isRansom = r.label === 'RANSOMWARE';
        var t = r.timestamp ? new Date(r.timestamp).toLocaleTimeString() : '--';
        html += '<div class="hist-item">';
        html += '<span class="hist-badge ' + (isRansom ? 'ransom' : 'normal') + '">' + (isRansom ? 'ALERT' : 'OK') + '</span>';
        html += '<span class="hist-metrics">';
        html += '<span>C:' + r.create_count + '</span>';
        html += '<span>R:' + r.rename_count + '</span>';
        html += '<span>D:' + r.delete_count + '</span>';
        html += '</span>';
        html += '<span class="hist-time">' + t + '</span>';
        html += '</div>';
    }
    c.innerHTML = html;
}

// ── Actions ─────────────────────────────────────────────────────────────────

function startMonitoring() {
    fetch(API + '/api/start-monitoring', { method: 'POST' })
        .then(function(r) { return r.json(); })
        .then(function() { fetchStatus(); })
        .catch(function(e) { console.error('Start failed:', e); });
}

function stopMonitoring() {
    fetch(API + '/api/stop-monitoring', { method: 'POST' })
        .then(function(r) { return r.json(); })
        .then(function() {
            isMonitoring = false;
            fetchStatus();
            resetDetection();
        })
        .catch(function(e) { console.error('Stop failed:', e); });
}

function simulateNormal() {
    fetch(API + '/api/simulate/normal', { method: 'POST' })
        .then(function(r) { return r.json(); })
        .catch(function(e) { console.error('Sim failed:', e); });
}

function simulateRansomware() {
    fetch(API + '/api/simulate/ransomware', { method: 'POST' })
        .then(function(r) { return r.json(); })
        .catch(function(e) { console.error('Sim failed:', e); });
}

function resetDetection() {
    $('detectionLabel').textContent = '--';
    $('detectionLabel').className = 'detection-label';
    $('detectionPanel').className = 'card detection-card';
    $('confidenceFill').style.width = '0%';
    $('confidenceValue').textContent = '0%';
    $('createCount').textContent = '0';
    $('renameCount').textContent = '0';
    $('deleteCount').textContent = '0';
    $('createBar').style.width = '0%';
    $('renameBar').style.width = '0%';
    $('deleteBar').style.width = '0%';
}

function flashAlert() {
    var el = $('alertOverlay');
    el.style.display = 'block';
    setTimeout(function() { el.style.display = 'none'; }, 2000);
}
