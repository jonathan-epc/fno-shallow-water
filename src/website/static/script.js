// src/website/static/script.js

let availableModels = {};
let availableDatasets = [];
let currentCaseData = null;
let scalarsModifiedFromCase = false;

document.addEventListener('DOMContentLoaded', async () => {
    await fetchAvailableModels();
    await fetchAvailableDatasets();
    updateUIForSelectedModel();
});

async function fetchAvailableModels() {
    try {
        const response = await fetch('/models');
        availableModels = await response.json();
        const selector = document.getElementById('model-selector');
        selector.innerHTML = '';
        for (const key in availableModels) {
            const option = document.createElement('option');
            option.value = key;
            option.textContent = `${key.toUpperCase()}: ${availableModels[key].description}`;
            selector.appendChild(option);
        }
    } catch (error) {
        console.error("Error fetching models:", error);
    }
}

async function fetchAvailableDatasets() {
    try {
        const response = await fetch('/datasets');
        availableDatasets = await response.json();
        const selector = document.getElementById('dataset-selector');
        selector.innerHTML = '';
        availableDatasets.forEach(ds => {
            const option = document.createElement('option');
            option.value = ds.name;
            option.textContent = `${ds.name} (${ds.cases_count} cases)`;
            selector.appendChild(option);
        });

        if (availableDatasets.length > 0) {
            document.getElementById('case-index').max = availableDatasets[0].cases_count - 1;
        }

        selector.onchange = (e) => {
            const ds = availableDatasets.find(d => d.name === e.target.value);
            if (ds) {
                document.getElementById('case-index').max = ds.cases_count - 1;
            }
            updateDatasetWarning();
        };
    } catch (error) {
        console.error("Error fetching datasets:", error);
    }
}

function selectRecommendedDataset(config) {
    const selector = document.getElementById('dataset-selector');
    const recommended = config.recommended_datasets || [];
    for (const name of recommended) {
        const match = availableDatasets.find(d => d.name === name);
        if (match) {
            selector.value = match.name;
            document.getElementById('case-index').max = match.cases_count - 1;
            break;
        }
    }
    updateDatasetWarning();
}

function updateDatasetWarning() {
    const selectedKey = document.getElementById('model-selector').value;
    const config = availableModels[selectedKey];
    const datasetName = document.getElementById('dataset-selector').value;
    const statusEl = document.getElementById('dataset-status');
    if (!config || !statusEl || !datasetName) return;

    const recommended = config.recommended_datasets || [];
    if (recommended.length > 0 && !recommended.includes(datasetName)) {
        statusEl.textContent = `Warning: '${datasetName}' does not match model '${selectedKey.toUpperCase()}' (recommended: ${recommended.join(' or ')}). Normalization stats may not match.`;
        statusEl.className = 'status-note warn';
    } else {
        const statsInfo = config.stats_source ? ` (stats: ${config.stats_source})` : '';
        statusEl.textContent = `Matched dataset '${datasetName}'${statsInfo}. Click "Load Case" to run.`;
        statusEl.className = 'status-note';
    }
}

function updateUIForSelectedModel() {
    const selectedKey = document.getElementById('model-selector').value;
    if (!selectedKey || !availableModels[selectedKey]) return;

    currentCaseData = null;
    scalarsModifiedFromCase = false;
    document.getElementById('field_data_flat').value = '';
    document.getElementById('plot-container').innerHTML = '';
    const inputPlotContainer = document.getElementById('input-plot-container');
    if (inputPlotContainer) inputPlotContainer.innerHTML = '';
    const banner = document.getElementById('validity-banner');
    if (banner) {
        banner.className = 'hidden';
        banner.innerHTML = '';
    }

    const config = availableModels[selectedKey];
    selectRecommendedDataset(config);

    const scalarWrapper = document.getElementById('scalar-inputs-wrapper');
    if (config.input_scalars.length > 0) {
        scalarWrapper.classList.remove('hidden');
        createScalarInputs(config.input_scalars);
    } else {
        scalarWrapper.classList.add('hidden');
    }
}

function createScalarInputs(scalars) {
    const container = document.getElementById('scalar-inputs-container');
    container.innerHTML = '';

    scalars.forEach(scalar => {
        const row = document.createElement('div');
        row.className = 'scalar-input-row';
        row.innerHTML = `
            <label for="slider-${scalar.name}">${scalar.name} [${scalar.min}–${scalar.max}]:</label>
            <input type="range" id="slider-${scalar.name}" name="${scalar.name}" min="${scalar.min}" max="${scalar.max}" step="${scalar.step}" value="${scalar.default}">
            <input type="number" id="number-${scalar.name}" min="${scalar.min}" max="${scalar.max}" step="${scalar.step}" value="${scalar.default}">
        `;
        container.appendChild(row);

        const slider = row.querySelector(`#slider-${scalar.name}`);
        const numberInput = row.querySelector(`#number-${scalar.name}`);

        const syncCoupledDimensionless = (val) => {
            // Physically Vr == Ar in the non-dimensional formulation
            if (scalar.name === 'Ar' || scalar.name === 'Vr') {
                const peer = scalar.name === 'Ar' ? 'Vr' : 'Ar';
                const peerSlider = document.getElementById(`slider-${peer}`);
                const peerNum = document.getElementById(`number-${peer}`);
                if (peerSlider && peerNum) {
                    peerSlider.value = val;
                    peerNum.value = val;
                }
            }
        };

        const triggerUpdate = () => {
            scalarsModifiedFromCase = true;
            if (window.debounceTimer) clearTimeout(window.debounceTimer);
            window.debounceTimer = setTimeout(() => sendPredictionRequest(), 300);
        };

        slider.oninput = () => {
            numberInput.value = slider.value;
            syncCoupledDimensionless(slider.value);
            triggerUpdate();
        };
        numberInput.oninput = () => {
            slider.value = numberInput.value;
            syncCoupledDimensionless(numberInput.value);
            triggerUpdate();
        };
    });
}

async function loadCaseData() {
    const datasetName = document.getElementById('dataset-selector').value;
    const caseIndex = document.getElementById('case-index').value;
    const selectedKey = document.getElementById('model-selector').value;
    const config = availableModels[selectedKey];

    if (!datasetName || !config) return;

    try {
        const response = await fetch(`/dataset/${datasetName}/case/${caseIndex}`);
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'API request failed.');

        currentCaseData = data;
        scalarsModifiedFromCase = false;

        // Populate scalars without clamping away true case values
        config.input_scalars.forEach(scalar => {
            const slider = document.getElementById(`slider-${scalar.name}`);
            const numInput = document.getElementById(`number-${scalar.name}`);
            if (slider && numInput && data.scalars[scalar.name] !== undefined) {
                const val = data.scalars[scalar.name];
                if (val < parseFloat(slider.min)) {
                    slider.min = val;
                    numInput.min = val;
                }
                if (val > parseFloat(slider.max)) {
                    slider.max = val;
                    numInput.max = val;
                }
                slider.value = val;
                numInput.value = val;
            }
        });

        // Populate hidden field buffer
        const dims = config.grid_dims || { height: 11, width: 401 };
        const expectedPerField = dims.height * dims.width;
        let allFields = [];
        for (const fieldName of config.input_fields) {
            if (data.fields[fieldName]) {
                if (data.fields[fieldName].length !== expectedPerField) {
                    throw new Error(
                        `Grid size mismatch for '${fieldName}': dataset has ${data.fields[fieldName].length} points, model expects ${expectedPerField} (${dims.height}x${dims.width}).`
                    );
                }
                allFields = allFields.concat(data.fields[fieldName]);
            } else {
                throw new Error(`Required input field '${fieldName}' not found in dataset '${datasetName}'.`);
            }
        }

        document.getElementById('field_data_flat').value = allFields.join(',');

        const statusEl = document.getElementById('dataset-status');
        if (statusEl && !statusEl.classList.contains('warn')) {
            statusEl.textContent = `Loaded case #${caseIndex} (${data.case_key}) from ${datasetName} (${dims.height}×${dims.width}).`;
        }

        plotInputs();
        await sendPredictionRequest();
    } catch (error) {
        alert(`Error loading case: ${error.message}`);
        console.error('Failed to load case data:', error);
    }
}

async function sendPredictionRequest() {
    const selectedKey = document.getElementById('model-selector').value;
    const config = availableModels[selectedKey];
    const loadingIndicator = document.getElementById('loading');

    const fieldInput = document.getElementById('field_data_flat').value;
    if (config.input_fields.length > 0 && !fieldInput) {
        alert("Please load a case from the dataset first to provide the required field data.");
        return;
    }

    loadingIndicator.classList.remove('hidden');
    plotInputs();

    try {
        const scalar_features = config.input_scalars.map(scalar => {
            return parseFloat(document.getElementById(`number-${scalar.name}`).value);
        });

        const field_data_flat = config.input_fields.length > 0 ? fieldInput.split(',').map(Number) : [];

        const response = await fetch(`/predict/${selectedKey}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ scalar_features, field_data_flat }),
        });

        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'API request failed.');

        const summaryData = { ...data };
        delete summaryData.field_predictions_flat;
        console.log("API Response Summary:", summaryData);

        renderValidityBanner(data.validity);
        plotResults(data, config);
    } catch (error) {
        alert(`Error: ${error.message}`);
        console.error('Prediction failed:', error);
    } finally {
        loadingIndicator.classList.add('hidden');
    }
}

function renderValidityBanner(validity) {
    const banner = document.getElementById('validity-banner');
    if (!banner || !validity) return;

    if (validity.fallback_recommended) {
        const reasonsHtml = (validity.fallback_reasons || []).map(r => `<li>${r}</li>`).join('');
        banner.className = 'fallback';
        banner.innerHTML = `<strong>Surrogate Fallback Recommended (run TELEMAC-2D):</strong><ul>${reasonsHtml}</ul>`;
    } else {
        let mbInfo = '';
        if (validity.mass_balance) {
            const cv = (validity.mass_balance.discharge_cv * 100).toFixed(2);
            const rms = validity.mass_balance.continuity_residual_rms.toExponential(2);
            mbInfo = ` | Discharge CV: ${cv}%, Continuity RMS: ${rms}`;
        }
        banner.className = 'valid';
        banner.innerHTML = `<strong>Within Training Envelope</strong>${mbInfo}`;
    }
}

function formatNum(val) {
    if (val === undefined || val === null || Number.isNaN(val)) return '—';
    const abs = Math.abs(val);
    if (abs !== 0 && (abs < 1e-3 || abs >= 1e4)) return val.toExponential(3);
    return val.toFixed(4);
}

function computeFieldErrors(pred, truth) {
    let absSum = 0;
    let smapeSum = 0;
    const n = pred.length;
    for (let i = 0; i < n; i++) {
        const err = Math.abs(pred[i] - truth[i]);
        absSum += err;
        smapeSum += (2 * err) / (Math.abs(pred[i]) + Math.abs(truth[i]) + 1e-9);
    }
    return { mae: absSum / n, smape: (smapeSum / n) * 100 };
}

function plotResults(data, config) {
    const plotContainer = document.getElementById('plot-container');
    plotContainer.innerHTML = '';

    // 1. Scalar predictions as a clean Predicted vs. Ground Truth table
    if (data.scalar_predictions && data.scalar_predictions.length > 0) {
        const table = document.createElement('table');
        table.className = 'scalar-table';
        const showTruth = currentCaseData && !scalarsModifiedFromCase;

        let rowsHtml = '';
        config.output_scalars.forEach((name, idx) => {
            const pred = data.scalar_predictions[idx];
            const truth = showTruth ? currentCaseData.scalars[name] : undefined;
            const absErr = truth !== undefined ? Math.abs(pred - truth) : undefined;
            const relErr =
                truth !== undefined && Math.abs(truth) > 1e-12
                    ? `${((absErr / Math.abs(truth)) * 100).toFixed(2)}%`
                    : '—';

            rowsHtml += `
                <tr>
                    <td>${name}</td>
                    <td>${formatNum(truth)}</td>
                    <td>${formatNum(pred)}</td>
                    <td>${formatNum(absErr)}</td>
                    <td>${relErr}</td>
                </tr>
            `;
        });

        table.innerHTML = `
            <thead>
                <tr>
                    <th>Scalar</th>
                    <th>TELEMAC-2D Truth</th>
                    <th>FNO Prediction</th>
                    <th>Abs Error</th>
                    <th>Rel Error</th>
                </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
        `;
        plotContainer.appendChild(table);
    }

    // 2. Field predictions (with Ground Truth & Abs Error when available)
    if (data.field_predictions_flat) {
        const shape = data.field_predictions_shape || [1, 11, 401];
        const gridHeight = shape[1];
        const gridWidth = shape[2];
        const hasTruth = currentCaseData && !scalarsModifiedFromCase;

        for (const fieldName in data.field_predictions_flat) {
            const flatPred = data.field_predictions_flat[fieldName];
            const flatTruth = hasTruth ? currentCaseData.fields[fieldName] : null;
            const zPred = unflatten(flatPred, gridHeight, gridWidth);

            if (flatTruth && flatTruth.length === flatPred.length) {
                const zTruth = unflatten(flatTruth, gridHeight, gridWidth);
                const flatErr = flatPred.map((v, i) => Math.abs(v - flatTruth[i]));
                const zErr = unflatten(flatErr, gridHeight, gridWidth);
                const { mae, smape } = computeFieldErrors(flatPred, flatTruth);

                const zMin = Math.min(...flatTruth, ...flatPred);
                const zMax = Math.max(...flatTruth, ...flatPred);

                const groupDiv = document.createElement('div');
                plotContainer.appendChild(groupDiv);

                const traces = [
                    { z: zTruth, type: 'heatmap', colorscale: 'Viridis', zmin: zMin, zmax: zMax, xaxis: 'x1', yaxis: 'y1', colorbar: { len: 0.62, y: 0.68 } },
                    { z: zPred, type: 'heatmap', colorscale: 'Viridis', zmin: zMin, zmax: zMax, xaxis: 'x2', yaxis: 'y2', showscale: false },
                    { z: zErr, type: 'heatmap', colorscale: 'Hot', reversescale: true, xaxis: 'x3', yaxis: 'y3', colorbar: { len: 0.28, y: 0.14 } },
                ];

                const layout = {
                    title: `${fieldName} — MAE: ${formatNum(mae)}, SMAPE: ${smape.toFixed(2)}%`,
                    grid: { rows: 3, columns: 1, pattern: 'independent', roworder: 'top to bottom' },
                    width: plotContainer.clientWidth,
                    height: 520,
                    margin: { t: 50, b: 40, l: 60, r: 80 },
                    yaxis1: { title: 'Truth', autorange: 'reversed' },
                    yaxis2: { title: 'FNO Pred', autorange: 'reversed' },
                    yaxis3: { title: '|Error|', autorange: 'reversed' },
                    xaxis3: { title: 'Channel Length (Grid Points)' },
                };

                Plotly.newPlot(groupDiv, traces, layout);
            } else {
                const minZ = Math.min(...flatPred).toFixed(4);
                const maxZ = Math.max(...flatPred).toFixed(4);
                const plotDiv = document.createElement('div');
                plotContainer.appendChild(plotDiv);

                const layout = {
                    title: `Predicted ${fieldName} (Min: ${minZ}, Max: ${maxZ})`,
                    width: plotContainer.clientWidth,
                    height: 240,
                    xaxis: { title: 'Channel Length (Grid Points)' },
                    yaxis: {
                        title: 'Width',
                        autorange: 'reversed',
                        scaleanchor: 'x',
                        scaleratio: 75 / (gridWidth / gridHeight)
                    }
                };
                Plotly.newPlot(plotDiv, [{ z: zPred, type: 'heatmap', colorscale: 'Viridis' }], layout);
            }
        }
    }
}

function unflatten(arr, rows, cols) {
    const newArr = [];
    for (let r = 0; r < rows; r++) {
        newArr.push(arr.slice(r * cols, (r + 1) * cols));
    }
    return newArr;
}

function plotInputs() {
    const selectedKey = document.getElementById('model-selector').value;
    const config = availableModels[selectedKey];
    const fieldInput = document.getElementById('field_data_flat').value;
    const plotContainer = document.getElementById('input-plot-container');

    if (!plotContainer) return;

    if (!fieldInput || config.input_fields.length === 0) {
        plotContainer.innerHTML = '';
        return;
    }

    const fieldDataFlat = fieldInput.split(',').map(Number);
    const dims = config.grid_dims || { height: 11, width: 401 };
    const gridHeight = dims.height;
    const gridWidth = dims.width;
    const pointsPerField = gridHeight * gridWidth;

    plotContainer.innerHTML = '';

    for (let i = 0; i < config.input_fields.length; i++) {
        const fieldName = config.input_fields[i];
        const fieldSlice = fieldDataFlat.slice(i * pointsPerField, (i + 1) * pointsPerField);
        const zData = unflatten(fieldSlice, gridHeight, gridWidth);

        const plotDiv = document.createElement('div');
        plotContainer.appendChild(plotDiv);

        const layout = {
            title: `Input Field: ${fieldName}`,
            width: plotContainer.clientWidth,
            height: 230,
            xaxis: { title: 'Channel Length (Grid Points)' },
            yaxis: {
                title: 'Width',
                autorange: 'reversed',
                scaleanchor: 'x',
                scaleratio: 75 / (gridWidth / gridHeight)
            }
        };
        Plotly.newPlot(plotDiv, [{ z: zData, type: 'heatmap', colorscale: 'Cividis' }], layout);
    }
}
