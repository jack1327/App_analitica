// Variables globales
let modelData = null;
let modelParams = null;
let carouselIndex = 0;

// Mapeo de clases a enfermedades
const classLabels = {
    1: 'Dengue',
    2: 'Malaria',
    3: 'Leptospirosis'
};

// Mapeo de clases a imágenes
const classImages = {
    1: 'images/dengue.jpg',
    2: 'images/malaria.jpg',
    3: 'images/leptospirosis.jpg'
};

// Lista de todas las características en el orden correcto
const allFeatures = [
    'male', 'female', 'age', 'urban_origin', 'rural_origin', 'homemaker', 'student',
    'professional', 'merchant', 'agriculture_livestock', 'various_jobs', 'unemployed',
    'hospitalization_days', 'body_temperature', 'fever', 'headache', 'dizziness',
    'loss_of_appetite', 'weakness', 'myalgias', 'arthralgias', 'eye_pain',
    'hemorrhages', 'vomiting', 'abdominal_pain', 'chills', 'hemoptysis', 'edema',
    'jaundice', 'bruises', 'petechiae', 'rash', 'diarrhea', 'respiratory_difficulty',
    'itching', 'hematocrit', 'hemoglobin', 'red_blood_cells', 'white_blood_cells',
    'neutrophils', 'eosinophils', 'basophils', 'monocytes', 'lymphocytes',
    'platelets', 'AST (SGOT)', 'ALT (SGPT)', 'ALP (alkaline_phosphatase)',
    'total_bilirubin', 'direct_bilirubin', 'indirect_bilirubin', 'total_proteins',
    'albumin', 'creatinine', 'urea'
];

// Valores por defecto
const defaultValues = {
    'rural_origin': 0, 'agriculture_livestock': 0, 'various_jobs': 0,
    'unemployed': 0, 'hospitalization_days': 5, 'body_temperature': 37.5,
    'dizziness': 0, 'loss_of_appetite': 0, 'weakness': 0, 'myalgias': 0,
    'arthralgias': 0, 'eye_pain': 0, 'hemorrhages': 0, 'abdominal_pain': 0,
    'chills': 0, 'hemoptysis': 0, 'edema': 0, 'bruises': 0, 'petechiae': 0,
    'rash': 0, 'diarrhea': 0, 'respiratory_difficulty': 0, 'itching': 0,
    'female': 1, 'red_blood_cells': 5000000, 'white_blood_cells': 7000, 'neutrophils': 60,
    'eosinophils': 2, 'basophils': 0.5, 'monocytes': 5, 'lymphocytes': 30,
    'ALP (alkaline_phosphatase)': 100, 'total_bilirubin': 1.0,
    'direct_bilirubin': 0.3, 'indirect_bilirubin': 0.7, 'total_proteins': 7.0,
    'albumin': 4.0, 'creatinine': 1.0, 'urea': 25
};

// ==================== CARRUSEL ====================
function showCarousel(index) {
    const images = document.querySelectorAll('.carousel-image');
    const dots = document.querySelectorAll('.dot');

    if (index >= images.length) carouselIndex = 0;
    if (index < 0) carouselIndex = images.length - 1;

    images.forEach(img => img.classList.remove('active'));
    dots.forEach(dot => dot.classList.remove('active'));

    images[carouselIndex].classList.add('active');
    dots[carouselIndex].classList.add('active');
}

function nextCarousel() {
    carouselIndex++;
    showCarousel(carouselIndex);
}

function prevCarousel() {
    carouselIndex--;
    showCarousel(carouselIndex);
}

function currentCarousel(index) {
    carouselIndex = index;
    showCarousel(carouselIndex);
}

// Auto-cambiar carrusel cada 5 segundos
setInterval(() => {
    nextCarousel();
}, 5000);

// ==================== CARGAR DATOS ====================
async function cargarDatos() {
    try {
        console.log('📡 Cargando datos del modelo...');

        const response1 = await fetch('webapp_data.json');
        if (!response1.ok) throw new Error(`HTTP ${response1.status}`);
        modelData = await response1.json();
        console.log('✅ webapp_data.json cargado');

        const response2 = await fetch('model_parameters.json');
        if (!response2.ok) throw new Error(`HTTP ${response2.status}`);
        modelParams = await response2.json();
        console.log('✅ model_parameters.json cargado');

        mostrarMetricas();
        showCarousel(0);
        console.log('✅ Sistema listo para predicciones');

    } catch (error) {
        console.error('❌ Error:', error);
        alert('❌ Error al cargar modelos.\n\nSoluciones:\n1. python -m http.server 8000\n2. Abra http://localhost:8000\n3. Verifique los archivos JSON');
    }
}

// ==================== TABS ====================
function showTab(tabName) {
    const panels = document.querySelectorAll('.tab-panel');
    const buttons = document.querySelectorAll('.tab-btn');

    panels.forEach(p => p.classList.remove('active'));
    buttons.forEach(b => b.classList.remove('active'));

    document.getElementById(tabName).classList.add('active');
    event.target.closest('.tab-btn').classList.add('active');
}

// ==================== FORMULARIO ====================
function obtenerValoresFormulario() {
    const valores = [];

    allFeatures.forEach(feature => {
        let elemento = document.getElementById(feature);

        // Si es male/female, obtener del radio button
        if (feature === 'male') {
            elemento = document.getElementById('male');
        }
        if (feature === 'female') {
            const maleValue = parseFloat(document.getElementById('male')?.value || 0);
            valores.push(1 - maleValue);
            return;
        }

        let valor;
        if (elemento) {
            valor = parseFloat(elemento.value);
        } else {
            valor = defaultValues[feature] || 0;
        }

        valores.push(valor);
    });

    return valores;
}

// ==================== FUNCIONES MATEMÁTICAS ====================
function softmax(scores) {
    const maxScore = Math.max(...scores);
    const expScores = scores.map(s => Math.exp(s - maxScore));
    const sumExp = expScores.reduce((a, b) => a + b, 0);
    return expScores.map(s => s / sumExp);
}

function activation(x, funcType) {
    if (funcType === 'relu') {
        return Math.max(0, x);
    } else if (funcType === 'tanh') {
        return Math.tanh(x);
    }
    return x;
}

// ==================== PREDICCIÓN: REGRESIÓN LOGÍSTICA ====================
function predecirLogisticRegression(valores) {
    const coefs = modelParams.logistic_regression.coefficients;
    const intercepts = modelParams.logistic_regression.intercept;
    const classes = modelParams.logistic_regression.classes;

    const scores = coefs.map((coef, idx) => {
        let score = intercepts[idx];
        for (let i = 0; i < valores.length; i++) {
            score += coef[i] * valores[i];
        }
        return score;
    });

    const probabilities = softmax(scores);
    const maxIdx = probabilities.indexOf(Math.max(...probabilities));

    return {
        class: classes[maxIdx],
        probabilities: probabilities,
        classes: classes
    };
}

// ==================== PREDICCIÓN: RED NEURONAL ====================
function predecirNeuralNetwork(valores) {
    const mean = modelParams.neural_network.scaler.mean;
    const scale = modelParams.neural_network.scaler.scale;
    const scaledValues = valores.map((v, i) => (v - mean[i]) / scale[i]);

    let activation_func = modelParams.neural_network.activation;
    let currentLayer = scaledValues;

    const weights = modelParams.neural_network.weights;
    const biases = modelParams.neural_network.biases;

    // Forward pass capas ocultas
    for (let layer = 0; layer < weights.length - 1; layer++) {
        const nextLayer = [];
        for (let j = 0; j < weights[layer][0].length; j++) {
            let sum = biases[layer][j];
            for (let i = 0; i < currentLayer.length; i++) {
                sum += currentLayer[i] * weights[layer][i][j];
            }
            nextLayer.push(activation(sum, activation_func));
        }
        currentLayer = nextLayer;
    }

    // Capa de salida
    const outputLayer = [];
    const lastLayerIdx = weights.length - 1;
    for (let j = 0; j < weights[lastLayerIdx][0].length; j++) {
        let sum = biases[lastLayerIdx][j];
        for (let i = 0; i < currentLayer.length; i++) {
            sum += currentLayer[i] * weights[lastLayerIdx][i][j];
        }
        outputLayer.push(sum);
    }

    const probabilities = softmax(outputLayer);
    const classes = modelParams.neural_network.classes;
    const maxIdx = probabilities.indexOf(Math.max(...probabilities));

    return {
        class: classes[maxIdx],
        probabilities: probabilities,
        classes: classes
    };
}

function validarFormulario() {
    let esValido = true;
    const errores = [];

    // Validar edad (0-120)
    const ageInput = document.getElementById('age');
    const ageError = document.getElementById('age-error');
    const age = parseFloat(ageInput.value);

    if (isNaN(age) || age < 0 || age > 120) {
        esValido = false;
        ageError.style.display = 'block';
        ageInput.style.borderColor = '#ef4444';
        errores.push('Edad debe estar entre 0 y 120 años');
    } else {
        ageError.style.display = 'none';
        ageInput.style.borderColor = '';
    }

    const tempInput = document.getElementById('body_temperature');
    const tempError = document.getElementById('temperature-error');
    const temperature = parseFloat(tempInput.value);
    if (isNaN(temperature) || temperature < 20 || temperature > 50) {
        esValido = false;
        tempError.style.display = 'block';
        tempInput.style.borderColor = '#ef4444';
        errores.push('La temperatura corporal debe estar entre 20 y 50 grados Celsius');
    } else {
        tempError.style.display = 'none';
        tempInput.style.borderColor = '';
    }

    const hospInput = document.getElementById('hospitalization_days');
    const hospError = document.getElementById('hospitalization-error');
    const hospitalizationDays = parseInt(hospInput.value);
    if (isNaN(hospitalizationDays) || hospitalizationDays < 0) {
        esValido = false;
        hospError.style.display = 'block';
        hospInput.style.borderColor = '#ef4444';
        errores.push('Los días de hospitalización deben ser mayores o iguales a 0');
    } else {
        hospError.style.display = 'none';
        hospInput.style.borderColor = '';
    }

    // Validar porcentajes (0-100)
    const porcentajes = [
        { id: 'hematocrit', nombre: 'Hematocrito' },
        { id: 'neutrophils', nombre: 'Neutrófilos' },
        { id: 'eosinophils', nombre: 'Eosinófilos' },
        { id: 'basophils', nombre: 'Basófilos' },
        { id: 'monocytes', nombre: 'Monocitos' },
        { id: 'lymphocytes', nombre: 'Linfocitos' }
    ];

    porcentajes.forEach(campo => {
        const input = document.getElementById(campo.id);
        const error = document.getElementById(`${campo.id}-error`);
        const valor = parseFloat(input.value);

        if (isNaN(valor) || valor < 0 || valor > 100) {
            esValido = false;
            if (error) {
                error.style.display = 'block';
            }
            input.style.borderColor = '#ef4444';
            errores.push(`${campo.nombre} debe estar entre 0 y 100%`);
        } else {
            if (error) {
                error.style.display = 'none';
            }
            input.style.borderColor = '';
        }
    });

    // Mostrar alerta con todos los errores
    if (!esValido) {
        alert('❌ Por favor corrige los siguientes errores:\n\n' + errores.join('\n'));
    }

    return esValido;
}

// ==================== REALIZAR PREDICCIÓN ====================
function realizarPrediccion() {

    if (!validarFormulario()) {
        return; // Detener si hay errores
    }

    if (!modelParams || !modelData) {
        alert('⏳ Los modelos aún se están cargando...');
        return;
    }

    // Obtener modelo seleccionado
    const modelType = document.querySelector('input[name="model"]:checked').value;
    const valores = obtenerValoresFormulario();

    console.log('📊 Valores del formulario:', valores);
    console.log('📏 Cantidad de features:', valores.length);
    console.log('🔢 Primeros 10 valores:', valores.slice(0, 10));

    let resultado, modelName;

    if (modelType === 'logistic') {
        resultado = predecirLogisticRegression(valores);
        modelName = 'Regresión Logística';
    } else {
        resultado = predecirNeuralNetwork(valores);
        modelName = 'Red Neuronal';
    }

    // Mostrar resultado
    const resultElement = document.getElementById('resultadoPrediccion');
    resultElement.classList.remove('hidden');

    document.getElementById('modeloUsado').textContent = modelName;
    document.getElementById('diagnosticoPredicho').textContent = classLabels[resultado.class];
    document.getElementById('enfermedadImagen').src = classImages[resultado.class];

    // Probabilidades animadas
    let probHtml = '';
    resultado.classes.forEach((cls, idx) => {
        const prob = (resultado.probabilities[idx] * 100).toFixed(1);
        probHtml += `
            <div class="probability-bar">
                <div class="probability-label">
                    <span style="color: #a5f3fc">${classLabels[cls]}</span>
                    <span style="color: #a5f3fc">${prob}%</span>
                </div>
                <div style="background: rgba(255, 255, 255, 0.1); border-radius: 10px; overflow: hidden;">
                    <div class="probability-fill" style="width: ${prob}%; animation-delay: ${idx * 0.2}s;">
                        ${prob}%
                    </div>
                </div>
            </div>
        `;
    });

    document.getElementById('probabilidades').innerHTML = probHtml;
    resultElement.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ==================== MOSTRAR MÉTRICAS ====================
function mostrarMetricas() {
    if (!modelData) return;

    // Regresión Logística
    document.getElementById('lr-accuracy').textContent = (modelData.logistic_regression.accuracy * 100).toFixed(2) + '%';
    document.getElementById('lr-precision').textContent = (modelData.logistic_regression.precision * 100).toFixed(2) + '%';
    document.getElementById('lr-recall').textContent = (modelData.logistic_regression.recall * 100).toFixed(2) + '%';
    document.getElementById('lr-f1').textContent = (modelData.logistic_regression.f1_score * 100).toFixed(2) + '%';

    crearMatrizConfusion('lr-confusion-matrix', modelData.logistic_regression.confusion_matrix, modelData.classes);

    // Red Neuronal
    document.getElementById('nn-accuracy').textContent = (modelData.neural_network.accuracy * 100).toFixed(2) + '%';
    document.getElementById('nn-precision').textContent = (modelData.neural_network.precision * 100).toFixed(2) + '%';
    document.getElementById('nn-recall').textContent = (modelData.neural_network.recall * 100).toFixed(2) + '%';
    document.getElementById('nn-f1').textContent = (modelData.neural_network.f1_score * 100).toFixed(2) + '%';

    crearMatrizConfusion('nn-confusion-matrix', modelData.neural_network.confusion_matrix, modelData.classes);

    // Parámetros
    const params = modelData.neural_network.best_params;
    document.getElementById('nn-best-params').innerHTML = `
        <p><strong>Activation:</strong> ${params.activation}</p>
        <p><strong>Alpha:</strong> ${params.alpha}</p>
        <p><strong>Hidden Layers:</strong> ${params.hidden_layer_sizes}</p>
        <p><strong>Solver:</strong> ${params.solver}</p>
    `;

    crearGraficoComparacion();
}

// ==================== MATRIZ DE CONFUSIÓN ====================
function crearMatrizConfusion(elementId, matriz, classes) {
    let html = '<table><thead><tr><th></th>';

    classes.forEach(cls => {
        html += `<th>${classLabels[cls]}</th>`;
    });
    html += '</tr></thead><tbody>';

    matriz.forEach((fila, i) => {
        html += `<tr><th>${classLabels[classes[i]]}</th>`;
        fila.forEach(valor => {
            html += `<td>${valor}</td>`;
        });
        html += '</tr>';
    });

    html += '</tbody></table>';
    document.getElementById(elementId).innerHTML = html;
}

function balancearDataset(data) {
    if (!data || data.length === 0) return data;
    
    // Contar registros por clase
    const porClase = {};
    data.forEach(row => {
        const diagnosis = parseInt(row['diagnosis']);
        if (!porClase[diagnosis]) {
            porClase[diagnosis] = [];
        }
        porClase[diagnosis].push(row);
    });
    
    console.log('📊 Distribución ANTES del balanceo:');
    Object.keys(porClase).forEach(clase => {
        const diagLabel = classLabels[clase] || `Clase ${clase}`;
        console.log(`  ${diagLabel}: ${porClase[clase].length} registros`);
    });
    
    // Encontrar la clase con MÁS registros (ahora es máxima, no mínima)
    const cantidadMaxima = Math.max(...Object.values(porClase).map(arr => arr.length));
    
    console.log(`\n📈 Cantidad máxima encontrada: ${cantidadMaxima} registros`);
    console.log(`✅ Balanceando todas las clases a ${cantidadMaxima} registros...\n`);
    
    // Balancear: replicar registros hasta igualar la clase mayoritaria
    const dataBalanceada = [];
    
    Object.entries(porClase).forEach(([clase, registros]) => {
        const diagLabel = classLabels[clase] || `Clase ${clase}`;
        const registrosFaltantes = cantidadMaxima - registros.length;
        
        // Agregar todos los registros originales
        dataBalanceada.push(...registros);
        
        // Si falta replicar, hacerlo aleatoriamente
        if (registrosFaltantes > 0) {
            console.log(`  ${diagLabel}: Replicando ${registrosFaltantes} registros`);
            
            for (let i = 0; i < registrosFaltantes; i++) {
                // Elegir un registro aleatorio de esta clase y replicarlo
                const registroAleatorio = registros[Math.floor(Math.random() * registros.length)];
                // Hacer una copia profunda del registro
                const copiaRegistro = JSON.parse(JSON.stringify(registroAleatorio));
                dataBalanceada.push(copiaRegistro);
            }
        } else {
            console.log(`  ${diagLabel}: Ya tiene ${registros.length} registros (máximo)`);
        }
    });
    
    // Mezclar aleatoriamente
    for (let i = dataBalanceada.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [dataBalanceada[i], dataBalanceada[j]] = [dataBalanceada[j], dataBalanceada[i]];
    }
    
    console.log('\n📊 Distribución DESPUÉS del balanceo:');
    const porClaseNuevo = {};
    dataBalanceada.forEach(row => {
        const diagnosis = parseInt(row['diagnosis']);
        porClaseNuevo[diagnosis] = (porClaseNuevo[diagnosis] || 0) + 1;
    });
    Object.keys(porClaseNuevo).forEach(clase => {
        const diagLabel = classLabels[clase] || `Clase ${clase}`;
        console.log(`  ${diagLabel}: ${porClaseNuevo[clase]} registros`);
    });
    
    console.log(`\n✅ Dataset balanceado por Over-sampling: ${dataBalanceada.length} registros totales\n`);
    
    return dataBalanceada;
}

// ==================== GRÁFICO DE COMPARACIÓN ====================
function crearGraficoComparacion() {
    const canvas = document.getElementById('comparisonChart');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    // Ajustar tamaño del canvas según el número de métricas
    const metricCount = 4;
    const barWidth = 35;
    const spacing = 60;
    const startX = 100;
    const chartWidth = startX + (barWidth * 2 + spacing) * metricCount + 50;

    canvas.width = Math.max(chartWidth, 900);
    canvas.height = 420;

    const lr = modelData.logistic_regression;
    const nn = modelData.neural_network;

    const metrics = [
        { name: 'Exactitud', lr: lr.accuracy, nn: nn.accuracy },
        { name: 'Precisión', lr: lr.precision, nn: nn.precision },
        { name: 'Recall', lr: lr.recall, nn: nn.recall },
        { name: 'F1-Score', lr: lr.f1_score, nn: nn.f1_score }
    ];

    const maxHeight = 280;
    const bottomPadding = 60;

    // Limpiar canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Dibujar fondo
    ctx.fillStyle = 'rgba(30, 30, 30, 0.3)';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Dibujar métricas
    metrics.forEach((metric, i) => {
        const x = startX + i * (barWidth * 2 + spacing);

        // Barra Regresión Logística
        ctx.fillStyle = '#6366f1';
        const heightLR = metric.lr * maxHeight;
        const yLR = canvas.height - bottomPadding - heightLR;
        ctx.fillRect(x, yLR, barWidth, heightLR);

        // Texto encima de la barra LR
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 13px Inter';
        ctx.textAlign = 'center';
        ctx.fillText((metric.lr * 100).toFixed(1) + '%', x + barWidth / 2, yLR - 8);

        // Barra Red Neuronal
        ctx.fillStyle = '#8b5cf6';
        const heightNN = metric.nn * maxHeight;
        const yNN = canvas.height - bottomPadding - heightNN;
        ctx.fillRect(x + barWidth + 10, yNN, barWidth, heightNN);

        // Texto encima de la barra NN
        ctx.fillStyle = '#ffffff';
        ctx.fillText((metric.nn * 100).toFixed(1) + '%', x + barWidth + 10 + barWidth / 2, yNN - 8);

        // Etiqueta de la métrica
        ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
        ctx.font = 'bold 13px Inter';
        ctx.fillText(metric.name, x + barWidth + 5, canvas.height - 20);
    });

    // Leyenda
    ctx.fillStyle = '#6366f1';
    ctx.fillRect(50, 20, 18, 18);
    ctx.fillStyle = '#ffffff';
    ctx.font = '14px Inter';
    ctx.textAlign = 'left';
    ctx.fillText('Regresión Logística', 75, 32);

    ctx.fillStyle = '#8b5cf6';
    ctx.fillRect(270, 20, 18, 18);
    ctx.fillStyle = '#ffffff';
    ctx.fillText('Red Neuronal', 295, 32);

    console.log('Gráfico de comparación creado con', metricCount, 'métricas');
}

// ==================== PREDICCIONES POR LOTES ====================
let batchData = null;

// Manejar selección de archivo
document.getElementById('batchFileInput')?.addEventListener('change', function (event) {
    const file = event.target.files[0];
    if (!file) return;

    const fileInfo = document.getElementById('fileInfo');
    const btnProcess = document.getElementById('btnProcessBatch');

    fileInfo.textContent = `📄 Archivo seleccionado: ${file.name} (${(file.size / 1024).toFixed(2)} KB)`;
    fileInfo.classList.remove('hidden');

    // Leer archivo
    const reader = new FileReader();
    reader.onload = function (e) {
        const data = e.target.result;

        if (file.name.endsWith('.csv')) {
            batchData = parseCSV(data);
        } else if (file.name.endsWith('.xlsx')) {
            parseXLSX(data);
        }

        if (batchData) {
            btnProcess.style.display = 'block';
            console.log('✅ Archivo cargado:', batchData.length, 'registros');
        }
    };

    if (file.name.endsWith('.csv')) {
        reader.readAsText(file);
    } else {
        reader.readAsArrayBuffer(file);
    }
});

// Parser para CSV
function parseCSV(text) {
    const lines = text.split('\n').filter(line => line.trim());
    if (lines.length < 2) return null;

    const headers = lines[0].split(',').map(h => h.trim());
    const data = [];

    for (let i = 1; i < lines.length; i++) {
        const values = lines[i].split(',');
        const row = {};
        headers.forEach((header, idx) => {
            row[header] = values[idx]?.trim();
        });
        data.push(row);
    }

    return data;
}

// Parser para XLSX (requiere librería SheetJS)
function parseXLSX(data) {
    // Nota: Necesitas incluir SheetJS library
    // <script src="https://cdn.sheetjs.com/xlsx-latest/package/dist/xlsx.full.min.js"></script>

    if (typeof XLSX === 'undefined') {
        alert('⚠️ Para leer archivos Excel, necesitas incluir la librería SheetJS en tu HTML:\n<script src="https://cdn.sheetjs.com/xlsx-latest/package/dist/xlsx.full.min.js"></script>');
        return;
    }

    const workbook = XLSX.read(data, { type: 'array' });
    const firstSheet = workbook.Sheets[workbook.SheetNames[0]];
    batchData = XLSX.utils.sheet_to_json(firstSheet);
    console.log('✅ Excel cargado:', batchData.length, 'registros');
}

// Procesar predicciones por lotes
function processBatchPrediction() {
    if (!batchData || batchData.length === 0) {
        alert('⚠️ No hay datos cargados');
        return;
    }

    if (!modelParams) {
        alert('⚠️ Los modelos aún no están cargados');
        return;
    }

    const startTime = performance.now();
    batchData = balancearDataset(batchData);
    const modelType = document.querySelector('input[name="batch-model"]:checked').value;

    console.log('🚀 Procesando', batchData.length, 'registros con', modelType === 'neural' ? 'Red Neuronal' : 'Regresión Logística');

    const predictions = [];
    const realLabels = [];

    // Procesar cada registro
    batchData.forEach((row, idx) => {
        try {
            // Extraer valores en el orden correcto
            const valores = allFeatures.map(feature => {
                const value = parseFloat(row[feature]);
                if (isNaN(value)) {
                    return defaultValues[feature] || 0;
                }
                return value;
            });

            // Predecir
            let resultado;
            if (modelType === 'logistic') {
                resultado = predecirLogisticRegression(valores);
            } else {
                resultado = predecirNeuralNetwork(valores);
            }

            predictions.push(resultado.class);

            // Obtener etiqueta real
            const realLabel = parseInt(row['diagnosis']);
            if (!isNaN(realLabel)) {
                realLabels.push(realLabel);
            } else {
                console.warn('⚠️ Registro sin diagnosis:', idx);
            }

        } catch (error) {
            console.error('❌ Error en registro', idx, ':', error);
        }
    });

    const endTime = performance.now();
    const processingTime = ((endTime - startTime) / 1000).toFixed(2);

    // Calcular métricas
    calculateBatchMetrics(realLabels, predictions, processingTime);
}

// Calcular métricas del batch
function calculateBatchMetrics(realLabels, predictions, processingTime) {
    if (realLabels.length === 0 || predictions.length === 0) {
        alert('❌ No se pudieron procesar las predicciones');
        return;
    }

    // Crear matriz de confusión
    const classes = [1, 2, 3];
    const confusionMatrix = Array(3).fill(0).map(() => Array(3).fill(0));

    let correct = 0;
    realLabels.forEach((real, idx) => {
        const pred = predictions[idx];
        const realIdx = classes.indexOf(real);
        const predIdx = classes.indexOf(pred);

        if (realIdx >= 0 && predIdx >= 0) {
            confusionMatrix[realIdx][predIdx]++;
            if (real === pred) correct++;
        }
    });

    // Calcular métricas
    const accuracy = correct / realLabels.length;

    // Precision, Recall, F1 por clase
    let totalPrecision = 0, totalRecall = 0, totalF1 = 0;

    classes.forEach((cls, i) => {
        const tp = confusionMatrix[i][i];
        const fp = confusionMatrix.reduce((sum, row, j) => sum + (j !== i ? row[i] : 0), 0);
        const fn = confusionMatrix[i].reduce((sum, val, j) => sum + (j !== i ? val : 0), 0);

        const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
        const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
        const f1 = precision + recall > 0 ? 2 * (precision * recall) / (precision + recall) : 0;

        totalPrecision += precision;
        totalRecall += recall;
        totalF1 += f1;
    });

    const avgPrecision = totalPrecision / classes.length;
    const avgRecall = totalRecall / classes.length;
    const avgF1 = totalF1 / classes.length;

    // Mostrar resultados
    displayBatchResults(accuracy, avgPrecision, avgRecall, avgF1, confusionMatrix, realLabels.length, correct, processingTime);
}

// Mostrar resultados del batch
function displayBatchResults(accuracy, precision, recall, f1, confusionMatrix, total, correct, time) {
    const resultsDiv = document.getElementById('batchResults');
    resultsDiv.classList.remove('hidden');

    document.getElementById('batch-accuracy').textContent = (accuracy * 100).toFixed(2) + '%';
    document.getElementById('batch-precision').textContent = (precision * 100).toFixed(2) + '%';
    document.getElementById('batch-recall').textContent = (recall * 100).toFixed(2) + '%';
    document.getElementById('batch-f1').textContent = (f1 * 100).toFixed(2) + '%';

    // Matriz de confusión
    crearMatrizConfusion('batch-confusion-matrix', confusionMatrix, [1, 2, 3]);

    // Detalles
    document.getElementById('batch-total').textContent = total;
    document.getElementById('batch-correct').textContent = correct;
    document.getElementById('batch-incorrect').textContent = total - correct;
    document.getElementById('batch-time').textContent = time + ' segundos';

    // Scroll a resultados
    resultsDiv.scrollIntoView({ behavior: 'smooth', block: 'start' });
}


// ==================== INICIALIZAR ====================
window.addEventListener('load', cargarDatos);