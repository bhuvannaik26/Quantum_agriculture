import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import pennylane as qml
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
import os
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")

# ── Constants ──
N_QUBITS_S1 = 4
N_LAYERS_S1 = 2
N_QUBITS_S2 = 4
N_LAYERS_S2 = 2
N_QUBITS_S3 = 6
N_LAYERS_S3 = 2

YIELD_RANGES = {
    "Apple":      (8000,  25000),
    "Blueberry":  (3000,  12000),
    "Cherry":     (5000,  18000),
    "Corn":       (2000,   8000),
    "Grape":      (5000,  20000),
    "Orange":     (8000,  30000),
    "Peach":      (6000,  20000),
    "Pepper":     (3000,  15000),
    "Potato":     (15000, 45000),
    "Raspberry":  (2000,   8000),
    "Soybean":    (2000,   6000),
    "Squash":     (8000,  25000),
    "Strawberry": (3000,  12000),
    "Tomato":     (40000, 100000),
    "Default":    (1000,  10000)
}

THRESHOLDS = {
    "Low":      (0.00, 0.25),
    "Medium":   (0.25, 0.50),
    "High":     (0.50, 0.75),
    "Critical": (0.75, 1.00)
}

# ════════════════════════════════════
# STAGE 1 — Hybrid QCNN
# ════════════════════════════════════
dev_s1 = qml.device("default.qubit", wires=N_QUBITS_S1)

@qml.qnode(dev_s1, interface="torch")
def quantum_circuit_s1(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS_S1))
    qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS_S1))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS_S1)]

class HybridQCNN(nn.Module):
    def __init__(self, n_qubits, n_layers, num_classes):
        super(HybridQCNN, self).__init__()
        self.classical_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Flatten()
        )
        self.fc_compress = nn.Sequential(
            nn.Linear(256 * 8 * 8, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_qubits * 4), nn.Tanh()
        )
        self.scale = nn.Parameter(torch.ones(1) * np.pi)
        weight_shapes = {"weights": (n_layers, n_qubits)}
        self.quantum_layer = qml.qnn.TorchLayer(
            quantum_circuit_s1, weight_shapes
        )
        self.pre_quantum = nn.Linear(n_qubits * 4, n_qubits)
        self.classifier = nn.Sequential(
            nn.Linear(n_qubits, 64), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.classical_cnn(x)
        x = self.fc_compress(x)
        x = torch.tanh(self.pre_quantum(x)) * self.scale
        x = self.quantum_layer(x)
        x = self.classifier(x)
        return x

def run_stage1(image_path):
    print("   Loading Stage 1 model...")
    checkpoint  = torch.load(
        os.path.join(MODELS_DIR, "stage1_qcnn.pth"),
        map_location="cpu"
    )
    class_names = checkpoint["class_names"]
    model       = HybridQCNN(
        n_qubits    = checkpoint["n_qubits"],
        n_layers    = checkpoint["n_layers"],
        num_classes = checkpoint["num_classes"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs   = model(tensor)
        probs     = torch.softmax(outputs, dim=1)
        conf, idx = torch.max(probs, 1)

    disease_name = class_names[idx.item()]
    confidence   = conf.item()
    is_healthy   = "healthy" in disease_name.lower()
    severity     = round(
        1.0 - confidence if is_healthy else confidence, 4
    )

    return {
        "disease":    disease_name,
        "confidence": round(confidence, 4),
        "is_healthy": is_healthy,
        "severity":   severity,
        "crop":       disease_name.split("___")[0].replace("_", " ")
    }

# ════════════════════════════════════
# STAGE 2 — QAOA Risk Optimizer
# ════════════════════════════════════
dev_s2 = qml.device("default.qubit", wires=N_QUBITS_S2)

@qml.qnode(dev_s2)
def qaoa_circuit(gammas, betas, risk_factors):
    for i in range(N_QUBITS_S2):
        qml.Hadamard(wires=i)
    for layer in range(N_LAYERS_S2):
        for i, factor in enumerate(risk_factors):
            qml.RZ(2 * gammas[layer] * float(factor), wires=i)
        for i in range(N_QUBITS_S2 - 1):
            qml.CNOT(wires=[i, i + 1])
            qml.RZ(
                2 * gammas[layer] *
                float(risk_factors[i] * risk_factors[i + 1]),
                wires=i + 1
            )
            qml.CNOT(wires=[i, i + 1])
        for i in range(N_QUBITS_S2):
            qml.RX(2 * betas[layer], wires=i)
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS_S2)]

def compute_soil_risk(soil_row):
    ph       = float(soil_row.get("phh2o",   6.5))
    nitrogen = float(soil_row.get("nitrogen", 1.5))
    soc      = float(soil_row.get("soc",      8.0))
    moisture = float(soil_row.get("moisture", 30.0))
    ph_s     = 1.0 - min(abs(ph - 6.5) / 3.5, 1.0)
    n_s      = min(nitrogen / 2.5, 1.0)
    soc_s    = min(soc / 15.0, 1.0)
    m_s      = 1.0 - min(abs(moisture - 32.5) / 32.5, 1.0)
    health   = ph_s*0.3 + n_s*0.3 + soc_s*0.2 + m_s*0.2
    return round(1.0 - health, 4)

def compute_weather_risk(weather_row):
    temp     = float(weather_row.get("temperature", 25.0))
    humidity = float(weather_row.get("humidity",    60.0))
    rainfall = float(weather_row.get("rainfall",     0.0))
    t_r      = min(abs(temp - 25.0) / 25.0, 1.0)
    h_r      = min(max(humidity - 60.0, 0) / 40.0, 1.0)
    r_r      = min(rainfall / 50.0, 1.0)
    return round(t_r*0.3 + h_r*0.4 + r_r*0.3, 4)

def run_stage2(stage1_result, soil, weather):
    print("   Optimizing QAOA...")
    disease_severity = stage1_result["severity"]
    is_healthy       = stage1_result["is_healthy"]
    soil_risk        = compute_soil_risk(soil)
    weather_risk     = compute_weather_risk(weather)
    combined         = (disease_severity + soil_risk + weather_risk) / 3
    risk_factors     = [
        disease_severity, soil_risk, weather_risk, combined
    ]

    # Optimize QAOA
    gammas = np.random.uniform(0, np.pi, N_LAYERS_S2)
    betas  = np.random.uniform(0, np.pi, N_LAYERS_S2)
    opt    = qml.GradientDescentOptimizer(stepsize=0.1)

    def cost_fn(params):
        g   = params[:N_LAYERS_S2]
        b   = params[N_LAYERS_S2:]
        exp = qaoa_circuit(g, b, risk_factors)
        return sum(
            float(e) * float(r)
            for e, r in zip(exp, risk_factors)
        )

    params = np.concatenate([gammas, betas])
    for _ in range(10):
        params, _ = opt.step_and_cost(cost_fn, params)

    gammas_opt   = params[:N_LAYERS_S2]
    betas_opt    = params[N_LAYERS_S2:]
    expectations = qaoa_circuit(gammas_opt, betas_opt, risk_factors)
    weights      = [0.40, 0.30, 0.30, 0.0]
    raw          = sum(
        float(e) * w * float(r)
        for e, w, r in zip(expectations, weights, risk_factors)
    )
    risk_score = round(max(0.0, min(1.0, (raw + 1) / 2)), 4)

    risk_cat = "Low"
    for cat, (lo, hi) in THRESHOLDS.items():
        if lo <= risk_score < hi:
            risk_cat = cat

    # ── Fully dynamic recommendations ──
    recs = []

    # Disease-based
    if is_healthy:
        if risk_cat in ["High", "Critical"]:
            recs.append(
                "🌿 Crop is healthy but environment poses "
                f"{risk_cat} risk — stay alert"
            )
        else:
            recs.append(
                "✅ Crop is healthy — maintain current farming practices"
            )
    else:
        if disease_severity >= 0.75:
            recs.append(
                "🚨 Severe disease detected — immediate treatment required"
            )
        elif disease_severity >= 0.50:
            recs.append(
                "⚠️ Moderate disease — apply targeted fungicide/pesticide"
            )
        else:
            recs.append(
                "💊 Early disease signs — monitor closely and treat soon"
            )

    # Soil-based
    if soil_risk >= 0.70:
        recs.append(
            "🪱 Soil health critical — add organic compost urgently"
        )
        recs.append(
            "💧 Check irrigation — soil nutrients severely depleted"
        )
    elif soil_risk >= 0.50:
        recs.append(
            "🪱 Soil health poor — add compost and check nutrients"
        )
        recs.append(
            "💧 Adjust irrigation schedule for better moisture"
        )
    elif soil_risk >= 0.30:
        recs.append(
            "🪱 Soil health moderate — consider periodic composting"
        )
    else:
        recs.append(
            "🪱 Soil health is good — continue current soil management"
        )

    # Weather-based
    if weather_risk >= 0.70:
        recs.append(
            "🌦️ Severe weather risk — use protective covering for crops"
        )
        recs.append(
            "🌡️ Extreme conditions detected — increase monitoring frequency"
        )
    elif weather_risk >= 0.50:
        recs.append(
            "🌦️ High humidity detected — watch for fungal infections"
        )
    elif weather_risk >= 0.30:
        recs.append(
            "🌤️ Weather slightly unfavorable — monitor conditions daily"
        )
    else:
        recs.append(
            "☀️ Weather conditions are favorable for crop growth"
        )

    # Overall risk-based action
    if risk_cat == "Critical":
        recs.append(
            "🚨 CRITICAL RISK — Contact agricultural expert immediately!"
        )
    elif risk_cat == "High":
        recs.append(
            "📋 High risk detected — take action within 24-48 hours"
        )
    elif risk_cat == "Medium":
        recs.append(
            "📋 Medium risk — schedule a farm inspection this week"
        )
    else:
        recs.append(
            "📋 Low risk — routine monitoring is sufficient"
        )

    return {
        "risk_score":       risk_score,
        "risk_category":    risk_cat,
        "soil_risk":        soil_risk,
        "weather_risk":     weather_risk,
        "disease_severity": disease_severity,
        "recommendations":  recs
    }

# ════════════════════════════════════
# STAGE 3 — VQE Yield Predictor
# ════════════════════════════════════
dev_s3 = qml.device("default.qubit", wires=N_QUBITS_S3)

@qml.qnode(dev_s3, interface="torch")
def vqe_circuit(inputs, weights):
    qml.AngleEmbedding(
        inputs, wires=range(N_QUBITS_S3), rotation="Y"
    )
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS_S3))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS_S3)]

class HybridVQE(nn.Module):
    def __init__(self, n_qubits, n_layers, n_features):
        super(HybridVQE, self).__init__()
        self.pre_net = nn.Sequential(
            nn.Linear(n_features, 16), nn.ReLU(),
            nn.Linear(16, n_qubits), nn.Tanh()
        )
        weight_shape  = qml.StronglyEntanglingLayers.shape(
            n_layers=n_layers, n_wires=n_qubits
        )
        self.vqe_layer = qml.qnn.TorchLayer(
            vqe_circuit, {"weights": weight_shape}
        )
        self.post_net = nn.Sequential(
            nn.Linear(n_qubits, 32), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1), nn.Sigmoid()
        )

    def forward(self, x):
        x = self.pre_net(x)
        x = x * np.pi
        x = self.vqe_layer(x)
        x = self.post_net(x)
        return x

def run_stage3(stage1, stage2, soil, weather):
    print("   Loading Stage 3 model...")
    checkpoint = torch.load(
        os.path.join(MODELS_DIR, "stage3_vqe.pth"),
        map_location="cpu"
    )
    model = HybridVQE(
        n_qubits   = checkpoint["n_qubits"],
        n_layers   = checkpoint["n_layers"],
        n_features = checkpoint["n_features"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    risk        = stage2["risk_score"]
    severity    = stage1["severity"]
    soil_health = 1.0 - stage2["soil_risk"]
    weather_fav = 1.0 - stage2["weather_risk"]
    nitrogen    = min(float(soil.get("nitrogen", 1.5)) / 3.0, 1.0)
    temp        = float(weather.get("temperature", 25.0))
    temp_fav    = 1.0 - min(abs(temp - 25.0) / 25.0, 1.0)

    features = torch.FloatTensor(
        [[risk, severity, soil_health,
          weather_fav, nitrogen, temp_fav]]
    )

    with torch.no_grad():
        yield_score = model(features).item()

    disease_upper = stage1["disease"].upper()
    min_y, max_y  = YIELD_RANGES["Default"]
    for crop, rng in YIELD_RANGES.items():
        if crop.upper() in disease_upper:
            min_y, max_y = rng
            break

    predicted  = min_y + yield_score * (max_y - min_y)
    is_healthy = stage1["is_healthy"]
    risk_cat   = stage2["risk_category"]
    notes      = []

    # ── Fully dynamic yield notes ──
    if is_healthy and risk_cat == "Critical":
        predicted *= 1.10
        notes.append(
            "⚠️ Healthy crop but Critical environment risk detected"
        )
        notes.append(
            "🌿 Yield boosted 10% — no disease found in leaf scan"
        )
        notes.append(
            "💧 Fix soil/weather conditions urgently to protect yield"
        )

    elif is_healthy and risk_cat == "High":
        predicted *= 1.10
        notes.append(
            f"⚠️ Healthy crop but High environment risk detected"
        )
        notes.append(
            "🌿 Yield boosted 10% — no disease detected in scan"
        )
        notes.append(
            "💧 Address soil/weather to maximize yield potential"
        )

    elif is_healthy and risk_cat == "Medium":
        predicted *= 1.05
        notes.append(
            "🌿 Healthy crop with moderate environmental risk"
        )
        notes.append(
            "📈 Yield boosted 5% — improve conditions for better results"
        )

    elif is_healthy and risk_cat == "Low":
        predicted *= 1.15
        notes.append(
            "✅ Excellent! Healthy crop with optimal growing conditions"
        )
        notes.append(
            "📈 Yield boosted 15% — all factors are in your favor!"
        )

    elif not is_healthy and risk_cat == "Critical":
        penalty    = 1.0 - (severity * 0.40)
        predicted *= penalty
        notes.append(
            f"🚨 Critical: Disease severity at "
            f"{round(severity*100)}% with Critical environmental risk"
        )
        notes.append(
            f"📉 Yield reduced by {round((1-penalty)*100, 1)}% "
            f"due to combined disease and environmental stress"
        )
        notes.append(
            "💊 Immediate treatment can recover up to 30% of lost yield"
        )

    elif not is_healthy and risk_cat == "High":
        penalty    = 1.0 - (severity * 0.30)
        predicted *= penalty
        notes.append(
            f"⚠️ Disease severity at {round(severity*100)}% "
            f"with High environmental risk"
        )
        notes.append(
            f"📉 Yield reduced by {round((1-penalty)*100, 1)}% "
            f"— treat disease within 48 hours"
        )
        notes.append(
            "💊 Early treatment can significantly recover yield"
        )

    elif not is_healthy and risk_cat == "Medium":
        penalty    = 1.0 - (severity * 0.15)
        predicted *= penalty
        notes.append(
            f"⚠️ Moderate disease detected — severity at "
            f"{round(severity*100)}%"
        )
        notes.append(
            f"📉 Yield reduced by {round((1-penalty)*100, 1)}% "
            f"— early treatment recommended"
        )
        notes.append(
            "💊 Treating now can prevent further yield loss"
        )

    elif not is_healthy and risk_cat == "Low":
        penalty    = 1.0 - (severity * 0.10)
        predicted *= penalty
        notes.append(
            "💊 Mild disease detected with Low environmental risk"
        )
        notes.append(
            f"📉 Minor yield impact of "
            f"{round((1-penalty)*100, 1)}% — manageable with treatment"
        )

    # Yield position note
    predicted     = round(min(predicted, max_y), 2)
    yield_position = (predicted - min_y) / (max_y - min_y) * 100

    if yield_position >= 75:
        notes.append(
            f"🌾 Excellent yield — top "
            f"{round(100 - yield_position)}% of possible range"
        )
    elif yield_position >= 50:
        notes.append(
            "🌾 Good yield — above average for this crop type"
        )
    elif yield_position >= 25:
        notes.append(
            f"🌾 Below average yield — improving conditions can "
            f"increase by up to "
            f"{round((max_y - predicted) * 0.3):,} kg/ha"
        )
    else:
        notes.append(
            "🌾 Low yield — significant improvement possible "
            "with treatment and better conditions"
        )

    confidence = max(0.5, 1.0 - 2 * abs(yield_score - 0.5))

    return {
        "predicted_yield": predicted,
        "yield_score":     round(yield_score, 4),
        "confidence":      round(confidence * 100, 1),
        "min_yield":       min_y,
        "max_yield":       max_y,
        "notes":           notes
    }

# ════════════════════════════════════
# STAGE 4 — Simulation Layer
# ════════════════════════════════════
def run_stage4(stage1, stage2, stage3):
    print("   Running simulations...")

    risk_score = stage2["risk_score"]
    severity   = stage1["severity"]
    soil_risk  = stage2["soil_risk"]
    weather_r  = stage2["weather_risk"]
    is_healthy = stage1["is_healthy"]
    base_yield = stage3["predicted_yield"]

    # ── PennyLane ──
    dev_pl = qml.device("default.qubit", wires=4)

    @qml.qnode(dev_pl)
    def pl_circuit(risk, sev, soil, weather):
        qml.RY(risk    * np.pi, wires=0)
        qml.RY(sev     * np.pi, wires=1)
        qml.RY(soil    * np.pi, wires=2)
        qml.RY(weather * np.pi, wires=3)
        qml.CNOT(wires=[0, 1])
        qml.CNOT(wires=[1, 2])
        qml.CNOT(wires=[2, 3])
        qml.CNOT(wires=[3, 0])
        for i in range(4):
            qml.Hadamard(wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(4)]

    pl_out        = pl_circuit(
        risk_score, severity, soil_risk, weather_r
    )
    normalized    = [(float(r) + 1) / 2 for r in pl_out]
    farm_health   = round(np.mean(normalized), 4)
    health_status = (
        "Excellent 🟢" if farm_health > 0.75 else
        "Good 🟡"      if farm_health > 0.50 else
        "Poor 🟠"      if farm_health > 0.25 else
        "Critical 🔴"
    )

    # ── Qiskit — weighted probability risk score ──
    qc = QuantumCircuit(4, 4)
    qc.ry(risk_score * np.pi, 0)
    qc.ry(severity   * np.pi, 1)
    qc.ry(soil_risk  * np.pi, 2)
    qc.ry(weather_r  * np.pi, 3)
    qc.cx(0, 1); qc.cx(1, 2); qc.cx(2, 3)
    qc.h(0); qc.h(1); qc.h(2); qc.h(3)
    qc.measure([0, 1, 2, 3], [0, 1, 2, 3])

    sim    = AerSimulator()
    job    = sim.run(transpile(qc, sim), shots=512)
    counts = job.result().get_counts()

    # ✅ Fixed: weighted probability instead of just top state
    total_shots  = sum(counts.values())
    weighted_sum = sum(
        state.count('1') * count
        for state, count in counts.items()
    )
    qiskit_risk = round(weighted_sum / (4 * total_shots), 4)

    risk_ind = (
        "Low 🟢"      if qiskit_risk < 0.25 else
        "Medium 🟡"   if qiskit_risk < 0.50 else
        "High 🟠"     if qiskit_risk < 0.75 else
        "Critical 🔴"
    )

    # ── Digital Twin — 200 simulations ──
    np.random.seed(42)
    yields  = []
    treated = []

    for _ in range(200):
        w_var = np.random.normal(0, 0.05)
        s_var = np.random.normal(0, 0.03)
        d_var = np.random.normal(0, 0.04)
        y     = base_yield * (
            1 + w_var + s_var
            - (severity + d_var) * 0.2
            - (risk_score + w_var) * 0.1
        )
        y = max(0, y)
        yields.append(y)
        gain = (
            np.random.uniform(0.1, 0.3) if not is_healthy
            else np.random.uniform(0.0, 0.1)
        )
        treated.append(y * (1 + gain))

    return {
        "pennylane": {
            "farm_health":   farm_health,
            "health_status": health_status
        },
        "qiskit": {
            "qiskit_risk":    qiskit_risk,
            "risk_indicator": risk_ind,
            "total_shots":    512
        },
        "digital_twin": {
            "yield_mean":     round(np.mean(yields),  2),
            "yield_std":      round(np.std(yields),   2),
            "yield_p25":      round(np.percentile(yields, 25), 2),
            "yield_p75":      round(np.percentile(yields, 75), 2),
            "yield_p95":      round(np.percentile(yields, 95), 2),
            "yield_min":      round(np.min(yields),   2),
            "with_treatment": round(np.mean(treated), 2),
            "treatment_gain": round(
                np.mean(treated) - np.mean(yields), 2
            )
        }
    }

# ════════════════════════════════════
# FULL PIPELINE
# ════════════════════════════════════
def run_full_pipeline(image_path):
    print("\n🚀 Starting Quantum-AI Pipeline...")

    soil_df    = pd.read_csv(
        os.path.join(DATA_DIR, "soil_weather/soil_summary.csv")
    )
    weather_df = pd.read_csv(
        os.path.join(DATA_DIR, "soil_weather/weather_forecast.csv")
    )
    soil    = soil_df.iloc[0]
    weather = weather_df.iloc[0]

    print("⚛️  Stage 1 — Disease Detection...")
    stage1 = run_stage1(image_path)
    print(f"   ✅ {stage1['disease']} "
          f"({stage1['confidence']*100:.1f}%)")

    print("⚛️  Stage 2 — Risk Optimization...")
    stage2 = run_stage2(stage1, soil, weather)
    print(f"   ✅ Risk: {stage2['risk_category']} "
          f"({stage2['risk_score']})")

    print("⚛️  Stage 3 — Yield Prediction...")
    stage3 = run_stage3(stage1, stage2, soil, weather)
    print(f"   ✅ Yield: "
          f"{stage3['predicted_yield']:,} kg/ha")

    print("⚛️  Stage 4 — Simulations...")
    stage4 = run_stage4(stage1, stage2, stage3)
    print(f"   ✅ Farm Health: "
          f"{stage4['pennylane']['farm_health']}")

    print("✅ Pipeline complete!\n")

    return {
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
        "stage4": stage4
    }