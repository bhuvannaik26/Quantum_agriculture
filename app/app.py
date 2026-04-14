from flask import (Flask, render_template,
                   request, redirect, url_for, jsonify)
from werkzeug.utils import secure_filename
import os
import threading
import traceback

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(
    os.path.dirname(__file__), "static", "uploads"
)
ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}
app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

# Global pipeline state
state = {
    "status": "idle",
    "stage":  0,
    "result": None,
    "image":  None,
    "error":  None
}

def allowed_file(filename):
    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT
    )

def run_pipeline(image_path, filename):
    global state
    try:
        print("\n🚀 Pipeline thread started!")
        print(f"   Image: {image_path}")

        import pandas as pd
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        from pipeline import (run_stage1, run_stage2,
                               run_stage3, run_stage4)

        BASE_DIR   = os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))
        )
        DATA_DIR   = os.path.join(BASE_DIR, "data")

        soil_df    = pd.read_csv(os.path.join(
            DATA_DIR, "soil_weather/soil_summary.csv"
        ))
        weather_df = pd.read_csv(os.path.join(
            DATA_DIR, "soil_weather/weather_forecast.csv"
        ))
        soil    = soil_df.iloc[0]
        weather = weather_df.iloc[0]

        # Stage 1
        print("⚛️ Stage 1 — Disease Detection...")
        state["stage"] = 1
        stage1 = run_stage1(image_path)
        print(f"   ✅ {stage1['disease']} "
              f"({stage1['confidence']*100:.1f}%)")

        # Stage 2
        print("⚛️ Stage 2 — Risk Optimization...")
        state["stage"] = 2
        stage2 = run_stage2(stage1, soil, weather)
        print(f"   ✅ Risk: {stage2['risk_category']} "
              f"({stage2['risk_score']})")

        # Stage 3
        print("⚛️ Stage 3 — Yield Prediction...")
        state["stage"] = 3
        stage3 = run_stage3(stage1, stage2, soil, weather)
        print(f"   ✅ Yield: "
              f"{stage3['predicted_yield']:,} kg/ha")

        # Stage 4
        print("⚛️ Stage 4 — Simulations...")
        state["stage"] = 4
        stage4 = run_stage4(stage1, stage2, stage3)
        print(f"   ✅ Farm Health: "
              f"{stage4['pennylane']['farm_health']}")

        state["result"] = {
            "stage1": stage1,
            "stage2": stage2,
            "stage3": stage3,
            "stage4": stage4
        }
        state["image"]  = filename
        state["status"] = "done"
        print("\n✅ Pipeline complete!")

    except Exception as e:
        err = traceback.format_exc()
        print(f"\n❌ Pipeline error:\n{err}")
        state["status"] = "error"
        state["error"]  = str(e)

@app.route("/", methods=["GET"])
def index():
    state["status"] = "idle"
    state["stage"]  = 0
    state["result"] = None
    state["error"]  = None
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    print("\n📥 Upload received!")

    if "leaf_image" not in request.files:
        print("❌ No file in request")
        return redirect(url_for("index"))

    file = request.files["leaf_image"]
    print(f"   File: {file.filename}")

    if file.filename == "" or not allowed_file(file.filename):
        print("❌ Invalid file")
        return redirect(url_for("index"))

    filename  = secure_filename(file.filename)
    save_path = os.path.join(
        app.config["UPLOAD_FOLDER"], filename
    )
    file.save(save_path)
    print(f"   Saved: {save_path}")

    # Reset state
    state["status"] = "running"
    state["stage"]  = 0
    state["result"] = None
    state["error"]  = None
    state["image"]  = filename

    # Start pipeline thread
    t = threading.Thread(
        target=run_pipeline,
        args=(save_path, filename),
        daemon=True
    )
    t.start()
    print("   Thread started!")

    return render_template(
        "waiting.html", filename=filename
    )

@app.route("/status")
def status():
    return jsonify({
        "status": state["status"],
        "stage":  state["stage"],
        "error":  state["error"]
    })

@app.route("/results")
def results():
    r   = state.get("result")
    img = state.get("image")
    if r is None:
        return redirect(url_for("index"))
    return render_template(
        "results.html", r=r, image_file=img
    )

if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    print("🌾 Quantum-AI Farm Dashboard running!")
    print("   Open: http://127.0.0.1:5000")
    app.run(debug=False, port=5000, threaded=True)