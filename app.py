from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Inisialisasi aplikasi Flask
app = Flask(__name__)

# Load model yang sudah kamu simpan sebelumnya
MODEL = joblib.load("model.pkl")

# Endpoint untuk prediksi
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    X = pd.DataFrame([data])  # ubah input JSON jadi DataFrame
    yhat = MODEL.predict(X)[0]  # hasil prediksi
    proba = None

    # Jika model mendukung probabilitas (seperti RandomForest, LogisticRegression)
    if hasattr(MODEL, "predict_proba"):
        proba = float(MODEL.predict_proba(X)[:, 1][0])

    # Kirim hasil sebagai JSON
    return jsonify({
        "prediction": int(yhat),
        "proba": proba
    })

# Jalankan server Flask
if __name__ == "__main__":
    app.run(port=5000, debug=True)
