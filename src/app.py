from flask import Flask, request, jsonify
import joblib
import json
import os
import threading

MODEL_PATH = 'model/model.pkl'
COLUMNS_PATH = 'model/columns.json'

app = Flask(__name__)
model = None
columns = None
model_lock = threading.Lock()


def load_model():
    global model, columns
    with model_lock:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
        else:
            model = None
        if os.path.exists(COLUMNS_PATH):
            with open(COLUMNS_PATH, 'r') as f:
                columns = json.load(f)
        else:
            columns = None


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})


@app.route('/predict', methods=['POST'])
def predict():
    global model, columns
    if model is None or columns is None:
        return jsonify({'error': 'model not loaded'}), 500

    data = request.get_json()
    if not data:
        return jsonify({'error': 'invalid input, expected json'}), 400

    # Expect a mapping of feature names to values
    try:
        x = [data.get(c, 0) for c in columns]
        pred = model.predict([x])[0]
        return jsonify({'prediction': float(pred)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/reload', methods=['POST'])
def reload():
    load_model()
    return jsonify({'model_loaded': model is not None})


if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
