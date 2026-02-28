from flask import Flask, request, jsonify
from flask_cors import CORS
import knn_risk_predictor  # ← Changed this line
import os

app = Flask(__name__)
CORS(app)

# Initialize and train model on startup
print("Loading K-NN model...")
predictor = knn_risk_predictor.MedicationRiskPredictor()  # ← Changed this line
predictor.train('knn_training_dataset.csv')
print("Model ready!")

@app.route('/')
def home():
    return jsonify({
        "status": "healthy",
        "message": "Medication Safety API is running",
        "endpoints": ["/predict", "/health"]
    })

@app.route('/health')
def health():
    return jsonify({"status": "healthy"})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        patient_features = {
            'age': data['age'],
            'weight_kg': data['weight'],
            'condition_encoded': data.get('condition', 1),
            'drug_class_encoded': data.get('drug_class', 9),
            'has_kidney_disease': data.get('kidney_disease', 0),
            'has_liver_disease': data.get('liver_disease', 0),
            'kidney_risk_encoded': data.get('kidney_risk', 2),
            'liver_risk_encoded': data.get('liver_risk', 0)
        }
        
        result = predictor.predict_risk(patient_features)
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 10000))
    app.run(host='0.0.0.0', port=port)
