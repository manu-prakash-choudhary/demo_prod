import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)
model = pickle.load(open("iris_model.pkl", "rb"))

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['features']
    prediction = model.predict([data])
    return jsonify({"prediction": int(prediction[0])})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
