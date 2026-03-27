from flask import Flask, request, jsonify
from inference import predict_image

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    label = predict_image(file)
    return jsonify({'prediction': label})

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000)
