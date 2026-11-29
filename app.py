# -------------------------
# 1. IMPORTS (TOP)
# -------------------------
from flask import Flask, request, jsonify
import numpy as np
import pickle
import cv2
import mediapipe as mp

import matplotlib.pyplot as plt   
import base64                     
from io import BytesIO           

app = Flask(__name__)
def generate_3d_plot(ax_val, ay_val, az_val, strain_label):

    pitch = np.arctan2(ax_val, np.sqrt(ay_val**2 + az_val**2)) * 180 / np.pi
    roll = np.arctan2(ay_val, np.sqrt(ax_val**2 + az_val**2)) * 180 / np.pi

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    head = [0, 0, 1]
    neck = [0, 0, 0.8]
    spine = [pitch/50, roll/50, 0.4]
    hip = [0, 0, 0]

    left_arm = [-0.4, 0, 0.7]
    right_arm = [0.4, 0, 0.7]
    left_leg = [-0.2, 0, -0.6]
    right_leg = [0.2, 0, -0.6]

    color_arm = "blue"
    color_back = "blue"
    color_leg = "blue"

    if "Biceps" in strain_label or "Triceps" in strain_label:
        color_arm = "red"

    if "Back" in strain_label:
        color_back = "red"

    if "Leg" in strain_label:
        color_leg = "red"

    # Spine
    ax.plot([head[0], neck[0], spine[0], hip[0]],
            [head[1], neck[1], spine[1], hip[1]],
            [head[2], neck[2], spine[2], hip[2]], color=color_back)

    # Arms
    ax.plot([neck[0], left_arm[0]], [neck[1], left_arm[1]],
            [neck[2], left_arm[2]], color=color_arm)

    ax.plot([neck[0], right_arm[0]], [neck[1], right_arm[1]],
            [neck[2], right_arm[2]], color=color_arm)

    # Legs
    ax.plot([hip[0], left_leg[0]], [hip[1], left_leg[1]],
            [hip[2], left_leg[2]], color=color_leg)

    ax.plot([hip[0], right_leg[0]], [hip[1], right_leg[1]],
            [hip[2], right_leg[2]], color=color_leg)

    ax.set_title(strain_label)

    # Convert to image
    buf = BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)

    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()

    return img_base64

# Load model
model = load_model("model.h5")

# Labels (change based on your model)
labels = ["Correct Posture", "Slouching", "Leaning", "Muscle Strain"]

def preprocess_image(file):
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.reshape(img, (1, 224, 224, 3))
    return img

@app.route("/")
def home():
    return "Posture Detection API Running"

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    img = preprocess_image(file)

    prediction = model.predict(img)
    class_index = np.argmax(prediction)

    return jsonify({
        "prediction": labels[class_index],
        "confidence": float(np.max(prediction))
    })

if __name__ == "__main__":
    app.run(debug=True)

