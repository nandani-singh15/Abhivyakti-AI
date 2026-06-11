from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
import pickle
from collections import deque, Counter

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.3
)

cap = cv2.VideoCapture(0)

# Prediction smoothing
prediction_buffer = deque(maxlen=3)

# Text + stability variables
current_text = ""
last_added = ""

stable_count = 0
stable_threshold = 2
prev_prediction = ""


def generate_frames():
    global current_text, last_added
    global stable_count, prev_prediction

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        left_hand = [0]*63
        right_hand = [0]*63

        if result.multi_hand_landmarks and result.multi_handedness:

            for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                handedness = result.multi_handedness[idx].classification[0].label

                base_x = hand_landmarks.landmark[0].x
                base_y = hand_landmarks.landmark[0].y
                base_z = hand_landmarks.landmark[0].z

                temp = []

                for lm in hand_landmarks.landmark:
                    temp.extend([
                        lm.x - base_x,
                        lm.y - base_y,
                        lm.z - base_z
                    ])

                if handedness == "Left":
                    left_hand = temp
                else:
                    right_hand = temp

            # Feature vector
            features = np.array(left_hand + right_hand).reshape(1, -1)

            prediction = model.predict(features)[0]
            confidence = np.max(model.predict_proba(features))

            # Confidence filter
            if confidence < 0.4:
                prev_prediction = ""
                stable_count = 0
                prediction_buffer.clear()
                last_added=""
            else:
                # Smooth predictions
                prediction_buffer.append(prediction)
                most_common = Counter(prediction_buffer).most_common(1)[0][0]

                # Stability check
                if most_common == prev_prediction:
                    stable_count += 1
                else:
                    stable_count = 0

                prev_prediction = most_common

                # Accept stable predictions
                if stable_count > stable_threshold and most_common != last_added:
                    current_text += most_common
                    last_added = most_common
                    stable_count = 0
                    print("TEXT:", current_text)

                # Show prediction on frame
                """cv2.putText(
                    frame,
                    f"{most_common} ({confidence*100:.1f}%)",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )"""

        # Show full text
        """cv2.putText(
            frame,
            f"Text: {current_text}",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )"""

        # Encode frame
        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/get_text')
def get_text():
    return jsonify({"text": current_text})


@app.route('/backspace', methods=['POST'])
def backspace():
    global current_text
    current_text = current_text[:-1]
    return jsonify({"text": current_text})


@app.route('/clear', methods=['POST'])
def clear():
    global current_text
    current_text = ""
    return jsonify({"text": current_text})


@app.route('/space', methods=['POST'])
def space():
    global current_text
    current_text += " "
    return jsonify({"text": current_text})

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

if __name__ == "__main__":
    app.run(debug=True)