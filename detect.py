import cv2
import mediapipe as mp
import numpy as np
import pickle
from collections import deque, Counter


# Load model
print("Loading model...")
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

print("Model loaded.")

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7
)

# Prediction smoothing
prediction_buffer = deque(maxlen=10)

cap = cv2.VideoCapture(0)

current_text = ""
last_added = ""

stable_count = 0
stable_threshold = 5   # number of frames required
prev_prediction = ""

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    left_hand = [0]*63
    right_hand = [0]*63

    prediction_text = "No hand detected"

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

        # Combine into 126 features
        features = np.array(left_hand + right_hand).reshape(1, -1)

        # Predict
        prediction = model.predict(features)[0]
        confidence = np.max(model.predict_proba(features))

        #if confidence < 0.8:
            #continue

        # Smooth predictions
        prediction_buffer.append(prediction)
        most_common = Counter(prediction_buffer).most_common(1)[0][0]

        # Add letter only if new (avoid duplicates)
        # Check stability
        if most_common == prev_prediction:
            stable_count += 1
        else:
            stable_count = 0

        prev_prediction = most_common

        # Accept only if stable for enough frames
        if stable_count > stable_threshold and most_common != last_added:
            current_text += most_common
            last_added = most_common
            stable_count = 0   # reset after adding

        prediction_text = f"{most_common} ({confidence*100:.1f}%)"

    # Display
    cv2.rectangle(frame, (0, 0), (450, 60), (0, 0, 0), -1)

    cv2.putText(
    frame,
    f"Text: {current_text}",
    (10, 90),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (255, 255, 0),
    2,
    cv2.LINE_AA
)

    cv2.imshow("Two-Hand ASL Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    # SPACE → add space
    if key == 32:
        current_text += " "
        last_added = ""

    # BACKSPACE → delete last character
    elif key == 8:
        current_text = current_text[:-1]

    # C → clear everything
    elif key == ord('c'):
        current_text = ""
        last_added = ""

    # ESC → exit
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()