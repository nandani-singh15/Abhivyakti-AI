import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7
)

cap = cv2.VideoCapture(0)

label = input("Enter sign label: ")

file_exists = os.path.isfile("dataset.csv")

with open("dataset.csv", "a", newline="") as f:

    writer = csv.writer(f)

    # Header for 126 features
    if not file_exists:
        header = []
        for hand in ["L", "R"]:
            for i in range(21):
                header.extend([f"{hand}_x{i}", f"{hand}_y{i}", f"{hand}_z{i}"])
        header.append("label")
        writer.writerow(header)

    print("Press SPACE to capture, ESC to exit")

    last_left = [0]*63
    last_right = [0]*63

    while True:

        ret, frame = cap.read()
        if not ret:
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

        last_left = left_hand
        last_right = right_hand

        cv2.imshow("Collecting Two-Hand Data", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 32:  # SPACE
            row = last_left + last_right + [label]
            writer.writerow(row)
            print(f"{label} captured")

        elif key == 27:
            break

cap.release()
cv2.destroyAllWindows()