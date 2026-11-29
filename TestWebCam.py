import csv
import os
import time

import cv2
import mediapipe as mp

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coordonnees_posture.csv")

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Colonnes du fichier CSV
COLONNES = [
    "frame", "timestamp",
    "nose_x", "nose_y",
    "left_ear_x", "left_ear_y",
    "right_ear_x", "right_ear_y",
    "left_shoulder_x", "left_shoulder_y",
    "right_shoulder_x", "right_shoulder_y",
]


def get_point(landmarks, point_id):
    """Retourne (x, y) d'un point, ou (None, None) si non détecté."""
    if not landmarks or point_id.value >= len(landmarks):
        return None, None

    lm = landmarks[point_id.value]
    if lm is None or getattr(lm, "visibility", 0.0) < 0.5:
        return None, None

    return round(lm.x, 4), round(lm.y, 4)


def serialize_point(point):
    if point is None or point[0] is None or point[1] is None:
        return "", ""
    return point[0], point[1]


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la webcam.")
        return

    frame_count = 0
    window_name = "Detection posture - MediaPipe Pose"

    try:
        with open(CSV_PATH, mode="w", newline="") as f, \
             mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5,
                          min_tracking_confidence=0.5) as pose:

            writer = csv.writer(f)
            writer.writerow(COLONNES)

            print("Webcam démarrée. Appuie sur 'q' pour quitter.")

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("Impossible de lire la webcam.")
                    break

                frame_count += 1
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(image_rgb)

                if results.pose_landmarks:
                    landmarks = results.pose_landmarks.landmark

                    mp_drawing.draw_landmarks(
                        frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                    )

                    nose = get_point(landmarks, mp_pose.PoseLandmark.NOSE)
                    left_ear = get_point(landmarks, mp_pose.PoseLandmark.LEFT_EAR)
                    right_ear = get_point(landmarks, mp_pose.PoseLandmark.RIGHT_EAR)
                    left_shoulder = get_point(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER)
                    right_shoulder = get_point(landmarks, mp_pose.PoseLandmark.RIGHT_SHOULDER)

                    writer.writerow([
                        frame_count, round(time.time(), 3),
                        *serialize_point(nose), *serialize_point(left_ear), *serialize_point(right_ear),
                        *serialize_point(left_shoulder), *serialize_point(right_shoulder),
                    ])

                try:
                    cv2.imshow(window_name, frame)
                except cv2.error:
                    print("Affichage vidéo impossible dans cet environnement (sans fenêtre graphique).")
                    break

                if cv2.waitKey(5) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\nCoordonnées enregistrées dans : {CSV_PATH}")


if __name__ == "__main__":
    main()