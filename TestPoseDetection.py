import sys
import cv2
import mediapipe as mp

def main(image_path):
    # Initialisation de MediaPipe Pose
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils

    # Chargement de l'image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Erreur : impossible de charger l'image '{image_path}'")
        return

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Détection des points avec MediaPipe Pose (mode image statique)
    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(image_rgb)

        if not results.pose_landmarks:
            print("Aucun point détecté. Essaie avec une autre photo (bien de face, bonne lumière).")
            return

        # Dessin des points et connexions sur l'image
        annotated_image = image.copy()
        mp_drawing.draw_landmarks(
            annotated_image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        # Affichage des coordonnées (x, y normalisées entre 0 et 1) de quelques points clés
        landmarks = results.pose_landmarks.landmark
        points_utiles = {
            "Nez": mp_pose.PoseLandmark.NOSE,
            "Oreille gauche": mp_pose.PoseLandmark.LEFT_EAR,
            "Oreille droite": mp_pose.PoseLandmark.RIGHT_EAR,
            "Épaule gauche": mp_pose.PoseLandmark.LEFT_SHOULDER,
            "Épaule droite": mp_pose.PoseLandmark.RIGHT_SHOULDER,
        }

        print("Points détectés :")
        for nom, point_id in points_utiles.items():
            lm = landmarks[point_id.value]
            print(f"  {nom:15s} -> x={lm.x:.3f}, y={lm.y:.3f}, visibilité={lm.visibility:.2f}")

        # Sauvegarde de l'image annotée
        output_path = "resultat_detection.jpg"
        cv2.imwrite(output_path, annotated_image)
        print(f"\nImage annotée enregistrée dans : {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage : python test_pose_detection.py chemin_vers_image.jpg")
        sys.exit(1)
    main(sys.argv[1])