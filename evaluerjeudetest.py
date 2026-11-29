import os
import math
import cv2
import mediapipe as mp

DOSSIER_TEST = "jeu_de_test"
SEUIL_ANGLE_DEGRES = 15.0
SEUIL_ECART_TETE_OREILLES = 0.015
SEUIL_DECALAGE_LATERAL = 0.20
SEUIL_HAUTEUR_TETE = 0.08

mp_pose = mp.solutions.pose


def get_point(landmarks, point_id):
    lm = landmarks[point_id.value]
    if lm.visibility < 0.5:
        return None
    return lm.x, lm.y


def calculer_angle(nose_x, nose_y, mid_x, mid_y):
    dx = nose_x - mid_x
    dy = mid_y - nose_y
    return abs(math.degrees(math.atan2(dx, dy)))


def classifier(nose_x, nose_y, left_ear_x, left_ear_y, right_ear_x, right_ear_y, left_sh_x, left_sh_y, right_sh_x, right_sh_y, seuil=SEUIL_ANGLE_DEGRES):
    mid_x = (left_sh_x + right_sh_x) / 2
    mid_y = (left_sh_y + right_sh_y) / 2
    head_gap = abs(((left_ear_y + right_ear_y) / 2) - nose_y)
    lateral_offset = abs(nose_x - mid_x)
    head_height = mid_y - nose_y

    if head_gap > SEUIL_ECART_TETE_OREILLES:
        return "incorrecte"
    if lateral_offset > SEUIL_DECALAGE_LATERAL:
        return "incorrecte"
    if head_height < SEUIL_HAUTEUR_TETE:
        return "incorrecte"
    return "correcte"


def resultat_attendu(nom_fichier):
    """Déduit le résultat attendu à partir du nom du fichier."""
    nom = nom_fichier.lower()
    if nom.startswith("bonne"):
        return "correcte"
    elif nom.startswith("mauvaise"):
        return "incorrecte"
    return None  # nom de fichier non reconnu


def main():
    if not os.path.isdir(DOSSIER_TEST):
        print(f"Dossier introuvable : {DOSSIER_TEST}")
        print("Crée un dossier 'jeu_de_test' avec tes images (bonne_*.jpg / mauvaise_*.jpg)")
        return

    fichiers = [
        f for f in os.listdir(DOSSIER_TEST)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if not fichiers:
        print(f"Aucune image trouvée dans {DOSSIER_TEST}")
        return

    print(f"{'Fichier':<35}{'Attendu':<12}{'Prédit':<12}{'Angle':<10}{'Résultat'}")
    print("-" * 85)

    total = 0
    corrects = 0
    ignores = 0

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        for fichier in sorted(fichiers):
            chemin = os.path.join(DOSSIER_TEST, fichier)
            attendu = resultat_attendu(fichier)

            if attendu is None:
                print(f"{fichier:<35}-- nom de fichier non reconnu (doit commencer par 'bonne' ou 'mauvaise') --")
                ignores += 1
                continue

            image = cv2.imread(chemin)
            if image is None:
                print(f"{fichier:<35}-- impossible de charger l'image --")
                ignores += 1
                continue

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            if not results.pose_landmarks:
                print(f"{fichier:<35}-- aucun point détecté --")
                ignores += 1
                continue

            landmarks = results.pose_landmarks.landmark
            nose = get_point(landmarks, mp_pose.PoseLandmark.NOSE)
            left_ear = get_point(landmarks, mp_pose.PoseLandmark.LEFT_EAR)
            right_ear = get_point(landmarks, mp_pose.PoseLandmark.RIGHT_EAR)
            left_sh = get_point(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER)
            right_sh = get_point(landmarks, mp_pose.PoseLandmark.RIGHT_SHOULDER)

            if not nose or not left_ear or not right_ear or not left_sh or not right_sh:
                print(f"{fichier:<35}-- points clés manquants --")
                ignores += 1
                continue

            mid_x = (left_sh[0] + right_sh[0]) / 2
            mid_y = (left_sh[1] + right_sh[1]) / 2
            angle = calculer_angle(nose[0], nose[1], mid_x, mid_y)
            predit = classifier(
                nose[0], nose[1],
                left_ear[0], left_ear[1],
                right_ear[0], right_ear[1],
                left_sh[0], left_sh[1],
                right_sh[0], right_sh[1],
            )

            total += 1
            ok = (predit == attendu)
            if ok:
                corrects += 1

            statut = "OK" if ok else "ERREUR"
            print(f"{fichier:<35}{attendu:<12}{predit:<12}{angle:<10.2f}{statut}")

    print("-" * 85)
    if total > 0:
        taux = 100 * corrects / total
        print(f"\nRésultat final : {corrects}/{total} correctes ({taux:.1f}%)")
    else:
        print("\nAucune image valide n'a pu être évaluée.")

    if ignores > 0:
        print(f"({ignores} fichier(s) ignoré(s) - voir détails ci-dessus)")


if __name__ == "__main__":
    main()