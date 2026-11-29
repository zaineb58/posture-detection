import csv
import math

CSV_PATH = "coordonnees_posture.csv"
SEUIL_ANGLE_DEGRES = 15.0
SEUIL_ECART_TETE_OREILLES = 0.015
SEUIL_DECALAGE_LATERAL = 0.20
SEUIL_HAUTEUR_TETE = 0.08


def calculer_angle(nose_x, nose_y, mid_shoulder_x, mid_shoulder_y):
    """Calcule l'angle (en degrés) entre le nez et la verticale du corps."""
    dx = nose_x - mid_shoulder_x
    dy = mid_shoulder_y - nose_y  # y augmente vers le bas dans l'image

    angle_radians = math.atan2(dx, dy)
    angle_degres = math.degrees(angle_radians)
    return abs(angle_degres)


def classifier_posture(nose_x, nose_y, left_ear_x, left_ear_y, right_ear_x, right_ear_y, left_shoulder_x, left_shoulder_y, right_shoulder_x, right_shoulder_y, seuil=SEUIL_ANGLE_DEGRES):
    mid_x = (left_shoulder_x + right_shoulder_x) / 2
    mid_y = (left_shoulder_y + right_shoulder_y) / 2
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


def main():
    lignes_valides = 0
    lignes_correctes = 0

    try:
        with open(CSV_PATH, newline="") as f:
            reader = csv.DictReader(f)

            print(f"{'Frame':<8}{'Angle (°)':<12}{'Posture':<12}")
            print("-" * 32)

            for row in reader:
                # Ignorer les lignes où un point clé n'a pas été détecté
                try:
                    nose_x = float(row["nose_x"])
                    nose_y = float(row["nose_y"])
                    left_ear_x = float(row["left_ear_x"])
                    left_ear_y = float(row["left_ear_y"])
                    right_ear_x = float(row["right_ear_x"])
                    right_ear_y = float(row["right_ear_y"])
                    left_x = float(row["left_shoulder_x"])
                    left_y = float(row["left_shoulder_y"])
                    right_x = float(row["right_shoulder_x"])
                    right_y = float(row["right_shoulder_y"])
                except (TypeError, ValueError):
                    continue  # valeurs manquantes (None) -> on saute la ligne

                mid_x = (left_x + right_x) / 2
                mid_y = (left_y + right_y) / 2

                angle = calculer_angle(nose_x, nose_y, mid_x, mid_y)
                posture = classifier_posture(
                    nose_x, nose_y,
                    left_ear_x, left_ear_y,
                    right_ear_x, right_ear_y,
                    left_x, left_y,
                    right_x, right_y,
                )

                lignes_valides += 1
                if posture == "correcte":
                    lignes_correctes += 1

                print(f"{row['frame']:<8}{angle:<12.2f}{posture:<12}")

    except FileNotFoundError:
        print(f"Fichier introuvable : {CSV_PATH}")
        print("Lance d'abord le script de l'étape 3-4 pour générer ce fichier.")
        return

    if lignes_valides > 0:
        taux = 100 * lignes_correctes / lignes_valides
        print("\nRésumé :")
        print(f"  Frames analysées : {lignes_valides}")
        print(f"  Postures correctes : {lignes_correctes} ({taux:.1f}%)")
    else:
        print("Aucune donnée valide trouvée dans le CSV.")


if __name__ == "__main__":
    main()