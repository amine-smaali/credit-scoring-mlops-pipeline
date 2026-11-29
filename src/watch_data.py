import os
import time

from src.train import train_pipeline

DATA_PATH = "data/credit_scoring.csv"


def main():
    last_modified = os.path.getmtime(DATA_PATH)
    print(f"Surveillance de {DATA_PATH} (Ctrl+C pour arrêter)...")

    while True:
        time.sleep(2)
        current = os.path.getmtime(DATA_PATH)
        if current != last_modified:
            last_modified = current
            time.sleep(1)  # laisse le temps à l'éditeur de finir d'écrire
            print("Données modifiées -> ré-entraînement automatique...")
            try:
                train_pipeline()
                print("Modèle mis à jour. Les nouvelles prédictions l'utilisent.")
            except Exception as e:
                print(f"Échec du ré-entraînement : {e}")


if __name__ == "__main__":
    main()