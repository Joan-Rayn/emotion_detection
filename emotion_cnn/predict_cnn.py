"""
webcam_emotion_predictor.py
Prédiction d'émotions en temps réel via webcam avec le modèle CNN entraîné.
"""

import os
import cv2
import torch
import numpy as np
from torchvision import transforms, models
from PIL import Image
import torch.nn.functional as F
import time


class EmotionPredictor:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = 224

        # Transformation identique à celle utilisée pour val/test
        self.transform = transforms.Compose([
            transforms.Resize(int(self.img_size * 1.14)),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Charger le modèle
        self.model, self.class_names = self.load_model(model_path)

        # Cascade Haar pour détection de visages
        haar_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(haar_path)

        # Historique des prédictions pour lissage
        self.prediction_history = []
        self.history_size = 5

        print(f"✅ Prédicteur initialisé")
        print(f"   - Device: {self.device}")
        print(f"   - Classes: {self.class_names}")

    def load_model(self, model_path):
        """Charge le modèle entraîné"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modèle non trouvé: {model_path}")

        # Charger checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        class_names = checkpoint["class_names"]

        # Créer l'architecture
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, len(class_names))

        # Charger les poids
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(self.device)
        model.eval()

        return model, class_names

    def predict_emotion(self, face_image):
        """Prédit l'émotion d'une image de visage"""
        try:
            # Convertir BGR (OpenCV) en RGB (PIL)
            face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(face_rgb)

            # Préprocesser
            img_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

            # Prédiction
            with torch.no_grad():
                outputs = self.model(img_tensor)
                probabilities = F.softmax(outputs, dim=1)

            return probabilities.cpu().numpy()[0]

        except Exception as e:
            print(f"Erreur prédiction: {e}")
            return None

    def smooth_predictions(self, current_probs):
        """Lisse les prédictions avec l'historique"""
        self.prediction_history.append(current_probs)

        # Garder seulement les N dernières prédictions
        if len(self.prediction_history) > self.history_size:
            self.prediction_history.pop(0)

        # Moyenne pondérée (plus de poids aux prédictions récentes)
        weights = np.linspace(0.5, 1.0, len(self.prediction_history))
        weights = weights / weights.sum()

        smoothed = np.zeros_like(current_probs)
        for i, probs in enumerate(self.prediction_history):
            smoothed += weights[i] * probs

        return smoothed

    def run_webcam(self):
        """Lance la prédiction en temps réel via webcam"""
        print("\n🎥 Démarrage de la webcam...")
        print("Contrôles:")
        print("  - 'q' : Quitter")
        print("  - 's' : Sauvegarder l'image actuelle")
        print("  - 'r' : Réinitialiser l'historique des prédictions")
        print("  - 'p' : Pause/Resume")

        vid_path = "vidtest1.mp4"
        cap = cv2.VideoCapture(vid_path)

        if not cap.isOpened():
            print("❌ Impossible d'ouvrir la webcam")
            return

        # Paramètres de la webcam
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        paused = False
        frame_count = 0
        fps_start = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Impossible de lire la frame")
                    break

                frame_count += 1
                current_time = time.time()

                # Calculer FPS
                if frame_count % 30 == 0:
                    fps = 30 / (current_time - fps_start)
                    fps_start = current_time
                else:
                    fps = 0

                # Copie pour affichage
                display_frame = frame.copy()

                if not paused:
                    # Détecter les visages
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = self.face_cascade.detectMultiScale(
                        gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
                    )

                    # Traiter chaque visage détecté
                    for (x, y, w, h) in faces:
                        # Extraire le visage avec un peu de marge
                        margin = 20
                        face_x1 = max(0, x - margin)
                        face_y1 = max(0, y - margin)
                        face_x2 = min(frame.shape[1], x + w + margin)
                        face_y2 = min(frame.shape[0], y + h + margin)

                        face_roi = frame[face_y1:face_y2, face_x1:face_x2]

                        if face_roi.size > 0:
                            # Prédire l'émotion
                            probabilities = self.predict_emotion(face_roi)

                            if probabilities is not None:
                                # Lisser les prédictions
                                smoothed_probs = self.smooth_predictions(probabilities)

                                # Trouver l'émotion prédite
                                pred_idx = np.argmax(smoothed_probs)
                                emotion = self.class_names[pred_idx]
                                confidence = smoothed_probs[pred_idx]

                                # Couleur du rectangle selon la confiance
                                if confidence > 0.7:
                                    color = (0, 255, 0)  # Vert - haute confiance
                                elif confidence > 0.5:
                                    color = (0, 255, 255)  # Jaune - confiance moyenne
                                else:
                                    color = (0, 0, 255)  # Rouge - faible confiance

                                # Dessiner le rectangle autour du visage
                                cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)

                                # Afficher l'émotion et la confiance
                                label = f"{emotion}: {confidence:.2f}"
                                cv2.putText(display_frame, label, (x, y-10),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                                # Afficher le top 3 en petit
                                top_3_indices = np.argsort(smoothed_probs)[-3:][::-1]
                                for i, idx in enumerate(top_3_indices):
                                    emotion_name = self.class_names[idx]
                                    prob = smoothed_probs[idx]
                                    text = f"{emotion_name}: {prob:.2f}"
                                    cv2.putText(display_frame, text, (x, y+h+15+i*20),
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

                # Afficher les informations système
                info_y = 30
                cv2.putText(display_frame, f"FPS: {fps:.1f}" if fps > 0 else "FPS: --",
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.putText(display_frame, f"Visages: {len(faces)}",
                           (10, info_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                status = "PAUSE" if paused else "ACTIF"
                cv2.putText(display_frame, f"Status: {status}",
                           (10, info_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                # Instructions
                cv2.putText(display_frame, "q:Quit | s:Save | r:Reset | p:Pause",
                           (10, display_frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # Afficher la frame
                cv2.imshow('Emotion Detection - CNN', display_frame)

                # Gestion des touches
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Sauvegarder l'image
                    timestamp = int(time.time())
                    save_path = f"capture_emotion_{timestamp}.jpg"
                    cv2.imwrite(save_path, frame)
                    print(f"📸 Image sauvegardée: {save_path}")
                elif key == ord('r'):
                    # Réinitialiser l'historique
                    self.prediction_history = []
                    print("🔄 Historique des prédictions réinitialisé")
                elif key == ord('p'):
                    # Pause/Resume
                    paused = not paused
                    print(f"⏸️ {'Pause' if paused else '▶️ Resume'}")

        except KeyboardInterrupt:
            print("\n👋 Arrêt demandé par l'utilisateur")

        finally:
            cap.release()
            cv2.destroyAllWindows()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Prédiction d'émotions en temps réel via webcam")
    parser.add_argument("--model_path", type=str,
                        default="../data/affectnet/models/cnn/best_emotion_resnet18.pth",
                        help="Chemin vers le modèle entraîné")

    args = parser.parse_args()

    print("🎥 PRÉDICTEUR D'ÉMOTIONS EN TEMPS RÉEL")
    print("="*50)

    # Vérifier les dépendances
    try:
        import cv2
    except ImportError:
        print("❌ OpenCV non installé. Installez-le avec:")
        print("   pip install opencv-python")
        return

    # Vérifier l'existence du modèle
    if not os.path.exists(args.model_path):
        print(f"❌ Modèle non trouvé: {args.model_path}")
        print("Assurez-vous d'avoir entraîné le modèle d'abord avec train_cnn.py")
        return

    try:
        # Créer le prédicteur et lancer la webcam
        predictor = EmotionPredictor(args.model_path)
        predictor.run_webcam()

    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()