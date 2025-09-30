"""
visualize_results.py
Script pour visualiser les résultats de l'entraînement CNN :
- Matrice de confusion
- Historique d'entraînement (loss et accuracy)
- Métriques détaillées par classe
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, precision_recall_fscore_support


def plot_confusion_matrix(cm, class_names, save_path=None):
    """Affiche la matrice de confusion avec des annotations détaillées"""
    plt.figure(figsize=(12, 10))

    # Calculer les pourcentages
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Créer l'annotation combinée (nombre + pourcentage)
    annotations = []
    for i in range(cm.shape[0]):
        row = []
        for j in range(cm.shape[1]):
            row.append(f'{cm[i, j]}\n({cm_norm[i, j]:.1%})')
        annotations.append(row)

    sns.heatmap(cm_norm, annot=annotations, fmt='', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Proportion'})

    plt.xlabel('Prédictions', fontsize=12)
    plt.ylabel('Vérités terrain', fontsize=12)
    plt.title('Matrice de Confusion (normalisée)', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Matrice de confusion sauvegardée: {save_path}")

    plt.show()


def plot_training_history(history, save_path=None):
    """Affiche l'évolution des métriques d'entraînement"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Évolution de la Loss', fontsize=14)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, [acc * 100 for acc in history['train_acc']], 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, [acc * 100 for acc in history['val_acc']], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_title('Évolution de l\'Accuracy', fontsize=14)
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Marquer la meilleure époque
    best_epoch = np.argmax(history['val_acc']) + 1
    best_val_acc = max(history['val_acc']) * 100
    ax2.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.7)
    ax2.text(best_epoch, best_val_acc, f'Meilleur: Epoch {best_epoch}\n{best_val_acc:.2f}%',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', alpha=0.7))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Historique d'entraînement sauvegardé: {save_path}")

    plt.show()


def analyze_per_class_performance(cm, class_names):
    """Analyse détaillée des performances par classe"""
    print("\n" + "=" * 80)
    print("ANALYSE DÉTAILLÉE PAR CLASSE")
    print("=" * 80)

    # Calculer les métriques par classe
    precision, recall, f1, support = precision_recall_fscore_support(
        np.repeat(range(len(class_names)), cm.sum(axis=1)),
        np.concatenate([np.repeat(j, cm[i, j]) for i in range(len(class_names)) for j in range(len(class_names))]),
        average=None
    )

    # Accuracy par classe (diagonal / total par classe)
    class_accuracy = cm.diagonal() / cm.sum(axis=1)

    print(f"{'Classe':<12} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}")
    print("-" * 70)

    for i, class_name in enumerate(class_names):
        print(
            f"{class_name:<12} {class_accuracy[i]:<10.3f} {precision[i]:<10.3f} {recall[i]:<10.3f} {f1[i]:<10.3f} {support[i]:<8}")

    # Moyennes
    print("-" * 70)
    print(
        f"{'Moyenne':<12} {class_accuracy.mean():<10.3f} {precision.mean():<10.3f} {recall.mean():<10.3f} {f1.mean():<10.3f} {support.sum():<8}")

    # Classes avec les meilleures/pires performances
    best_class_idx = np.argmax(f1)
    worst_class_idx = np.argmin(f1)

    print(f"\n🏆 Meilleure classe : {class_names[best_class_idx]} (F1-Score: {f1[best_class_idx]:.3f})")
    print(f"⚠️  Classe la plus difficile : {class_names[worst_class_idx]} (F1-Score: {f1[worst_class_idx]:.3f})")


def print_model_info(checkpoint):
    """Affiche les informations du modèle"""
    print("\n" + "=" * 50)
    print("INFORMATIONS DU MODÈLE")
    print("=" * 50)
    print(f"Epoch du meilleur modèle: {checkpoint.get('epoch', 'N/A')}")
    print(f"Meilleure validation accuracy: {checkpoint.get('val_acc', 'N/A'):.4f}")
    print(f"Classes: {checkpoint.get('class_names', 'N/A')}")


def main():
    # Configuration des chemins
    DATA_DIR = "../data/affectnet"
    OUTPUT_DIR = os.path.join(DATA_DIR, "models/cnn")

    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.npy")
    model_path = os.path.join(OUTPUT_DIR, "best_emotion_resnet18.pth")
    history_path = os.path.join(OUTPUT_DIR, "history.json")

    print("🔍 ANALYSE DES RÉSULTATS D'ENTRAÎNEMENT")
    print("=" * 50)
    print(f"Répertoire de sortie: {os.path.abspath(OUTPUT_DIR)}")

    # Vérifier l'existence des fichiers
    files_status = {
        "Matrice de confusion": os.path.exists(cm_path),
        "Modèle": os.path.exists(model_path),
        "Historique": os.path.exists(history_path)
    }

    print("\nFichiers trouvés:")
    for file_name, exists in files_status.items():
        status = "✅" if exists else "❌"
        print(f"  {status} {file_name}")

    if not files_status["Matrice de confusion"]:
        print(f"\n❌ Fichier matrice de confusion non trouvé: {cm_path}")
        print("Assurez-vous que l'entraînement s'est terminé correctement.")
        return

    if not files_status["Modèle"]:
        print(f"\n❌ Fichier modèle non trouvé: {model_path}")
        return

    # Charger la matrice de confusion
    cm = np.load(cm_path)
    print(f"\n📊 Matrice de confusion chargée: {cm.shape}")

    # Charger les informations du modèle
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        class_names = checkpoint.get("class_names")
        if class_names is None:
            print("⚠️ Noms des classes non trouvés dans le checkpoint")
            class_names = [f"Classe_{i}" for i in range(cm.shape[0])]

        print_model_info(checkpoint)

    except Exception as e:
        print(f"❌ Erreur lors du chargement du modèle: {e}")
        class_names = [f"Classe_{i}" for i in range(cm.shape[0])]

    # Analyse des performances par classe
    analyze_per_class_performance(cm, class_names)

    # Visualiser la matrice de confusion
    print(f"\n📈 Génération de la matrice de confusion...")
    cm_save_path = os.path.join(OUTPUT_DIR, "confusion_matrix_plot.png")
    plot_confusion_matrix(cm, class_names, cm_save_path)

    # Visualiser l'historique d'entraînement si disponible
    if files_status["Historique"]:
        try:
            with open(history_path, 'r') as f:
                history = json.load(f)
            print(f"\n📊 Génération des graphiques d'entraînement...")
            history_save_path = os.path.join(OUTPUT_DIR, "training_history_plot.png")
            plot_training_history(history, history_save_path)
        except Exception as e:
            print(f"⚠️ Erreur lors du chargement de l'historique: {e}")
    else:
        print(f"\n⚠️ Historique d'entraînement non trouvé: {history_path}")

    print(f"\n✅ Analyse terminée! Graphiques sauvegardés dans: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()