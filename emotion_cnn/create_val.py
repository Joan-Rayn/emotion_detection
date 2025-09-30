import os
import shutil
import random

# Chemins
train_dir = "../data/affectnet/Train"
val_dir = "../data/affectnet/val"

# Pourcentage à mettre dans validation
val_split = 0.2

# Crée le dossier val
os.makedirs(val_dir, exist_ok=True)

# Pour chaque classe dans train/
for class_name in os.listdir(train_dir):
    class_train_path = os.path.join(train_dir, class_name)
    class_val_path = os.path.join(val_dir, class_name)
    os.makedirs(class_val_path, exist_ok=True)

    images = os.listdir(class_train_path)
    random.shuffle(images)

    # Nombre d’images pour la validation
    val_count = int(len(images) * val_split)

    # Déplacer les images
    for img in images[:val_count]:
        shutil.move(os.path.join(class_train_path, img),
                    os.path.join(class_val_path, img))
