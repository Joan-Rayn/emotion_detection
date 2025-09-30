ce projet propose un modèle d'ia de detection d'émotions faciales que ce soit pour une vidéo ou pour une capture en direct via webcam.

le modèle a déja été entrainé donc vous pouvez le tester directement mais pour ca il faut:

-installer les différents requirements
-activer le virtual env
-lancer le projet

le test sur une vidéo ou via webcam est configuré sur les lignes ci dessous (dans le fichier predict_cnn.py):

        vid_path = "vidtest1.mp4"
        cap = cv2.VideoCapture(vid_path)
    
    si vous voulez le faire via webcam, dans "cap = cv2.VideoCapture(vid_path)" remplacez vid_path par 0

    si vous voulez utiliser une vidéo, pensez à ajouter une vidéo et après l'avoir fait pensz à rennomer la variable vid_path