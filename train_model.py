import cv2
import numpy as np
import os

face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

faces = []
labels = []
label_map = {}
current_id = 0

dataset_path = "dataset"
for student in os.listdir(dataset_path):
    student_path = os.path.join(dataset_path, student)
    if not os.path.isdir(student_path):
        continue
    label_map[current_id] = student
    for img_file in os.listdir(student_path):
        img_path = os.path.join(student_path, img_file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        faces.append(img)
        labels.append(current_id)
    current_id += 1

face_recognizer.train(faces, np.array(labels))
face_recognizer.save("trainer.yml")

# Save label map
import json
with open("label_map.json", "w") as f:
    json.dump(label_map, f)

print("Model trained and saved as trainer.yml")
