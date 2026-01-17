import cv2
import os

student_name = input("Enter student name (no spaces): ").strip()
save_path = f"dataset/{student_name}"
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
img_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        img_count += 1
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (150, 150))
        cv2.imwrite(f"{save_path}/{img_count}.jpg", face)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Register Face", frame)
    if cv2.waitKey(1) & 0xFF == ord('q') or img_count >= 100:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Captured {img_count} grayscale face images for {student_name}.")
