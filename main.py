import cv2
import os
import numpy as np

# Load the Haar cascade for frontal face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Path to the dataset
path = 'Images'
images = []
classNames = []
labels = []

# Prepare the dataset
myList = os.listdir(path)
print(f"Found {len(myList)} images in the dataset.")
for i, cl in enumerate(myList):
    curImg = cv2.imread(f'{path}/{cl}')
    if curImg is None:
        print(f"Error: Could not read image {cl}")
        continue

    gray = cv2.cvtColor(curImg, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        print(f"No faces detected in image {cl}")
        continue

    for (x, y, w, h) in faces:
        images.append(gray[y:y + h, x:x + w])
        classNames.append(os.path.splitext(cl)[0])
        labels.append(i)

print(f"Detected {len(images)} faces in the dataset.")

# Check if sufficient data is available for training
if len(images) < 2:
    print("Error: Not enough training data. Need at least 2 faces.")
else:
    # Create LBPH face recognizer and train it
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(labels))

    print('Training complete')

    # Start the webcam
    cap = cv2.VideoCapture(0)

    while True:
        success, img = cap.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y + h, x:x + w]
            label, confidence = recognizer.predict(face)
            if confidence < 100:
                name = classNames[label].upper()
                color = (0, 255, 0)
            else:
                name = "UNKNOWN"
                color = (0, 0, 255)

            # Draw a rectangle around the face and put the name
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow('Webcam', img)
        if cv2.waitKey(10) == 27:  # Press 'Esc' to quit
            break

    cap.release()
    cv2.destroyAllWindows()
