import cv2
import numpy as np
import pyttsx3
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

engine = pyttsx3.init()
engine.setProperty('rate', 150)


def speak(text):
    engine.say(text)
    engine.runAndWait()

model = load_model('sign_language_model.h5')

le = LabelEncoder()
le.classes_ = np.load('classes.npy')

cap = cv2.VideoCapture(0)

prev_letter = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width, _ = frame.shape
    x1, y1 = int(width / 4), int(height / 4)
    x2, y2 = int(3 * width / 4), int(3 * height / 4)
    roi = frame[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    resized = resized.reshape(1, 64, 64, 1) / 255.0

    pred = model.predict(resized)
    letter = le.inverse_transform(np.argmax(pred, axis=1))[0]

    if letter != prev_letter:
        speak(letter)
        prev_letter = letter

    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(frame, f"{letter}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Sign Language Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
