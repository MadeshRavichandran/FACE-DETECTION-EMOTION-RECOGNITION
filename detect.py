import cv2
import numpy as np
from keras.models import load_model
from keras.optimizers import Adam

emotion_model = load_model('expression_model_clean.h5', compile=False)
emotion_model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

age_gender_model = load_model('age_model_clean.h5', compile=False)

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
gender_labels = ['Male', 'Female']  

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def preprocess_face(gray, x, y, w, h):
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (64, 64))
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=0)
    face = np.expand_dims(face, axis=-1)  
    return face

def preprocess_age_gender_input(face_color):
    if face_color is None or face_color.size == 0:
        return None

    h, w, _ = face_color.shape
    diff = abs(h - w)
    if h > w:
        pad = ((0, 0), (diff // 2, diff - diff // 2), (0, 0))
    else:
        pad = ((diff // 2, diff - diff // 2), (0, 0), (0, 0))

    face_padded = np.pad(face_color, pad, mode='constant', constant_values=0)
    face_resized = cv2.resize(face_padded, (64, 64))
    face_normalized = face_resized.astype("float32") / 255.0
    return np.expand_dims(face_normalized, axis=0)

def predict_emotion(face_input):
    preds = emotion_model.predict(face_input, verbose=0)[0]
    label = emotion_labels[np.argmax(preds)]
    conf = np.max(preds)
    return f"{label} ({conf * 100:.1f}%)"

def predict_age_gender(face_color):
    input_face = preprocess_age_gender_input(face_color)
    if input_face is None:
        return "?", "?"

    gender_pred, age_pred = age_gender_model.predict(input_face, verbose=0)
    gender_index = np.argmax(gender_pred[0])  # 0 or 1
    gender_label = "Female" if gender_index == 1 else "Male"
    gender_conf = gender_pred[0][gender_index] * 100
    gender = f"{gender_label} ({gender_conf:.1f}%)"

    
    output_indexes = np.arange(101).reshape(1, 101)
    age = int(np.round(np.sum(age_pred * output_indexes)))

    return age, gender

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_input = preprocess_face(gray, x, y, w, h)
        emotion = predict_emotion(face_input)

        face_color = frame[y:y+h, x:x+w]
        age, gender = predict_age_gender(face_color)

        label = f'{emotion}, {gender}, Age: {age}'
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 200, 0), 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow('Live Detection: Emotion + Age + Gender', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
