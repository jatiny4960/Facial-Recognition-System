import cv2
import numpy as np
from deepface import DeepFace
import database
import time

def recognize_face(frame, users):
    try:
        embedding = DeepFace.represent(frame, model_name="Facenet")[0]["embedding"]
        min_dist, identity = float("inf"), "Unknown"

        for name, db_emb in users:
            dist = np.linalg.norm(np.array(embedding) - np.array(db_emb))
            if dist < min_dist:
                min_dist = dist
                identity = name if dist < 0.7 else "Unknown"

        return identity
    except:
        return "No Face"

def start_recognition():
    users = database.fetch_all_users()
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()
        name = recognize_face(frame, users)
        fps = 1.0 / (time.time() - start_time)

        cv2.putText(frame, f"{name} ({fps:.2f} FPS)", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    start_recognition()
