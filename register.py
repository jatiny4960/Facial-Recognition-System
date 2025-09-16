import cv2
from deepface import DeepFace
import database

def register_user(name):
    cap = cv2.VideoCapture(0)
    print("Press 's' to capture image for registration...")

    while True:
        ret, frame = cap.read()
        cv2.imshow("Register - Press S", frame)

        if cv2.waitKey(1) & 0xFF == ord('s'):
            cv2.imwrite(f"images/{name}.jpg", frame)
            print(f"Image saved for {name}")
            break

    cap.release()
    cv2.destroyAllWindows()

    embedding = DeepFace.represent(img_path=f"images/{name}.jpg", model_name="Facenet")[0]["embedding"]
    database.insert_user(name, embedding)
    print(f"{name} registered successfully!")

if __name__ == "__main__":
    user_name = input("Enter name: ")
    register_user(user_name)
