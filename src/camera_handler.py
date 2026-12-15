import cv2
import numpy as np

class CameraHandler:
    def __init__(self, camera_index=1):
        # macOS'te 1 genellikle MacBook dahili kamerasıdır; açılmazsa otomatik 0'a düşer
        self.cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        frame = cv2.flip(frame, 1)

        # Yaşlı gösteren sert kontrast (CLAHE) yerine doğal yumuşak ışık dengeleme
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        mean_brightness = np.mean(v)
        if mean_brightness < 110:
            v = cv2.convertScaleAbs(v, alpha=1.15, beta=15)
        frame = cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2BGR)

        # Gözenekleri leke sanmaması ve doğal görünüm için hafif yumuşatma
        frame = cv2.bilateralFilter(frame, d=5, sigmaColor=35, sigmaSpace=35)
        return frame

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()