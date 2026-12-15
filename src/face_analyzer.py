import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class FaceAnalyzer:
    def __init__(self, model_path="face_landmarker.task"):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def analyze_framing(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.landmarker.detect(mp_image)

        if not results.face_landmarks:
            return False, "Yüz algılanamadı, kamerayı yüzünüze tutun", None, "none"

        landmarks = results.face_landmarks[0]
        nose = landmarks[1]
        left_edge = landmarks[234]
        right_edge = landmarks[454]

        face_width_ratio = abs(right_edge.x - left_edge.x)

        if face_width_ratio < 0.22:
            return False, "Kamerayı biraz yaklaştırın", landmarks, "none"
        if face_width_ratio > 0.55:
            return False, "Kamerayı biraz uzaklaştırın", landmarks, "none"

        if nose.x < 0.35:
            return False, "Kamerayı biraz sola kaydırın", landmarks, "none"
        if nose.x > 0.65:
            return False, "Kamerayı biraz sağa kaydırın", landmarks, "none"
        if nose.y < 0.32:
            return False, "Kamerayı biraz yukarı kaldırın", landmarks, "none"
        if nose.y > 0.68:
            return False, "Kamerayı biraz aşağı indirin", landmarks, "none"

        # Baş dönüş yönünü (Yaw) hesapla: Sol ve sağ yanak mesafeleri oranı
        dist_left = abs(nose.x - left_edge.x)
        dist_right = abs(right_edge.x - nose.x) + 1e-6
        yaw_ratio = dist_left / dist_right

        if yaw_ratio < 0.65:
            head_pose = "left"    # Kullanıcı başını sola çevirdi
        elif yaw_ratio > 1.55:
            head_pose = "right"   # Kullanıcı başını sağa çevirdi
        else:
            head_pose = "center"  # Tam karşıya bakıyor

        return True, "Yüz ortalandı", landmarks, head_pose