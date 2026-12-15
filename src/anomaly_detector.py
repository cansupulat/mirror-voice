import cv2
import json
import os
import numpy as np

class AnomalyDetector:
    def __init__(self, profile_path="face_profile.json"):
        self.profile_path = profile_path
        self.regions = {
            "Alın": [10, 338, 297, 332, 284, 251, 301, 298, 333, 299, 337, 151, 108, 69, 104, 68, 71, 21, 54, 103, 67, 109],
            "Burun çevresi": [168, 197, 195, 5, 4, 1, 19, 94, 2, 164, 393, 326, 327, 294, 278, 344, 440, 275, 45, 220, 115, 48, 64, 98, 97],
            "Dudak çevresi": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
            "Çene": [175, 199, 200, 18, 313, 406, 335, 273, 287, 410, 322, 391, 165, 92, 186, 57, 43, 106, 182, 83, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
            "Sol yanak": [116, 117, 118, 119, 100, 126, 209, 49, 129, 203, 205, 207, 213, 192, 147, 123, 137, 227],
            "Sağ yanak": [345, 346, 347, 348, 329, 355, 429, 279, 358, 423, 425, 427, 436, 416, 376, 352, 366, 447]
        }
        self.exclusion_zones = [
            [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
            [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
            [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
            [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
            [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
        ]
        self.calibrated_points = []
        self.is_calibrated = self.load_profile()

    def load_profile(self):
        if os.path.exists(self.profile_path):
            with open(self.profile_path, "r") as f:
                data = json.load(f)
                self.calibrated_points = data.get("points", [])
                return True
        return False

    def save_profile(self):
        with open(self.profile_path, "w") as f:
            json.dump({"points": self.calibrated_points}, f)
        self.is_calibrated = True

    def reset_profile(self):
        self.calibrated_points = []
        self.is_calibrated = False
        if os.path.exists(self.profile_path):
            os.remove(self.profile_path)

    def _to_face_relative(self, point, landmarks):
        nose = landmarks[1]
        left_edge = landmarks[234]
        right_edge = landmarks[454]
        face_w = abs(right_edge.x - left_edge.x) + 1e-6
        rel_x = (point[0] - nose.x) / face_w
        rel_y = (point[1] - nose.y) / face_w
        return (round(rel_x, 4), round(rel_y, 4))

    def _get_raw_anomalies(self, frame, landmarks, sensitivity_threshold=58.0):
        h, w, _ = frame.shape
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

        exclude_mask = np.zeros((h, w), dtype=np.uint8)
        for zone in self.exclusion_zones:
            pts = np.array([[int(landmarks[idx].x * w), int(landmarks[idx].y * h)] for idx in zone], dtype=np.int32)
            cv2.fillPoly(exclude_mask, [pts], 255)

        anomalies = []
        for region_name, indices in self.regions.items():
            pts = np.array([[int(landmarks[idx].x * w), int(landmarks[idx].y * h)] for idx in indices], dtype=np.int32)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(exclude_mask))

            # Her bölgeyi kendi içindeki cilt dokusuna göre kıyasla (gölge ve ton farkını önler)
            region_pixels = lab[mask == 255]
            if len(region_pixels) < 50:
                continue

            reg_med_l, reg_med_a, reg_med_b = np.median(region_pixels, axis=0)

            diff_l = np.abs(lab[:, :, 0].astype(np.float32) - reg_med_l)
            # Sivilce kızarıklığını (a kanalı) tolere etmek için ağırlığı 0.7'ye düşür
            diff_a = np.abs(lab[:, :, 1].astype(np.float32) - reg_med_a) * 0.7
            diff_b = np.abs(lab[:, :, 2].astype(np.float32) - reg_med_b) * 1.2

            color_distance = np.sqrt(diff_l**2 + diff_a**2 + diff_b**2)

            anomaly_mask = np.where((color_distance > sensitivity_threshold) & (mask == 255), 255, 0).astype(np.uint8)
            kernel = np.ones((4, 4), np.uint8)
            anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_OPEN, kernel)

            contours, _ = cv2.findContours(anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                # Küçük gözenek/sivilce noktalarını elemek için alt sınırı 55 piksele çıkar
                if 55 < area < 3500:
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
                    rel_pos = self._to_face_relative((cx, cy), landmarks)
                    anomalies.append({
                        "region": region_name,
                        "bbox": (x, y, bw, bh),
                        "rel_pos": rel_pos
                    })
        return anomalies

    def collect_calibration_sample(self, frame, landmarks):
        # Tarama sırasında en ufak ben/sivilceyi bile yakalamak için düşük eşik (34.0) kullan
        raw = self._get_raw_anomalies(frame, landmarks, sensitivity_threshold=34.0)
        for item in raw:
            if not self._is_calibrated_mole(item["rel_pos"], threshold=0.12):
                self.calibrated_points.append(item["rel_pos"])

    def _is_calibrated_mole(self, rel_pos, threshold=0.14):
        # Kafa hafifçe oynasa bile kayıtlı ben/sivilceyi eşleştir
        for cal_x, cal_y in self.calibrated_points:
            dist = np.sqrt((rel_pos[0] - cal_x)**2 + (rel_pos[1] - cal_y)**2)
            if dist < threshold:
                return True
        return False

    def detect_hair_mess(self, frame, landmarks):
        h, w, _ = frame.shape
        top_head = landmarks[10]
        left_temple = landmarks[54]
        right_temple = landmarks[284]

        x1 = max(0, int(left_temple.x * w))
        x2 = min(w, int(right_temple.x * w))
        y2 = max(0, int(top_head.y * h) - 10)
        y1 = max(0, y2 - int(h * 0.14))

        if x2 <= x1 or y2 <= y1:
            return False

        hair_roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(hair_roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 85, 180)
        edge_density = np.sum(edges > 0) / edges.size

        if edge_density > 0.22:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
            return True
        return False

    def detect_spots(self, frame, landmarks):
        # Normal analizde yalnızca belirgin dış lekeleri yakalamak için 58.0 eşiğini kullan
        raw_anomalies = self._get_raw_anomalies(frame, landmarks, sensitivity_threshold=58.0)
        detected_issues = []

        for item in raw_anomalies:
            x, y, bw, bh = item["bbox"]
            if self._is_calibrated_mole(item["rel_pos"]):
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 1)
                continue

            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
            if item["region"] not in detected_issues:
                detected_issues.append(item["region"])

        if self.detect_hair_mess(frame, landmarks):
            detected_issues.append("Üst saç hattı")

        return frame, detected_issues