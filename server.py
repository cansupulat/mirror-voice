import cv2
import numpy as np
import socket
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from src.face_analyzer import FaceAnalyzer
from src.anomaly_detector import AnomalyDetector

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

analyzer = FaceAnalyzer()
detector = AnomalyDetector()

scan_steps = ["center", "left", "right"]
state = {
    "step_idx": 0 if not detector.is_calibrated else 3,
    "hold_frames": 0
}

@app.get("/")
def index():
    return FileResponse("static/index.html")

@app.post("/reset-profile")
def reset_profile():
    detector.reset_profile()
    state["step_idx"] = 0
    state["hold_frames"] = 0
    return {"status": "ok"}

@app.post("/analyze")
async def analyze_frame(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None:
        return {"message": "Görüntü okunamadı", "speak": False, "alert": False, "force_speak": False}

    # Doğal yumuşak ışık ve cilt dengeleme
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    if np.mean(v) < 110:
        v = cv2.convertScaleAbs(v, alpha=1.15, beta=15)
    frame = cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2BGR)
    frame = cv2.bilateralFilter(frame, d=5, sigmaColor=35, sigmaSpace=35)

    is_centered, status_msg, landmarks, head_pose = analyzer.analyze_framing(frame)

    if not is_centered:
        return {"message": status_msg, "speak": True, "alert": False, "force_speak": False}

    # AŞAMA 1: 3 Açılı Yüz Tarama Modu
    if state["step_idx"] < len(scan_steps):
        target_pose = scan_steps[state["step_idx"]]
        prompts = {
            "center": "Tarama 1/3: Tam karşıya bakın.",
            "left": "Tarama 2/3: Yüzünüzü hafifçe sola çevirin.",
            "right": "Tarama 3/3: Yüzünüzü hafifçe sağa çevirin."
        }

        if head_pose == target_pose:
            detector.collect_calibration_sample(frame, landmarks)
            state["hold_frames"] += 1

            if state["hold_frames"] >= 5:  # Web kare hızına göre 5 kare yeterli
                state["step_idx"] += 1
                state["hold_frames"] = 0
                if state["step_idx"] == len(scan_steps):
                    detector.save_profile()
                    return {
                        "message": f"Yüz kaydı tamamlandı. {len(detector.calibrated_points)} doğal nokta öğrenildi.",
                        "speak": True,
                        "alert": False,
                        "force_speak": True
                    }

        return {"message": prompts[target_pose], "speak": True, "alert": False, "force_speak": False}

    # AŞAMA 2: Aktif Leke ve Saç Kontrolü
    _, issues = detector.detect_spots(frame, landmarks)
    if issues:
        if issues[0] == "Üst saç hattı":
            alert_text = "Üst saç hattında hafif dağınıklık görünüyor."
        else:
            alert_text = f"Dikkat, {issues[0]} bölgesinde küçük bir leke var."
        return {"message": alert_text, "speak": True, "alert": True, "force_speak": False}

    return {"message": "Yüzünüz ve saçınız temiz görünüyor.", "speak": True, "alert": False, "force_speak": False}

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip

if __name__ == "__main__":
    local_ip = get_local_ip()
    print(f"\n>>> iPhone Safari'den su adresi acin: https://{local_ip}:8000 <<<\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, ssl_keyfile="certs/key.pem", ssl_certfile="certs/cert.pem")