import cv2
import time
from src.camera_handler import CameraHandler
from src.face_analyzer import FaceAnalyzer
from src.anomaly_detector import AnomalyDetector
from src.voice_feedback import VoiceFeedback

def main():
    cam = CameraHandler(camera_index=0) # MacBook dahili kamerası
    analyzer = FaceAnalyzer()
    detector = AnomalyDetector()
    voice = VoiceFeedback(cooldown_seconds=3.2)

    # Tarama adımları: center -> left -> right -> done
    scan_steps = ["center", "left", "right"]
    current_step_idx = 0 if not detector.is_calibrated else 3
    step_hold_frames = 0

    if current_step_idx == 0:
        voice.speak("Yüz tarama başlıyor. Lütfen tam karşıya bakın.", force=True)
    else:
        voice.speak("Kayıtlı yüz profili yüklendi. Analiz aktif.", force=True)

    while True:
        frame = cam.get_frame()
        if frame is None:
            break

        is_centered, status_msg, landmarks, head_pose = analyzer.analyze_framing(frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        # 'c' tuşuna basılırsa eski profili silip yeniden tarama başlat
        if key == ord('c'):
            detector.reset_profile()
            current_step_idx = 0
            step_hold_frames = 0
            voice.speak("Yüz profili sıfırlandı. Yeniden tarama için karşıya bakın.", force=True)

        if not is_centered:
            cv2.putText(frame, status_msg, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 165, 255), 2)
            voice.speak(status_msg)
        else:
            # AŞAMA 1: YÜZ TARAMA VE ÖĞRENME MODU
            if current_step_idx < len(scan_steps):
                target_pose = scan_steps[current_step_idx]
                prompts = {
                    "center": "Tarama 1/3: Tam karsiya bakin",
                    "left": "Tarama 2/3: Yuzunuzu hafifce sola cevirin",
                    "right": "Tarama 3/3: Yuzunuzu hafifce saga cevirin"
                }
                voice_prompts = {
                    "center": "Tam karşıya bakın.",
                    "left": "Şimdi yüzünüzü hafifçe sola çevirin.",
                    "right": "Şimdi yüzünüzü hafifçe sağa çevirin."
                }

                cv2.putText(frame, prompts[target_pose], (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
                voice.speak(voice_prompts[target_pose])

                if head_pose == target_pose:
                    detector.collect_calibration_sample(frame, landmarks)
                    step_hold_frames += 1
                    # İlerleme çubuğu çiz
                    progress = int((step_hold_frames / 15) * 200)
                    cv2.rectangle(frame, (30, 75), (30 + progress, 90), (0, 255, 0), -1)

                    if step_hold_frames >= 15:
                        current_step_idx += 1
                        step_hold_frames = 0
                        if current_step_idx == len(scan_steps):
                            detector.save_profile()
                            done_msg = f"Yüz kaydı tamamlandı. {len(detector.calibrated_points)} doğal nokta öğrenildi. Leke kontrolü başlıyor."
                            print(done_msg)
                            voice.speak(done_msg, force=True)

            # AŞAMA 2: KAYIT TAMAMLANDI -> LEKE VE SAÇ KONTROLÜ
            else:
                cv2.putText(frame, "Analiz Aktif | Yeniden Tara: 'C' | Cikis: 'Q'", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                frame, issues = detector.detect_spots(frame, landmarks)
                
                if issues:
                    if issues[0] == "Üst saç hattı":
                        alert_text = "Üst saç hattında hafif dağınıklık görünüyor."
                    else:
                        alert_text = f"Dikkat, {issues[0]} bölgesinde küçük bir leke var."
                    cv2.putText(frame, alert_text, (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
                    voice.speak(alert_text)
                else:
                    cv2.putText(frame, "Yüzünüz ve saçınız temiz görünüyor.", (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

        cv2.imshow("AynaSes - Gorme Engelliler Icin Oz-Bakim Asistani", frame)

    cam.release()

if __name__ == "__main__":
    main()