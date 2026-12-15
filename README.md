# AynaSes (MirrorVoice) — Görme Engelliler İçin Sesli Öz-Bakım Asistanı

**AynaSes**, görme engelli bireylerin kimseye ihtiyaç duymadan kendi dış görünüşlerini (yüzdeki lekeler, dudak/yanak çevresi temizliği ve saç dağınıklığı) bağımsız ve mahremiyet içinde kontrol edebilmelerini sağlayan gerçek zamanlı bir bilgisayarlı görü ve sesli geri bildirim sistemidir.

## Temel Özellikler
* **Akıllı Sesli Kadraj Yönlendirmesi:** MediaPipe Face Landmarker (478 nokta) kullanarak yüzün merkeze olan konumunu ve kameraya uzaklığını hesaplar; kullanıcıyı *"Kamerayı biraz sağa kaydır"*, *"Yaklaştır"* gibi Türkçe sesli komutlarla yönlendirir.
* **3 Açılı Kişisel Yüz Kalibrasyonu:** İlk kullanımda ön, sol ve sağ açılardan tarama yaparak kullanıcının doğal ben ve çil haritasını `face_profile.json` dosyasına kaydeder; kalıcı cilt izlerini leke sanarak yanlış alarm üretmez.
* **Bölgesel Renk & Doku Anomali Analizi:** LAB renk uzayında her yüz bölgesini (alın, yanaklar, burun, dudak çevresi, çene) kendi cilt dokusuyla kıyaslayarak yemek/sos lekelerini ve üst saç hattındaki dağınıklığı tespit eder.
* **Cihaz İçi Mahremiyet & Mobil Web Mimarisi:** Kamera kareleri harici bir bulut sunucusuna gönderilmeden yerel ağ üzerinden işlenir; iPhone Safari ön kamerası ve tarayıcı tabanlı Türkçe TTS ile çalışır.

## Teknoloji Yığını
* **Görüntü İşleme:** Python, OpenCV, MediaPipe Face Landmarker, NumPy
* **Sunucu & İletişim:** FastAPI, Uvicorn, WebRTC / HTML5 Canvas
* **Erişilebilirlik & Ses:** Web Speech API (`tr-TR`), macOS `say` / Windows SAPI
