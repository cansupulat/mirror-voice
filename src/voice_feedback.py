# çaimport subprocess
import time
import subprocess

class VoiceFeedback:
    def __init__(self, cooldown_seconds=3.5):
        self.last_spoken_time = 0
        self.last_message = ""
        self.cooldown = cooldown_seconds

    def speak(self, text: str, force: bool = False):
        current_time = time.time()
        # Aynı mesajı sürekli tekrar etmesini engelle
        if not force:
            if text == self.last_message and (current_time - self.last_spoken_time) < self.cooldown * 2:
                return
            if (current_time - self.last_spoken_time) < self.cooldown:
                return

        self.last_spoken_time = current_time
        self.last_message = text
        # macOS yerleşik Türkçe sesi (Yelda) ile asenkron seslendirme
        subprocess.Popen(["say", "-v", "Yelda", text])