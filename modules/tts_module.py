# modules/tts_module.py
import pyttsx3

class TTSModule:
    def __init__(self, model_path, config):
        self.model_path = model_path
        print("[TTS] Готов к работе (pyttsx3)")
    
    def play_text(self, text, emotion="neutral"):
        print(f"[TTS] ({emotion}) {text}")
        
        try:
            # Создаём новый движок для каждой фразы
            engine = pyttsx3.init()
            engine.setProperty('rate', 170)
            engine.setProperty('volume', 0.9)
            
            # Выбираем русский голос
            voices = engine.getProperty('voices')
            for voice in voices:
                if 'russian' in voice.name.lower() or 'russia' in voice.name.lower():
                    engine.setProperty('voice', voice.id)
                    break
            
            engine.say(text)
            engine.runAndWait()
            engine.stop()  # Очищаем движок
            
        except Exception as e:
            print(f"[TTS] Ошибка: {e}")
            import winsound
            winsound.Beep(880, 300)