# modules/stt_module.py
import random

class STTModule:
    def __init__(self, config):
        self.config = config
        print("  [STT] Заглушка загружена")
    
    def recognize_from_mic(self):
        """Заглушка: возвращает случайную команду"""
        commands = [
            "привет",
            "сколько времени",
            "открой браузер",
            "помощь",
            "какая сегодня дата"
        ]
        return random.choice(commands)
    
    def is_available(self):
        return True