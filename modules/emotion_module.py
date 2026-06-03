# modules/emotion_module.py
import random

class EmotionModule:
    def __init__(self, config):
        self.config = config
        print("  [Emotion] Заглушка загружена")
        
        # Маппинг типов команд к эмоциям
        self.command_emotion_map = {
            "greeting": "happy",
            "time": "neutral",
            "date": "neutral",
            "open_app": "neutral",
            "open_site": "neutral",
            "search": "neutral",
            "help": "happy",
            "error": "sad",
            "unknown": "neutral"
        }
    
    def classify_emotion(self, text):
        """Определяет эмоцию по тексту"""
        # Заглушка: рандомная эмоция
        emotions = ["happy", "sad", "neutral", "angry"]
        return random.choice(emotions)
    
    def get_response_emotion(self, command_type, user_emotion):
        """Определяет, с какой эмоцией отвечать"""
        # Сначала по типу команды
        emotion = self.command_emotion_map.get(command_type, "neutral")
        
        # Если пользователь грустит или злится, можно подстроиться (заглушка)
        if user_emotion == "sad" and emotion == "happy":
            emotion = "neutral"
        
        return emotion