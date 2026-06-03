# modules/command_processor.py
import json
import random
from datetime import datetime
import webbrowser
import subprocess

class CommandProcessor:
    def __init__(self, config_path="config.json", responses_path="responses.json"):
        print("  [CommandProcessor] Инициализация...")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        
        with open(responses_path, 'r', encoding='utf-8') as f:
            self.responses = json.load(f)
        
        # Словарь команд
        self.commands = {
            "привет": self._greeting,
            "здравствуй": self._greeting,
            "сколько времени": self._time,
            "время": self._time,
            "какая сегодня дата": self._date,
            "дата": self._date,
            "открой": self._open,
            "запусти": self._open,
            "найди": self._search,
            "поищи": self._search,
            "помощь": self._help,
            "что ты умеешь": self._help,
        }
        
        print("  [CommandProcessor] Готов, команд зарегистрировано:", len(self.commands))
    
    def _get_phrase(self, command_type, emotion):
        """Выбирает случайную фразу из шаблонов"""
        phrases = self.responses.get(command_type, {}).get(emotion, [])
        if not phrases:
            # fallback на neutral
            phrases = self.responses.get(command_type, {}).get("neutral", ["Выполняю"])
        return random.choice(phrases)
    
    def _greeting(self, text, emotion):
        return self._get_phrase("greeting", emotion)
    
    def _time(self, text, emotion):
        now = datetime.now()
        time_str = now.strftime("%H:%M")
        phrase = self._get_phrase("time", emotion)
        return phrase.format(time=time_str)
    
    def _date(self, text, emotion):
        now = datetime.now()
        date_str = now.strftime("%d.%m.%Y")
        phrase = self._get_phrase("date", emotion)
        return phrase.format(date=date_str)
    
    def _open(self, text, emotion):
        """Открытие приложений и сайтов"""
        text_lower = text.lower()
        
        if "браузер" in text_lower or "яндекс" in text_lower:
            webbrowser.open("https://yandex.ru")
            return self._get_phrase("open_site", emotion)
        elif "блокнот" in text_lower:
            subprocess.Popen("notepad.exe")
            return self._get_phrase("open_app", emotion)
        elif "калькулятор" in text_lower:
            subprocess.Popen("calc.exe")
            return self._get_phrase("open_app", emotion)
        
        return self._get_phrase("unknown", emotion)
    
    def _search(self, text, emotion):
        """Поиск в интернете"""
        query = text.replace("найди", "").replace("поищи", "").strip()
        if query:
            webbrowser.open(f"https://yandex.ru/search/?text={query}")
            return self._get_phrase("search", emotion)
        return self._get_phrase("unknown", emotion)
    
    def _help(self, text, emotion):
        return self._get_phrase("help", emotion)
    
    def process(self, text, user_emotion, response_emotion):
        """Основной метод обработки команды"""
        text_lower = text.lower()
        
        for keyword, handler in self.commands.items():
            if keyword in text_lower:
                response_text = handler(text_lower, response_emotion)
                return response_text, response_emotion
        
        # Неизвестная команда
        phrase = self._get_phrase("unknown", response_emotion)
        return phrase, "neutral"