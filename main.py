# main.py - Полный каркас голосового ассистента
import sys
import os
import time
import threading
import json

# Добавляем пути к папкам с модулями
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(current_dir, 'modules'))
sys.path.insert(0, os.path.join(current_dir, 'gui'))

# Импорт модулей (будут созданы позже)
from stt_module import STTModule
from emotion_module import EmotionModule
from tts_module import TTSModule
from command_processor import CommandProcessor
from system_tray import SystemTray


class VoiceAssistant:
    def __init__(self):
        print("=" * 50)
        print("Загрузка голосового ассистента...")
        print("=" * 50)
        
        # Загрузка конфигурации
        self.config = self.load_config()
        
        # Инициализация модулей (пока заглушки, потом заменятся на реальные)
        print("[1/4] Загрузка STT модуля...")
        self.stt = STTModule(self.config)
        
        print("[2/4] Загрузка Emotion модуля...")
        self.emotion = EmotionModule(self.config)
        
        print("[3/4] Загрузка TTS модуля...")
        self.tts = TTSModule(self.config.get("models", {}).get("tts", ""), self.config)
        
        print("[4/4] Загрузка Command Processor...")
        self.processor = CommandProcessor()
        
        self.running = True
        self.is_listening = False
        
        # Запуск системного трея в отдельном потоке
        print("Запуск системного трея...")
        self.tray = SystemTray(self)
        threading.Thread(target=self.tray.run, daemon=True).start()
        
        print("=" * 50)
        print("Ассистент готов к работе!")
        print("Управление: через системный трей (справа внизу)")
        print("Или вводите команды в консоли")
        print("Для выхода: нажмите на иконку трея → Выход")
        print("=" * 50)
    
    def load_config(self):
        try:
            with open("config.json", "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            print("[Ошибка] config.json не найден")
            return {}
    
    def process_voice_command(self):
        """Обработка голосовой команды"""
        print("\n🎤 Слушаю...")
        
        # Получаем текст через STT
        text = self.stt.recognize_from_mic()
        
        if not text:
            print("❌ Не распознано")
            return None, None
        
        print(f"📝 Распознано: {text}")
        
        # Определяем эмоцию пользователя
        user_emotion = self.emotion.classify_emotion(text)
        print(f"😊 Эмоция пользователя: {user_emotion}")
        
        # Определяем эмоцию для ответа (заглушка, пока просто neutral)
        response_emotion = self.emotion.get_response_emotion("unknown", user_emotion)
        
        # Обрабатываем команду
        response_text, final_emotion = self.processor.process(text, user_emotion, response_emotion)
        
        print(f"🤖 Ответ: [{final_emotion}] {response_text}")
        
        # Синтезируем и произносим ответ
        self.tts.play_text(response_text, final_emotion)
        
        return response_text, final_emotion
    
    def process_console_command(self):
        """Обработка команды из консоли (для тестирования без микрофона)"""
        print("\n📝 Введите команду (или 'выход'): ", end="")
        text = input().strip()
        
        if text.lower() in ["выход", "exit", "quit"]:
            self.running = False
            return None, None
        
        # Определяем эмоцию пользователя
        user_emotion = self.emotion.classify_emotion(text)
        
        # Определяем эмоцию для ответа
        response_emotion = self.emotion.get_response_emotion("unknown", user_emotion)
        
        # Обрабатываем команду
        response_text, final_emotion = self.processor.process(text, user_emotion, response_emotion)
        
        print(f"🤖 Ответ: [{final_emotion}] {response_text}")
        
        # Синтезируем и произносим ответ
        self.tts.play_text(response_text, final_emotion)
        
        return response_text, final_emotion
    
    def run(self):
        """Главный цикл ассистента"""
        try:
            while self.running:
                # Временно используем консольный ввод (пока нет реального STT)
                self.process_console_command()
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nЗавершение работы...")
        finally:
            self.running = False


if __name__ == "__main__":
    assistant = VoiceAssistant()
    assistant.run()