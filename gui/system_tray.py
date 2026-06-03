# gui/system_tray.py
import threading
import pystray
from PIL import Image, ImageDraw

class SystemTray:
    def __init__(self, assistant):
        self.assistant = assistant
        self.icon = None
        self.running = True
    
    def create_image(self):
        """Создаёт иконку — синий круг с белым микрофоном (упрощённо)"""
        width = 64
        height = 64
        image = Image.new('RGB', (width, height), color='#2196F3')
        draw = ImageDraw.Draw(image)
        
        # Белый круг в центре
        draw.ellipse((22, 22, 42, 42), fill='white')
        
        # Синяя точка внутри (имитация микрофона)
        draw.ellipse((29, 29, 35, 35), fill='#2196F3')
        
        return image
    
    def on_listen(self):
        """Обработчик для кнопки 'Слушать' (запускается в отдельном потоке)"""
        print("[Трей] Активация по клику")
        threading.Thread(target=self.assistant.process_voice_command, daemon=True).start()
    
    def on_quit(self):
        """Обработчик для кнопки 'Выход'"""
        print("[Трей] Завершение работы")
        self.assistant.running = False
        if self.icon:
            self.icon.stop()
    
    def run(self):
        """Запуск системного трея"""
        try:
            # Создаём меню
            menu = pystray.Menu(
                pystray.MenuItem("🎤 Слушать", lambda: self.on_listen()),
                pystray.MenuItem("🚪 Выход", lambda: self.on_quit())
            )
            
            self.icon = pystray.Icon(
                "voice_assistant",
                self.create_image(),
                "Голосовой ассистент",
                menu
            )
            
            # Запускаем иконку (этот блокирующий вызов)
            self.icon.run()
            
        except Exception as e:
            print(f"[Трей] Ошибка: {e}")