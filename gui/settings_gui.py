# gui/settings_gui.py
import tkinter as tk
from tkinter import ttk
import json

class SettingsGUI:
    def __init__(self, config_path="config.json"):
        self.config_path = config_path
        self.load_config()
        
        self.window = tk.Tk()
        self.window.title("Настройки ассистента")
        self.window.geometry("400x300")
        
        self.create_widgets()
    
    def load_config(self):
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        except:
            self.config = {}
    
    def save_config(self):
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=4, ensure_ascii=False)
        print("Настройки сохранены")
    
    def create_widgets(self):
        ttk.Label(self.window, text="Активирующая фраза:").pack(pady=5)
        self.wake_word_var = tk.StringVar(value=self.config.get("wake_word", "ассистент"))
        ttk.Entry(self.window, textvariable=self.wake_word_var).pack(pady=5)
        
        ttk.Button(self.window, text="Сохранить", command=self.save_settings).pack(pady=20)
    
    def save_settings(self):
        self.config["wake_word"] = self.wake_word_var.get()
        self.save_config()
    
    def run(self):
        self.window.mainloop()

if __name__ == "__main__":
    SettingsGUI().run()