from modules.tts_module import TTSModule

tts = TTSModule("models/vits_model.pt", {})
tts.play_text("Привет мир", "happy")
print("Готово")