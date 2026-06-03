from modules.tts_module import TTSModule

tts = TTSModule("models/vits_model.pt", {})

phrases = [
    ("Привет! Как дела?", "happy"),
    ("Мне очень грустно", "sad"),
    ("Я очень зол на тебя", "angry"),
    ("Который час?", "neutral"),
]

for text, emotion in phrases:
    input(f"\nНажми Enter, чтобы услышать {emotion}: {text}")
    tts.play_text(text, emotion)