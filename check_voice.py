import pyttsx3

print("Инициализация...")
engine = pyttsx3.init()
print("OK")

print("Доступные голоса:")
voices = engine.getProperty('voices')
for i, v in enumerate(voices):
    print(f"{i}: {v.name}")

print("\nПробуем говорить...")
engine.say("Привет, я голосовой ассистент")
engine.runAndWait()
print("Готово")