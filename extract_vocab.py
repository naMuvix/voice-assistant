import torch
import json

# Загружаем чекпоинт модели
checkpoint = torch.load("models/vits_model.pt", map_location="cpu")

print("Ключи в чекпоинте:", list(checkpoint.keys()))

# Извлекаем и сохраняем словарь фонем
if 'vocab' in checkpoint:
    vocab = checkpoint['vocab']
    print(f"Словарь фонем найден! Размер: {len(vocab)}")
    print("Пример первых 10 символов:", dict(list(vocab.items())[:10]))
    
    # Сохраняем словарь в JSON
    with open("models/vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    print("✅ Словарь сохранён в models/vocab.json")
else:
    print("❌ В чекпоинте нет словаря фонем")

# Показываем маппинг эмоций
if 'emotion_map' in checkpoint:
    print("\nМаппинг эмоций:", checkpoint['emotion_map'])
else:
    print("\n❌ Маппинг эмоций не найден")

# Показываем конфигурацию
if 'config' in checkpoint:
    print("\nКонфигурация модели:")
    for k, v in checkpoint['config'].items():
        if not k.startswith('_'):
            print(f"  {k}: {v}")