# test_model.py - расширенная версия
import torch
import os

model_path = "models/vits_model.pt"

print(f"Файл существует: {os.path.exists(model_path)}")
print(f"Размер: {os.path.getsize(model_path) / 1024 / 1024:.1f} МБ")

print("\nЗагружаем checkpoint...")
checkpoint = torch.load(model_path, map_location=torch.device('cpu'))

print(f"\n✅ Загружено!")
print(f"Ключи: {list(checkpoint.keys())}")

# Анализируем config
if 'config' in checkpoint:
    print(f"\n📋 Конфигурация модели:")
    config = checkpoint['config']
    if isinstance(config, dict):
        for key, value in list(config.items())[:10]:
            print(f"   {key}: {value}")
    else:
        print(f"   {config}")

# Анализируем vocab
if 'vocab' in checkpoint:
    vocab = checkpoint['vocab']
    print(f"\n📖 Словарь фонем: {len(vocab)} символов")
    if isinstance(vocab, dict):
        print(f"   Пример: {dict(list(vocab.items())[:5])}")

# Анализируем emotion_map
if 'emotion_map' in checkpoint:
    emotion_map = checkpoint['emotion_map']
    print(f"\n😊 Emotion map: {emotion_map}")

# Проверяем тип model
if 'model' in checkpoint:
    model_data = checkpoint['model']
    print(f"\n🤖 Тип model: {type(model_data)}")
    
    if isinstance(model_data, dict):
        print(f"   Ключи model: {list(model_data.keys())[:5]}")
    elif hasattr(model_data, '__class__'):
        print(f"   Класс: {model_data.__class__.__name__}")
        
        # Пробуем найти метод forward или synthesize
        methods = [m for m in dir(model_data) if not m.startswith('_')]
        print(f"   Доступные методы: {methods[:10]}")

print("\n" + "="*50)
print("Для инференса нужна информация от Участника 2:")
print("1. Как создать экземпляр модели из checkpoint?")
print("2. Какой метод вызывать для синтеза?")
print("3. Нужна ли предварительная обработка текста (фонемы)?")
print("4. Как подавать эмоцию?")