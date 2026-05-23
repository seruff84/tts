import os
import sys
import re
import warnings
import numpy as np
import torch
from num2words import num2words
from transliterate import translit

# Настройка CUDA-путей для Ruaccent
torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
if os.path.exists(torch_lib_path):
    os.add_dll_directory(torch_lib_path)

import onnxruntime as ort

# Патч для Ruaccent
# _original_run = ort.InferenceSession.run
# def patched_run(self, output_names, input_feed, run_options=None):
#     input_names = [input_meta.name for input_meta in self.get_inputs()]
#     if "token_type_ids" in input_names and "token_type_ids" not in input_feed:
#         if "input_ids" in input_feed:
#             input_feed["token_type_ids"] = np.zeros_like(input_feed["input_ids"])
#     return _original_run(self, output_names, input_feed, run_options)
# ort.InferenceSession.run = patched_run

from ruaccent import RUAccent

INPUT_FILE = "book.txt"       
OUTPUT_FILE = "book_vosk.txt" 
MODEL_SIZE = "big_poetry"     

def hard_clean_text(text):
    """
    Полная нормализация: перевод чисел в пропись, транслитерация 
    и жесткая фильтрация всех запрещенных для Vosk TTS символов.
    """
    # 1. Перевод чисел в слова
    def replace_number(match):
        try: return num2words(int(match.group(0)), lang='ru')
        except: return ""
    text = re.sub(r'\d+', replace_number, text)

    # 2. Перевод английских слов в кириллицу
    custom_replacements = {"TTS": "ТТС", "Vosk": "Воск", "Harry": "Гарри", "Dresden": "Дрезден"}
    for eng, ru in custom_replacements.items():
        text = re.sub(r'\b' + eng + r'\b', ru, text, flags=re.IGNORECASE)
    
    text = re.sub(r'[a-zA-Z]+', lambda m: translit(m.group(0), 'ru'), text)

    # 3. Принудительная замена ломающих знаков препинания на безопасные
    text = text.replace("—", " - ").replace("–", " - ").replace("…", "...")
    
    return text

def filter_allowed_chars(text):
    """
    Оставляет строго разрешенные символы для Vosk: 
    русские буквы, цифры (уже переведены), пробелы, базовую пунктуацию и знак плюса.
    """
    # Разрешено: а-я, А-Я, ё, Ё, пробелы, точки, запятые, восклицательный/вопросительный знаки, дефис, плюс
    return re.sub(r"[^а-яА-ЯёЁ\s.,!?\-+]", "", text)

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Ошибка: Файл '{INPUT_FILE}' не найден!")
        sys.exit(1)

    print(f"Чтение исходного файла '{INPUT_FILE}'...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    print("Нормализация текста (числа, латиница)...")
    text = hard_clean_text(text)

    print(f"Загрузка модели Ruaccent...")
    accelerator = RUAccent()
    accelerator.load(omograph_model_size=MODEL_SIZE, use_dictionary=True, device="CUDA")

    print("Запуск расстановки ударений...")
    #processed_text = accelerator.process_all(text)
    processed_text = text
    print("Финальная фильтрация текста под белый список Vosk TTS...")
    # Очищаем текст от скобок ], кавычек и прочего ПОСЛЕ работы Ruaccent, чтобы сохранить структуру
    final_text = filter_allowed_chars(processed_text)

    print(f"Запись очищенного результата в '{OUTPUT_FILE}'...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(final_text)

    print("\nПодготовка завершена! Текст полностью безопасен для Vosk.")

if __name__ == "__main__":
    main()
