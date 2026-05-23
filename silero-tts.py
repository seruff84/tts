import os
import re
import sys
import torch
import soundfile as sf
import numpy as np

# ==========================================
# НАСТРОЙКИ
# ==========================================

INPUT_FILE = "book_vosk.txt"
OUTPUT_DIR = "chapters"

# Голос: aidar (мужской, глубокий), eugene (мужской), baya/kseniya/xenia (женские)
SPEAKER_ID = "eugene"              
# Частота дискретизации для качественной модели V4
SAMPLE_RATE = 48000              

# Длина чанка (у Silero лимит ~1000 символов на один запрос для стабильного тона)
MAX_CHARS = 1000 

# ==========================================
# CUDA DLL PATH
# ==========================================

venv_base = sys.prefix
site_packages_path = os.path.join(venv_base, "Lib", "site-packages")

if os.path.exists(site_packages_path):
    nvidia_paths = [
        os.path.join(site_packages_path, "nvidia", "cublas", "bin"),
        os.path.join(site_packages_path, "nvidia", "cudnn", "bin"),
        os.path.join(site_packages_path, "nvidia", "cuda_runtime", "bin"),
        os.path.join(site_packages_path, "torch", "lib")
    ]
    for path in nvidia_paths:
        if os.path.exists(path):
            os.environ["PATH"] = path + os.path.pathsep + os.environ["PATH"]
            os.add_dll_directory(path)

# ==========================================
# ГЛАВЫ
# ==========================================

def split_into_chapters(text):
    pattern = re.compile(
        r'(?im)^(Глав.а\s+.*?)$',
        re.MULTILINE
    )
    matches = list(pattern.finditer(text))

    if not matches:
        return [("chapter_001", text)]

    chapters = []
    for i, match in enumerate(matches):
        start = match.start()
        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        title = match.group(1).strip()
        content = text[start:end].strip()
        chapters.append((title, content))

    return chapters

# ==========================================
# ПРЕДЛОЖЕНИЯ
# ==========================================

def split_into_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

# ==========================================
# ЧАНКИ
# ==========================================

def split_into_chunks(text, max_chars=1000):
    sentences = split_into_sentences(text)
    chunks = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_chars:
            if current.strip():
                chunks.append(current.strip())
                current = ""
            
            sub_sentences = re.split(r'(?<=[,;])\s+|\s+', sentence)
            sub_current = ""
            for sub in sub_sentences:
                if len(sub_current) + len(sub) < max_chars:
                    sub_current += " " + sub
                else:
                    if sub_current.strip():
                        chunks.append(sub_current.strip())
                    sub_current = sub
            if sub_current.strip():
                current = sub_current
            continue

        if len(current) + len(sentence) < max_chars:
            current += " " + sentence
        else:
            if current.strip():
                chunks.append(current.strip())
            current = sentence

    if current.strip():
        chunks.append(current.strip())

    return chunks

# ==========================================
# MAIN
# ==========================================

def main():
    if not os.path.exists(INPUT_FILE):
        print("Файл книги не найден")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Чтение книги...")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    chapters = split_into_chapters(text)
    print(f"Глав найдено: {len(chapters)}")

    # Инициализация Silero TTS с автоматическим выбором CUDA/CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Загрузка Silero TTS на устройстве: {device.type.upper()}...")
    
    model, symbols = torch.hub.load(repo_or_dir='snakers4/silero-models',
                                   model='silero_tts',
                                   language='ru',
                                   speaker='v4_ru',
                                   trust_repo=True)
    model.to(device)

    # Пауза тишины (0.5 секунды) между чанками/предложениями
    silence = np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32)

    for chapter_idx, (title, chapter_text) in enumerate(chapters, 1):
        # ИСПРАВЛЕНО: Теперь строгое имя файла по шаблону 001_chapter.wav без текста из заголовка
        final_wav = os.path.join(
            OUTPUT_DIR,
            f"{chapter_idx:03d}_chapter.wav"
        )

        if os.path.exists(final_wav):
            print(f"\nПропуск (уже существует): {final_wav}")
            continue

        print(f"\n=== Глава {chapter_idx} ===")
        print(f"Оригинальный заголовок: {title}")

        chunks = split_into_chunks(chapter_text, MAX_CHARS)
        print(f"Чанков: {len(chunks)}")

        chapter_audio_chunks = []

        for chunk_idx, chunk in enumerate(chunks, 1):
            if not any(c.isalnum() for c in chunk):
                continue

            print(f"[{chunk_idx}/{len(chunks)}] {len(chunk)} символов")

            try:
                # Синтез чанка через корректный метод модели
                audio_tensor = model.apply_tts(text=chunk,
                                               speaker=SPEAKER_ID,
                                               sample_rate=SAMPLE_RATE)
                
                # Перенос в системную память и перевод в numpy-массив
                audio_data = audio_tensor.cpu().numpy()
                
                # Добавляем аудио чанка и паузу после него
                chapter_audio_chunks.append(audio_data)
                chapter_audio_chunks.append(silence)
            except Exception as e:
                print(f" Ошибка синтеза чанка {chunk_idx}: {e}. Пропущен.")

        if chapter_audio_chunks:
            print("Сборка и запись главы...")
            # Объединяем все массивы чанков из памяти в один массив
            final_chapter_audio = np.concatenate(chapter_audio_chunks)
            # Прямая быстрая запись итоговой главы в файл
            sf.write(final_wav, final_chapter_audio, SAMPLE_RATE)
            print(f"Сохранено: {final_wav}")
        else:
            print("Пустая глава, пропуск записи.")

    print("\n[+] Озвучивание всей книги успешно завершено!")

if __name__ == "__main__":
    main()
