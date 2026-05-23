import os
import re
import sys
import wave
import tempfile
import subprocess

from vosk_tts import Model, Synth

# =========================================================
# НАСТРОЙКИ
# =========================================================

INPUT_FILE = "book_vosk.txt"

OUTPUT_DIR = "audiobook"

# =========================================================
# МОДЕЛЬ
# =========================================================

MODEL_PATH = r"models\vosk-model-tts-ru-0.10-multi"

# ID ГОЛОСА
# 0-17 обычно доступны
SPEAKER_ID = 14

# =========================================================
# КНИГА / ТЕГИ
# =========================================================

BOOK_TITLE = "Досье Дрездена 15. Грязная игра"
BOOK_AUTHOR = "Джим Батчер"
BOOK_READER = "Джим Батчер"

# =========================================================
# MP3
# =========================================================

EXPORT_MP3 = True

# Битрейт
MP3_BITRATE = "128k"

# ffmpeg.exe
FFMPEG_PATH = "ffmpeg"

# Удалять WAV после MP3
DELETE_WAV_AFTER_MP3 = True

# =========================================================
# TTS
# =========================================================

# Оптимально для Vosk TTS
MAX_CHARS = 1200

# =========================================================
# CUDA DLL PATH
# =========================================================

venv_base = sys.prefix
site_packages_path = os.path.join(
    venv_base,
    "Lib",
    "site-packages"
)

if os.path.exists(site_packages_path):

    nvidia_paths = [
        os.path.join(
            site_packages_path,
            "nvidia",
            "cublas",
            "bin"
        ),

        os.path.join(
            site_packages_path,
            "nvidia",
            "cudnn",
            "bin"
        ),

        os.path.join(
            site_packages_path,
            "nvidia",
            "cuda_runtime",
            "bin"
        ),

        os.path.join(
            site_packages_path,
            "torch",
            "lib"
        )
    ]

    for path in nvidia_paths:

        if os.path.exists(path):

            os.environ["PATH"] = (
                path +
                os.path.pathsep +
                os.environ["PATH"]
            )

            try:
                os.add_dll_directory(path)
            except:
                pass

# =========================================================
# ГЛАВЫ
# =========================================================

def split_into_chapters(text):

    pattern = re.compile(
        r'(?im)^(Глав.?а\s+\S*(\s\S*)?)\.?$',
        re.MULTILINE
    )

    matches = list(pattern.finditer(text))

    if not matches:
        return [("Глава 1", text)]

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

# =========================================================
# УЛУЧШЕНИЕ ТЕКСТА
# =========================================================

def enhance_text(text):

    text = (
        text
        .replace("—", " — ")
        .replace("–", " — ")
        .replace(":", ": ")
        .replace(";", "; ")
    )
    text = re.sub(r'(?im)^(Глав.?а\s+\S*(\s\S*)?)\.?$', r"\1. . .", text)

    return text

# =========================================================
# ЧАНКИ
# =========================================================

def split_into_chunks(text, max_chars=1200):

    text = re.sub(r'\s+', ' ', text).strip()

    chunks = []

    while len(text) > max_chars:

        split_pos = max(
            text.rfind('.', 0, max_chars),
            text.rfind('!', 0, max_chars),
            text.rfind('?', 0, max_chars)
        )

        if split_pos == -1:
            split_pos = text.rfind(',', 0, max_chars)

        if split_pos == -1:
            split_pos = max_chars

        chunk = text[:split_pos + 1].strip()

        chunk = enhance_text(chunk)

        chunks.append(chunk)

        text = text[split_pos + 1:].strip()

    if text:
        chunks.append(enhance_text(text))

    return chunks

# =========================================================
# СКЛЕЙКА WAV
# =========================================================

def merge_wavs(wav_files, output_file):

    if not wav_files:
        return

    with wave.open(wav_files[0], 'rb') as first:
        params = first.getparams()

    with wave.open(output_file, 'wb') as output:

        output.setparams(params)

        for wav_file in wav_files:

            with wave.open(wav_file, 'rb') as w:

                output.writeframes(
                    w.readframes(w.getnframes())
                )

# =========================================================
# WAV -> MP3
# =========================================================

def convert_to_mp3(
    wav_file,
    mp3_file,
    track_number,
    chapter_title
):

    cmd = [

        FFMPEG_PATH,

        "-y",

        "-i", wav_file,

        # =================================================
        # НОРМАЛИЗАЦИЯ ГРОМКОСТИ
        # =================================================

        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11",

        # =================================================
        # MP3
        # =================================================

        "-codec:a", "libmp3lame",
        "-b:a", MP3_BITRATE,

        # =================================================
        # ID3 TAGS
        # =================================================

        "-metadata",
        f"title={chapter_title}",

        "-metadata",
        f"album={BOOK_TITLE}",

        "-metadata",
        f"artist={BOOK_READER}",

        "-metadata",
        f"album_artist={BOOK_AUTHOR}",

        "-metadata",
        f"track={track_number}",

        "-metadata",
        f"genre=Audiobook",

        mp3_file
    ]

    subprocess.run(
        cmd,
        check=True
    )

# =========================================================
# MAIN
# =========================================================

def main():

    if not os.path.exists(INPUT_FILE):
        print("Файл книги не найден")
        return

    if not os.path.exists(MODEL_PATH):
        print("Модель не найдена")
        print(MODEL_PATH)
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=================================================")
    print("Чтение книги...")
    print("=================================================")

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        text = f.read()

    chapters = split_into_chapters(text)

    print(f"Глав найдено: {len(chapters)}")

    print("\n=================================================")
    print("Загрузка модели...")
    print("=================================================")

    model = Model(
        model_path=MODEL_PATH
    )

    synth = Synth(model)

    print("Модель загружена")

    temp_dir = tempfile.gettempdir()

    # =====================================================
    # ГЛАВЫ
    # =====================================================

    for chapter_idx, (title, chapter_text) in enumerate(
        chapters,
        1
    ):

        wav_file = os.path.join(
            OUTPUT_DIR,
            f"{chapter_idx:03d}.wav"
        )

        mp3_file = os.path.join(
            OUTPUT_DIR,
            f"{chapter_idx:03d}.mp3"
        )

        # resume
        if EXPORT_MP3 and os.path.exists(mp3_file):

            print(f"\nПропуск MP3: {mp3_file}")

            continue

        if (
            not EXPORT_MP3 and
            os.path.exists(wav_file)
        ):

            print(f"\nПропуск WAV: {wav_file}")

            continue
        title = title.replace('+','')
        print("\n=================================================")
        print(f"ГЛАВА {chapter_idx}")
        print(title)
        print("=================================================")

        chunks = split_into_chunks(
            chapter_text,
            MAX_CHARS
        )

        print(f"Чанков: {len(chunks)}")

        temp_files = []

        try:

            # =================================================
            # TTS
            # =================================================

            for chunk_idx, chunk in enumerate(
                chunks,
                1
            ):

                temp_wav = os.path.join(
                    temp_dir,
                    f"tts_{chapter_idx}_{chunk_idx}.wav"
                )

                print(
                    f"[{chunk_idx}/{len(chunks)}] "
                    f"{len(chunk)} символов"
                )

                synth.synth(
                    chunk,
                    temp_wav,
                    speaker_id=SPEAKER_ID
                )

                temp_files.append(temp_wav)

            # =================================================
            # СКЛЕЙКА
            # =================================================

            if temp_files:

                print("Склейка WAV...")

                merge_wavs(
                    temp_files,
                    wav_file
                )

                print(f"WAV сохранен:")
                print(wav_file)

            else:

                print("Нет WAV файлов")
                continue

            # =================================================
            # MP3
            # =================================================

            if EXPORT_MP3:

                print("Конвертация в MP3...")
                print("Нормализация громкости...")
                print("Добавление тегов...")

                convert_to_mp3(
                    wav_file,
                    mp3_file,
                    chapter_idx,
                    title
                )

                print("MP3 сохранен:")
                print(mp3_file)

                if DELETE_WAV_AFTER_MP3:

                    try:
                        os.remove(wav_file)
                    except:
                        pass

        finally:

            # =================================================
            # CLEANUP
            # =================================================

            for temp_file in temp_files:

                try:
                    os.remove(temp_file)
                except:
                    pass

    print("\n=================================================")
    print("ГОТОВО")
    print("=================================================")

# =========================================================

if __name__ == "__main__":
    main()