from pathlib import Path
import wave
import numpy as np

INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")

CLASSES = ["away", "toward"]

TARGET_SECONDS = 5
KEEP_BEFORE_SECONDS = 1.0


def read_wav(path):
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sample_width != 2:
        raise ValueError(f"Файл не 16-bit PCM WAV: {path}")

    audio = np.frombuffer(frames, dtype=np.int16)

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1).astype(np.int16)

    return audio, sample_rate


def write_wav(path, audio, sample_rate):
    path.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.astype(np.int16).tobytes())


def find_sound_start(audio, sample_rate):
    window = int(sample_rate * 0.05)  # 50 мс

    if len(audio) < window:
        return 0

    rms_values = []

    for i in range(0, len(audio) - window, window):
        fragment = audio[i:i + window].astype(np.float32)
        rms = np.sqrt(np.mean(fragment ** 2))
        rms_values.append(rms)

    rms_values = np.array(rms_values)

    max_rms = np.max(rms_values)
    median_rms = np.median(rms_values)

    threshold = max(median_rms * 3, max_rms * 0.08, 300)

    active = np.where(rms_values > threshold)[0]

    if len(active) == 0:
        return 0

    start_window = active[0]
    return start_window * window


def process_file(file_path, class_name, index):
    audio, sample_rate = read_wav(file_path)

    start = find_sound_start(audio, sample_rate)
    start = max(0, start - int(KEEP_BEFORE_SECONDS * sample_rate))

    target_len = int(TARGET_SECONDS * sample_rate)
    fragment = audio[start:start + target_len]

    if len(fragment) < target_len:
        fragment = np.pad(fragment, (0, target_len - len(fragment)))

    out_path = OUTPUT_DIR / class_name / f"{class_name}_{index:03d}.wav"
    write_wav(out_path, fragment, sample_rate)

    print(f"Сохранено: {out_path}")


def main():
    for class_name in CLASSES:
        folder = INPUT_DIR / class_name

        if not folder.exists():
            print(f"Нет папки: {folder}")
            continue

        files = sorted(folder.glob("*.wav"))

        for i, file_path in enumerate(files, start=1):
            try:
                process_file(file_path, class_name, i)
            except Exception as e:
                print(f"Ошибка в файле {file_path}: {e}")


if __name__ == "__main__":
    main()