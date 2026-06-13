from pathlib import Path
from copy import deepcopy
import wave
import warnings

import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import find_peaks
from scipy.fft import rfft, rfftfreq

from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.decomposition import PCA


warnings.filterwarnings("ignore", category=ConvergenceWarning)


DATA_DIR = Path("output")
RESULTS_DIR = Path("results_steps")
RESULTS_DIR.mkdir(exist_ok=True)

CLASSES = ["away", "toward"]

CLASS_RU = {
    "away": "Шаги от микрофона",
    "toward": "Шаги к микрофону"
}


FEATURE_NAMES = [
    "mean_amp",
    "std_amp",
    "max_amp",
    "rms",
    "energy_total",
    "zero_crossings",

    "energy_start",
    "energy_middle",
    "energy_end",
    "energy_diff",
    "energy_ratio",

    "rms_start",
    "rms_middle",
    "rms_end",

    "peak_count",
    "mean_peak_height",
    "max_peak_height",
    "mean_interval",
    "std_interval",

    "band_0_200",
    "band_200_500",
    "band_500_1000",
    "band_1000_3000",
    "centroid",
]


FEATURE_RU = {
    "mean_amp": "Средняя амплитуда",
    "std_amp": "Стандартное отклонение амплитуды",
    "max_amp": "Максимальная амплитуда",
    "rms": "RMS",
    "energy_total": "Общая энергия",
    "zero_crossings": "Количество переходов через ноль",

    "energy_start": "Энергия в начале",
    "energy_middle": "Энергия в середине",
    "energy_end": "Энергия в конце",
    "energy_diff": "Разность энергии конца и начала",
    "energy_ratio": "Отношение энергии конца к началу",

    "rms_start": "RMS в начале",
    "rms_middle": "RMS в середине",
    "rms_end": "RMS в конце",

    "peak_count": "Количество пиков",
    "mean_peak_height": "Средняя высота пиков",
    "max_peak_height": "Максимальная высота пиков",
    "mean_interval": "Средний интервал между пиками",
    "std_interval": "Разброс интервалов между пиками",

    "band_0_200": "Энергия диапазона 0–200 Гц",
    "band_200_500": "Энергия диапазона 200–500 Гц",
    "band_500_1000": "Энергия диапазона 500–1000 Гц",
    "band_1000_3000": "Энергия диапазона 1000–3000 Гц",
    "centroid": "Спектральный центроид",
}


def read_wav(path):
    """
    Чтение WAV-файла.
    Формула обработки оставлена как в исходной программе:
    1) перевод PCM16 в диапазон float;
    2) удаление постоянной составляющей.
    Дополнительная нормализация по максимуму НЕ используется,
    чтобы не менять энергетические признаки и PCA.
    """
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_rate = wf.getframerate()
        sample_width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sample_width != 2:
        raise ValueError(f"Файл должен быть WAV 16-bit PCM: {path}")

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32)

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    audio = audio / 32768.0
    audio = audio - np.mean(audio)

    return audio, sample_rate


def calculate_envelope(audio, sr):
    """
    Огибающая рассчитывается как скользящее среднее от модуля сигнала.
    Формула соответствует тексту диплома.
    """
    abs_audio = np.abs(audio)
    window = max(1, int(sr * 0.05))
    envelope = np.convolve(abs_audio, np.ones(window) / window, mode="same")
    return envelope


def find_signal_peaks(envelope, sr):
    """
    Порог поиска пиков:
    T = mean(envelope) + 1.5 * std(envelope)
    """
    threshold = np.mean(envelope) + 1.5 * np.std(envelope)

    peaks, properties = find_peaks(
        envelope,
        height=threshold,
        distance=int(sr * 0.25)
    )

    return peaks, properties, threshold


def extract_features(audio, sr):
    """
    Расчёт признаков оставлен как в исходной программе.
    """
    eps = 1e-9
    abs_audio = np.abs(audio)

    parts = np.array_split(audio, 3)
    energies = [np.mean(p ** 2) for p in parts]
    rms_parts = [np.sqrt(np.mean(p ** 2) + eps) for p in parts]

    energy_start = energies[0]
    energy_middle = energies[1]
    energy_end = energies[2]

    energy_diff = energy_end - energy_start
    energy_ratio = (energy_end + eps) / (energy_start + eps)

    mean_amp = np.mean(audio)
    std_amp = np.std(audio)
    max_amp = np.max(abs_audio)
    rms = np.sqrt(np.mean(audio ** 2) + eps)
    energy_total = np.mean(audio ** 2)

    zero_crossings = np.mean(np.abs(np.diff(np.sign(audio)))) / 2

    envelope = calculate_envelope(audio, sr)

    peaks, properties, threshold = find_signal_peaks(envelope, sr)

    peak_count = len(peaks)

    if peak_count > 0:
        peak_heights = properties["peak_heights"]
        mean_peak_height = np.mean(peak_heights)
        max_peak_height = np.max(peak_heights)
    else:
        mean_peak_height = 0.0
        max_peak_height = 0.0

    if peak_count > 1:
        intervals = np.diff(peaks) / sr
        mean_interval = np.mean(intervals)
        std_interval = np.std(intervals)
    else:
        mean_interval = 0.0
        std_interval = 0.0

    spectrum = np.abs(rfft(audio))
    freqs = rfftfreq(len(audio), 1 / sr)
    total_spec_energy = np.sum(spectrum ** 2) + eps

    def band_energy(low, high):
        mask = (freqs >= low) & (freqs < high)
        return np.sum(spectrum[mask] ** 2) / total_spec_energy

    band_0_200 = band_energy(0, 200)
    band_200_500 = band_energy(200, 500)
    band_500_1000 = band_energy(500, 1000)
    band_1000_3000 = band_energy(1000, 3000)

    centroid = np.sum(freqs * spectrum) / (np.sum(spectrum) + eps)

    return np.array([
        mean_amp,
        std_amp,
        max_amp,
        rms,
        energy_total,
        zero_crossings,

        energy_start,
        energy_middle,
        energy_end,
        energy_diff,
        energy_ratio,

        rms_parts[0],
        rms_parts[1],
        rms_parts[2],

        peak_count,
        mean_peak_height,
        max_peak_height,
        mean_interval,
        std_interval,

        band_0_200,
        band_200_500,
        band_500_1000,
        band_1000_3000,
        centroid,
    ], dtype=np.float32)


def load_dataset():
    X = []
    y = []
    file_paths = []

    for class_name in CLASSES:
        folder = DATA_DIR / class_name

        if not folder.exists():
            print(f"Нет папки: {folder}")
            continue

        files = sorted(folder.glob("*.wav"))

        for file_path in files:
            try:
                audio, sr = read_wav(file_path)
                features = extract_features(audio, sr)

                X.append(features)
                y.append(class_name)
                file_paths.append(file_path)

            except Exception as e:
                print(f"Ошибка в файле {file_path}: {e}")

    return np.array(X), np.array(y), file_paths


def add_grid():
    plt.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.45)
    plt.minorticks_on()
    plt.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.25)


def plot_class_distribution(y):
    labels = []
    counts = []

    for class_name in CLASSES:
        labels.append(CLASS_RU[class_name])
        counts.append(np.sum(y == class_name))

    plt.figure(figsize=(8, 4.8))
    bars = plt.bar(labels, counts)

    plt.title("Распределение WAV-файлов по классам")
    plt.xlabel("Класс")
    plt.ylabel("Количество файлов, шт.")
    add_grid()

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(int(count)),
            ha="center",
            va="bottom",
            fontsize=11
        )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "01_распределение_по_классам.png", dpi=300)
    plt.close()


def plot_training(history_loss, history_train_acc, history_val_acc, best_epoch):
    epochs_axis = np.arange(1, len(history_loss) + 1)

    plt.figure(figsize=(8.5, 5))
    plt.plot(
        epochs_axis,
        history_loss,
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Ошибка обучения"
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        linewidth=1.2,
        label=f"Лучшая эпоха: {best_epoch}"
    )

    plt.title("Изменение функции потерь по эпохам")
    plt.xlabel("Эпоха")
    plt.ylabel("Значение функции потерь")
    add_grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "02_функция_потерь.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8.5, 5))
    plt.plot(
        epochs_axis,
        history_train_acc,
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Точность на обучении"
    )
    plt.plot(
        epochs_axis,
        history_val_acc,
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Точность на валидации"
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        linewidth=1.2,
        label=f"Выбранная эпоха: {best_epoch}"
    )

    plt.title("Изменение точности по эпохам")
    plt.xlabel("Эпоха")
    plt.ylabel("Точность")
    plt.ylim(0, 1.05)
    add_grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "03_точность.png", dpi=300)
    plt.close()


def plot_pca(X, y):
    """
    PCA возвращён к логике исходной программы:
    признаки масштабируются по всему набору X перед визуализацией.
    Это нужно именно для построения рисунка 3.2, а не для обучения модели.
    """
    scaler_for_pca = StandardScaler()
    X_scaled_all = scaler_for_pca.fit_transform(X)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled_all)

    explained = pca.explained_variance_ratio_ * 100

    plt.figure(figsize=(8, 6))

    for class_name in CLASSES:
        mask = y == class_name
        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            label=CLASS_RU[class_name],
            s=65,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.4
        )

    plt.title("PCA-визуализация распределения аудиозаписей")
    plt.xlabel(f"Главная компонента 1, {explained[0]:.1f}%")
    plt.ylabel(f"Главная компонента 2, {explained[1]:.1f}%")
    add_grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "05_pca_распределение.png", dpi=300)
    plt.close()

    # Сохранение весов PCA, чтобы можно было объяснить компоненты в тексте.
    with open(RESULTS_DIR / "pca_веса_признаков.txt", "w", encoding="utf-8") as f:
        f.write("ВЕСА ПРИЗНАКОВ В PCA\n\n")
        f.write(f"PC1 объясняет {explained[0]:.2f}% разброса данных\n")
        f.write(f"PC2 объясняет {explained[1]:.2f}% разброса данных\n\n")

        f.write("PC1:\n")
        pc1_sorted = np.argsort(np.abs(pca.components_[0]))[::-1]
        for idx in pc1_sorted:
            f.write(
                f"{FEATURE_RU[FEATURE_NAMES[idx]]}: "
                f"{pca.components_[0][idx]:.5f}\n"
            )

        f.write("\nPC2:\n")
        pc2_sorted = np.argsort(np.abs(pca.components_[1]))[::-1]
        for idx in pc2_sorted:
            f.write(
                f"{FEATURE_RU[FEATURE_NAMES[idx]]}: "
                f"{pca.components_[1][idx]:.5f}\n"
            )


def plot_examples(file_paths):
    example_files = []

    for class_name in CLASSES:
        class_files = [p for p in file_paths if p.parent.name == class_name]
        if class_files:
            example_files.append((class_name, class_files[0]))

    if not example_files:
        return

    fig, axes = plt.subplots(
        len(example_files),
        1,
        figsize=(11, 6.5),
        sharex=False
    )

    if len(example_files) == 1:
        axes = [axes]

    for ax, (class_name, file_path) in zip(axes, example_files):
        audio, sr = read_wav(file_path)
        time = np.arange(len(audio)) / sr

        envelope = calculate_envelope(audio, sr)
        peaks, properties, threshold = find_signal_peaks(envelope, sr)

        ax.plot(time, audio, label="Сигнал", linewidth=1.0)
        ax.plot(time, envelope, label="Огибающая", linewidth=2.0)
        ax.axhline(threshold, linestyle="--", linewidth=1.3, label="Порог")

        if len(peaks) > 0:
            ax.scatter(
                time[peaks],
                envelope[peaks],
                color="red",
                marker="x",
                s=70,
                linewidths=2.0,
                label="Найденные пики",
                zorder=5
            )

        ax.set_title(CLASS_RU[class_name])
        ax.set_xlabel("Время, с")
        ax.set_ylabel("Амплитуда, отн. ед.")
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.45)
        ax.minorticks_on()
        ax.grid(True, which="minor", linestyle=":", linewidth=0.4, alpha=0.25)
        ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "06_примеры_сигналов_и_огибающих.png", dpi=300)
    plt.close()


def plot_energy_dynamics(file_paths):
    """
    График динамики энергии возвращён к исходной логике:
    аудиофрагмент делится на 5 частей, как в твоей первой программе.
    Это сохраняет прежний смысл рисунка и не меняет результат.
    """
    plt.figure(figsize=(8.5, 5.2))

    for class_name in CLASSES:
        class_files = [p for p in file_paths if p.parent.name == class_name]

        all_energy_parts = []

        for file_path in class_files:
            audio, sr = read_wav(file_path)
            parts = np.array_split(audio, 5)
            energies = [np.mean(p ** 2) for p in parts]
            all_energy_parts.append(energies)

        if not all_energy_parts:
            continue

        all_energy_parts = np.array(all_energy_parts)
        mean_energy = np.mean(all_energy_parts, axis=0)

        plt.plot(
            [1, 2, 3, 4, 5],
            mean_energy,
            marker="o",
            linewidth=2.0,
            markersize=7,
            label=CLASS_RU[class_name]
        )

    plt.title("Среднее изменение энергии сигнала по времени")
    plt.xlabel("Участок аудиофрагмента")
    plt.ylabel("Средняя энергия, отн. ед.")
    plt.xticks([1, 2, 3, 4, 5])
    add_grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "07_динамика_энергии.png", dpi=300)
    plt.close()


def plot_feature_comparison(X, y):
    energy_start = X[:, 6]
    energy_end = X[:, 8]
    energy_diff = X[:, 9]

    labels = []
    start_means = []
    end_means = []
    diff_means = []

    for class_name in CLASSES:
        mask = y == class_name
        labels.append(CLASS_RU[class_name])
        start_means.append(np.mean(energy_start[mask]))
        end_means.append(np.mean(energy_end[mask]))
        diff_means.append(np.mean(energy_diff[mask]))

    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(8.5, 5.2))
    plt.bar(x - width, start_means, width, label="Энергия в начале")
    plt.bar(x, end_means, width, label="Энергия в конце")
    plt.bar(x + width, diff_means, width, label="Разница энергии")

    plt.title("Сравнение энергетических признаков")
    plt.xlabel("Класс")
    plt.ylabel("Среднее значение признака, отн. ед.")
    plt.xticks(x, labels)
    add_grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "08_сравнение_энергии.png", dpi=300)
    plt.close()


def plot_confusion_matrix(y_test, y_pred, target_names):
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=target_names
    )

    fig, ax = plt.subplots(figsize=(7, 5.5))
    disp.plot(ax=ax, values_format="d", colorbar=True)

    ax.set_title("Матрица ошибок")
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")

    # Для матрицы сетку не включаем, потому что она мешает читать ячейки.
    ax.grid(False)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "04_матрица_ошибок.png", dpi=300)
    plt.close()


def save_features_table(X, y, file_paths):
    with open(RESULTS_DIR / "таблица_признаков.csv", "w", encoding="utf-8-sig") as f:
        f.write("file;class;class_ru;" + ";".join(FEATURE_NAMES) + "\n")

        for features, class_name, file_path in zip(X, y, file_paths):
            values = ";".join(str(float(v)) for v in features)
            f.write(
                f"{file_path};{class_name};{CLASS_RU[class_name]};{values}\n"
            )


def save_report(
    X,
    y,
    target_names,
    report,
    best_val_acc,
    best_epoch,
    test_acc
):
    with open(RESULTS_DIR / "отчет_об_обучении.txt", "w", encoding="utf-8") as f:
        f.write("ОТЧЁТ ОБ ОБУЧЕНИИ МОДЕЛИ РАСПОЗНАВАНИЯ НАПРАВЛЕНИЯ ШАГОВ\n\n")
        f.write(f"Всего файлов: {len(X)}\n\n")

        f.write("Распределение по классам:\n")
        for class_name in CLASSES:
            f.write(f"{CLASS_RU[class_name]}: {int(np.sum(y == class_name))}\n")

        f.write("\nНа вход модели подавались признаки:\n")
        for name in FEATURE_NAMES:
            f.write(f"- {FEATURE_RU[name]} ({name})\n")

        f.write("\nПараметры модели:\n")
        f.write("MLPClassifier\n")
        f.write("Скрытые слои: (64, 32)\n")
        f.write("Функция активации: ReLU\n")
        f.write("Оптимизатор: Adam\n")
        f.write("Максимальное количество эпох: 120\n\n")

        f.write(f"Лучшая точность на валидации: {best_val_acc:.4f}\n")
        f.write(f"Выбранная эпоха: {best_epoch}\n")
        f.write(f"Точность на тестовой выборке: {test_acc:.4f}\n\n")

        f.write("Отчёт по классификации:\n")
        f.write(report)


def main():
    X, y, file_paths = load_dataset()

    if len(X) == 0:
        print("Данные не найдены. Проверь папки output/away и output/toward.")
        return

    print(f"Загружено файлов: {len(X)}")
    print("Классы:", np.unique(y, return_counts=True))

    save_features_table(X, y, file_paths)

    plot_class_distribution(y)
    plot_examples(file_paths)
    plot_energy_dynamics(file_paths)
    plot_feature_comparison(X, y)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y_encoded,
        test_size=0.3,
        random_state=42,
        stratify=y_encoded
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        learning_rate_init=0.001,
        max_iter=1,
        warm_start=True,
        random_state=42
    )

    epochs = 120
    history_loss = []
    history_train_acc = []
    history_val_acc = []

    best_val_acc = -1.0
    best_epoch = 0
    best_model = None

    for epoch in range(epochs):
        model.fit(X_train_scaled, y_train)

        train_acc = model.score(X_train_scaled, y_train)
        val_acc = model.score(X_val_scaled, y_val)

        history_loss.append(model.loss_)
        history_train_acc.append(train_acc)
        history_val_acc.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_model = deepcopy(model)

        print(
            f"Эпоха {epoch + 1:03d}: "
            f"loss={model.loss_:.4f}, "
            f"train_acc={train_acc:.4f}, "
            f"val_acc={val_acc:.4f}"
        )

    if best_model is None:
        best_model = model

    plot_training(history_loss, history_train_acc, history_val_acc, best_epoch)

    final_model = best_model

    test_acc = final_model.score(X_test_scaled, y_test)
    y_pred = final_model.predict(X_test_scaled)

    target_names = [CLASS_RU[name] for name in encoder.classes_]

    report = classification_report(
        y_test,
        y_pred,
        target_names=target_names,
        digits=4
    )

    print("\nОТЧЁТ ПО КЛАССИФИКАЦИИ:")
    print(report)
    print(f"Лучшая точность на валидации: {best_val_acc:.4f}, эпоха: {best_epoch}")
    print(f"Точность на тестовой выборке: {test_acc:.4f}")

    plot_confusion_matrix(y_test, y_pred, target_names)

    plot_pca(X, y)

    save_report(
        X=X,
        y=y,
        target_names=target_names,
        report=report,
        best_val_acc=best_val_acc,
        best_epoch=best_epoch,
        test_acc=test_acc
    )

    print("\nГотово.")
    print(f"Все результаты сохранены в папку: {RESULTS_DIR}")
    print("\nСозданы файлы:")
    print("01_распределение_по_классам.png")
    print("02_функция_потерь.png")
    print("03_точность.png")
    print("04_матрица_ошибок.png")
    print("05_pca_распределение.png")
    print("06_примеры_сигналов_и_огибающих.png")
    print("07_динамика_энергии.png")
    print("08_сравнение_энергии.png")
    print("таблица_признаков.csv")
    print("pca_веса_признаков.txt")
    print("отчет_об_обучении.txt")


if __name__ == "__main__":
    main()