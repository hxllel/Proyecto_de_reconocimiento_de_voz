import numpy as np
# Pre-énfasis estándar — no requiere scipy.signal

# ── Intentar usar CuPy (GPU); si no está disponible, caer en NumPy (CPU) ──
# ── Intentar usar CuPy (GPU); si no está disponible, caer en NumPy (CPU) ──
# Se captura Exception (no solo ImportError) para manejar el fallo de DLLs
# de CUDA en procesos hijos de multiprocessing en Windows (OSError/DLL error).
from scipy.fft import fft, dct

CUDA_AVAILABLE = False
print("[AcusticFrontEnd] Usando SOLO CPU")


# ──────────────────────────────────────────────────────────────────────────────
# Pre-énfasis  (scipy en CPU — filtro IIR, no paralelizable en GPU)
# ──────────────────────────────────────────────────────────────────────────────

def PreEmphasis(inputSignal, fs):
    if inputSignal.ndim > 1:
        data = np.mean(inputSignal, axis=1)
    else:
        data = inputSignal.copy()

    # Pre-énfasis estándar: y[n] = x[n] - α·x[n-1]
    # Refuerza altas frecuencias sin eliminar bandas enteras del espectro,
    # preservando información de fricativas (/S/, /F/, /CH/) y voces graves
    alpha = 0.97
    return np.append(data[0], data[1:] - alpha * data[:-1])


# ──────────────────────────────────────────────────────────────────────────────
# Windowing vectorizado  (stride tricks en CPU → sube a GPU)
# ──────────────────────────────────────────────────────────────────────────────

def windowing_cpu(inputData, fs):
    window_size = int(0.025 * fs)   # 25 ms
    hop_size    = int(0.010 * fs)   # 10 ms

    if len(inputData) < window_size:
        return np.zeros((1, window_size), dtype=np.float32)

    num_frames = (len(inputData) - window_size) // hop_size + 1
    shape      = (num_frames, window_size)
    strides    = (inputData.strides[0] * hop_size, inputData.strides[0])
    frames     = np.lib.stride_tricks.as_strided(
                     inputData, shape=shape, strides=strides).copy()
    frames    *= np.hamming(window_size).astype(np.float32)
    return frames.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Mel filter bank  (construido una sola vez en CPU, luego sube a GPU)
# ──────────────────────────────────────────────────────────────────────────────

def _mel(f): return 2595 * np.log10(1 + f / 700)
def _hz(m):  return 700  * (10 ** (m / 2595) - 1)


def mel_filter_bank(n_filters, N, fs):
    half_n    = N // 2 + 1
    hz_points = _hz(np.linspace(_mel(0), _mel(fs / 2), n_filters + 2))
    bins      = np.floor((N + 1) * hz_points / fs).astype(int)

    fb = np.zeros((n_filters, half_n), dtype=np.float32)
    for i in range(1, n_filters + 1):
        left, center, right = bins[i-1], bins[i], bins[i+1]

        j_up = np.arange(left, center)
        j_up = j_up[j_up < half_n]
        if len(j_up) and center != left:
            fb[i-1, j_up] = (j_up - left) / (center - left)

        j_dn = np.arange(center, right)
        j_dn = j_dn[j_dn < half_n]
        if len(j_dn) and right != center:
            fb[i-1, j_dn] = (right - j_dn) / (right - center)

    return fb   # (n_filters, half_n)  CPU float32


def calcular_deltas(mfcc: np.ndarray, width: int = 5) -> np.ndarray:
    """
    Calcula los coeficientes delta (derivadas temporales) sobre el eje temporal (frames).
    mfcc: np.ndarray de dimensiones (T, D)
    """
    T, D = mfcc.shape
    if T < 3:
        return np.zeros_like(mfcc)

    half_width = width // 2
    denom = 2 * sum(n**2 for n in range(1, half_width + 1))

    # Rellenar bordes repitiendo el primer y último frame
    padded = np.pad(mfcc, ((half_width, half_width), (0, 0)), mode='edge')

    deltas = np.zeros_like(mfcc)
    for n in range(1, half_width + 1):
        deltas += n * (padded[half_width + n : T + half_width + n] - padded[half_width - n : T + half_width - n])

    return deltas / denom


# ──────────────────────────────────────────────────────────────────────────────
# Front-end principal
# ──────────────────────────────────────────────────────────────────────────────

def AcusticFrontEnd(inputSignal, fs=16000):
    # ── Validación ──
    if not isinstance(inputSignal, np.ndarray) or len(inputSignal) == 0:
        return np.array([])

    if inputSignal.ndim > 1:
        inputSignal = np.mean(inputSignal, axis=1)

    # ── Pre-énfasis (CPU, scipy — filtro IIR secuencial) ──
    signal = PreEmphasis(inputSignal, fs).astype(np.float32)

    # ── Windowing (CPU, sin copia extra gracias a stride tricks) ──
    frames_cpu = windowing_cpu(signal, fs)   # (T, W) float32
    if frames_cpu.shape[0] == 0:
        return np.array([])

    N         = frames_cpu.shape[1]
    n_filters = 26
    fb_cpu    = mel_filter_bank(n_filters, N, fs)   # (26, N//2+1) CPU
    yf        = fft(frames_cpu, axis=1)
    power     = np.abs(yf[:, :N // 2 + 1]) ** 2
    mel_e     = power @ fb_cpu.T
    log_m     = np.log(mel_e + 1e-10)
    static_mfcc = dct(log_m, type=2, n=13, norm='ortho', axis=1)

    # Calcular deltas y delta-deltas
    delta = calcular_deltas(static_mfcc)
    delta_delta = calcular_deltas(delta)

    features = np.hstack((static_mfcc, delta, delta_delta))

    # ── CMVN por utterance ────────────────────────────────────────────────────
    # Resta la media y divide por la desviación estándar de cada coeficiente,
    # calculadas sobre todos los frames del utterance. Hace las features
    # robustas a variaciones de canal y nivel de grabación.
    mu    = features.mean(axis=0)
    sigma = features.std(axis=0) + 1e-8   # evitar división por cero
    features = (features - mu) / sigma

    return features