import numpy as np
from scipy.signal import butter, filtfilt

# ── Intentar usar CuPy (GPU); si no está disponible, caer en NumPy (CPU) ──
# ── Intentar usar CuPy (GPU); si no está disponible, caer en NumPy (CPU) ──
# Se captura Exception (no solo ImportError) para manejar el fallo de DLLs
# de CUDA en procesos hijos de multiprocessing en Windows (OSError/DLL error).
try:
    import cupy as cp
    from cupyx.scipy.fft import fft as cu_fft, dct as cu_dct
    # Verificar que el dispositivo realmente responde antes de declarar éxito
    cp.cuda.runtime.getDeviceCount()
    CUDA_AVAILABLE = True
    print("[AcusticFrontEnd] Usando GPU (CuPy)")
except Exception:
    cp = np
    from scipy.fft import fft as cu_fft, dct as cu_dct
    CUDA_AVAILABLE = False
    print("[AcusticFrontEnd] CuPy no disponible, usando CPU (NumPy)")


# ──────────────────────────────────────────────────────────────────────────────
# Pre-énfasis  (scipy en CPU — filtro IIR, no paralelizable en GPU)
# ──────────────────────────────────────────────────────────────────────────────

def PreEmphasis(inputSignal, fs):
    if inputSignal.ndim > 1:
        data = np.mean(inputSignal, axis=1)
    else:
        data = inputSignal.copy()

    nyquist     = 0.5 * fs
    normal_high = min(0.99, 3400 / nyquist)
    normal_low  = 300 / nyquist

    b, a = butter(1, [normal_low, normal_high], btype='band')
    return filtfilt(b, a, data)          # ndarray CPU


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

    if CUDA_AVAILABLE:
        # ────────────────────────────────────────────────
        # TODO GPU
        # ────────────────────────────────────────────────

        # 1. Subir a GPU en una sola transferencia
        frames = cp.asarray(frames_cpu)   # (T, W)
        fb     = cp.asarray(fb_cpu)       # (26, N//2+1)

        # 2. FFT de TODOS los frames en paralelo en la GPU
        yf    = cu_fft(frames, axis=1)             # (T, W) complejo
        power = cp.abs(yf[:, :N // 2 + 1]) ** 2   # (T, N//2+1)

        # 3. Mel filterbank — un matmul en GPU
        mel_energy = power @ fb.T                  # (T, 26)
        log_mel    = cp.log(mel_energy + 1e-10)    # (T, 26)

        # 4. DCT de TODOS los frames en paralelo en la GPU
        mfccs_gpu = cu_dct(log_mel, type=2, n=13, norm='ortho', axis=1)   # (T, 13)

        # 5. Bajar resultado a CPU (el entrenamiento espera ndarray)
        return cp.asnumpy(mfccs_gpu)

    else:
        # ────────────────────────────────────────────────
        # Ruta CPU vectorizada (fallback sin GPU)
        # ────────────────────────────────────────────────
        from scipy.fft import fft, dct
        yf        = fft(frames_cpu, axis=1)
        power     = np.abs(yf[:, :N // 2 + 1]) ** 2
        mel_e     = power @ fb_cpu.T
        log_m     = np.log(mel_e + 1e-10)
        return dct(log_m, type=2, n=13, norm='ortho', axis=1)