import math
import pickle
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from AcusticFrontEnd import AcusticFrontEnd
from pathlib import Path
import csv
import librosa
import ast
from multiprocessing import Pool, cpu_count, Queue, Process
import threading
import queue

# ── PyTorch para operaciones matriciales en GPU ──
try:
    import torch
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    GPU_AVAILABLE = torch.cuda.is_available()
    print(f"[Entrenamiento] PyTorch usando: {DEVICE}")
    if GPU_AVAILABLE:
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
except ImportError:
    torch         = None
    DEVICE        = None
    GPU_AVAILABLE = False
    print("[Entrenamiento] PyTorch no disponible, usando NumPy CPU")

# ── Tamaños de batch ajustables ──────────────────────────────────────────────
# GPU_BATCH_SIZE : cuántos audios procesa la GPU en paralelo por ronda.
#                  Sube si tienes mucha VRAM, baja si hay OOM.
# CPU_BATCH_SIZE : cuántos audios procesa el pool de CPU por ronda.
#                  Sube si tienes muchos núcleos disponibles.
GPU_BATCH_SIZE = 712
CPU_BATCH_SIZE = 600


# ──────────────────────────────────────────────────────────────────────────────
# Helpers de tensores
# ──────────────────────────────────────────────────────────────────────────────

def _to_tensor(x, device=None):
    dev = device or DEVICE
    if torch is None:
        return x
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x.astype(np.float32)).to(dev)
    return torch.tensor(x, dtype=torch.float32, device=dev)


def _to_numpy(x):
    if torch is None or isinstance(x, np.ndarray):
        return x
    return x.detach().cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# Núcleo HMM puro NumPy — corre en workers CPU
# ──────────────────────────────────────────────────────────────────────────────

def _hmm_numpy(mfccs, pi, A, means, vars_):
    """Forward + Backward + gamma en NumPy (sin PyTorch)."""
    T = len(mfccs)
    N = len(means)
    means_a = np.array(means)
    vars_a  = np.maximum(np.array(vars_), 1e-6)

    # Emisión vectorizada
    diff  = mfccs[:, np.newaxis, :] - means_a[np.newaxis, :, :]
    log_b = -0.5 * (np.log(2 * np.pi * vars_a) + diff**2 / vars_a)
    log_B = log_b.sum(axis=2)
    B     = np.maximum(np.exp(np.clip(log_B, -700, 0)), 1e-200)   # (T, N)

    A_n = np.array(A)

    # Forward
    alpha  = np.zeros((T, N))
    scales = np.zeros(T)
    alpha[0]  = np.array(pi) * B[0]
    scales[0] = max(alpha[0].sum(), 1e-100)
    alpha[0] /= scales[0]
    for t in range(1, T):
        alpha[t]  = (alpha[t-1] @ A_n) * B[t]
        scales[t] = max(alpha[t].sum(), 1e-30)
        alpha[t] /= scales[t]

    # Backward
    beta      = np.zeros((T, N))
    beta[T-1] = 1.0 / max(scales[T-1], 1e-30)
    for t in range(T-2, -1, -1):
        beta[t] = (A_n * (B[t+1] * beta[t+1])).sum(axis=1) \
                  / max(scales[t], 1e-30)

    # Gamma normalizado
    gamma_raw = alpha * beta
    gamma_sum = gamma_raw.sum(axis=1, keepdims=True)
    gamma     = gamma_raw / np.maximum(gamma_sum, 1e-30)
    return gamma


def _acumular_numpy(mfccs, gamma, secuencia, s_means,
                    fonemas_unicos, dimensiones_mfcc):
    acum_means = {f: np.zeros((3, dimensiones_mfcc)) for f in fonemas_unicos}
    acum_vars  = {f: np.zeros((3, dimensiones_mfcc)) for f in fonemas_unicos}
    acum_den   = {f: np.zeros((3, 1))               for f in fonemas_unicos}
    s_means_a  = np.array(s_means)

    for idx_f, f in enumerate(secuencia):
        for s in range(3):
            idx_super = idx_f * 3 + s
            g_col     = gamma[:, idx_super]
            acum_means[f][s] += (g_col[:, np.newaxis] * mfccs).sum(axis=0)
            diff              = mfccs - s_means_a[idx_super]
            acum_vars[f][s]  += (g_col[:, np.newaxis] * diff**2).sum(axis=0)
            acum_den[f][s]   += g_col.sum()

    return acum_means, acum_vars, acum_den


# ──────────────────────────────────────────────────────────────────────────────
# Worker CPU — procesa UN audio completo (F/B + acumulación) en NumPy
# Se ejecuta en un proceso separado del Pool.
# ──────────────────────────────────────────────────────────────────────────────

def _worker_cpu_fb(args):
    """
    Recibe un audio ya cargado (mfccs + secuencia + modelo snapshot)
    y devuelve los acumuladores parciales como ndarrays planos para
    poder serializarlos a través de la cola de multiprocessing.
    """
    idx_audio, mfccs, secuencia, inventario_snap, \
        fonemas_unicos, dimensiones_mfcc, total_audios = args

    s_means, s_vars, s_A = _concatenar_modelos_numpy(secuencia, inventario_snap)
    n_estados = len(s_means)
    pi        = np.zeros(n_estados)
    pi[0]     = 1.0

    gamma = _hmm_numpy(mfccs, pi, s_A, s_means, s_vars)

    r_means, r_vars, r_den = _acumular_numpy(
        mfccs, gamma, secuencia, s_means,
        fonemas_unicos, dimensiones_mfcc
    )
    print(f"  [CPU] [{idx_audio+1}/{total_audios}] fonemas={len(secuencia)}")
    return r_means, r_vars, r_den


def _concatenar_modelos_numpy(secuencia_fonemas, inventario_hmms):
    """Versión pura NumPy de concatenar_modelos (para pickling en workers)."""
    super_means  = []
    super_vars   = []
    n_fonemas    = len(secuencia_fonemas)
    total_states = n_fonemas * 3
    super_A      = np.zeros((total_states, total_states))

    for idx, f in enumerate(secuencia_fonemas):
        hmm_f = inventario_hmms[f]
        super_means.extend(hmm_f['means'])
        super_vars.extend(hmm_f['vars'])
        offset = idx * 3
        super_A[offset:offset+3, offset:offset+3] = np.array(hmm_f['trans'])
        if idx < n_fonemas - 1:
            super_A[offset+2, offset+3] = 0.5
            super_A[offset+2, offset+2] = 0.5

    return super_means, super_vars, super_A.tolist()


# ──────────────────────────────────────────────────────────────────────────────
# Núcleo HMM GPU — procesa UN audio en PyTorch
# ──────────────────────────────────────────────────────────────────────────────

def _hmm_gpu(mfccs, pi, A, means, vars_, device):
    T = len(mfccs)
    N = len(means)

    obs_t   = _to_tensor(np.array(mfccs),         device)
    means_t = _to_tensor(np.array(means),          device)
    vars_t  = torch.clamp(_to_tensor(np.array(vars_), device), min=1e-6)
    A_t     = _to_tensor(np.array(A),              device)
    pi_t    = _to_tensor(np.array(pi),             device)

    # Emisión
    diff  = obs_t.unsqueeze(1) - means_t.unsqueeze(0)
    log_b = -0.5 * (torch.log(2 * math.pi * vars_t) + diff**2 / vars_t)
    log_B = log_b.sum(dim=2)
    B     = torch.clamp(torch.exp(torch.clamp(log_B, min=-700, max=0)), min=1e-200)

    # Forward
    alpha  = torch.zeros((T, N), device=device)
    scales = torch.zeros(T,      device=device)
    alpha[0]  = pi_t * B[0]
    scales[0] = alpha[0].sum().clamp(min=1e-100)
    alpha[0] /= scales[0]
    for t in range(1, T):
        alpha[t]  = (alpha[t-1] @ A_t) * B[t]
        scales[t] = alpha[t].sum().clamp(min=1e-30)
        alpha[t] /= scales[t]

    # Backward
    beta      = torch.zeros((T, N), device=device)
    beta[T-1] = 1.0 / scales[T-1].clamp(min=1e-30)
    for t in range(T-2, -1, -1):
        beta[t] = (A_t * (B[t+1] * beta[t+1])).sum(dim=1) \
                  / scales[t].clamp(min=1e-30)

    # Gamma normalizado
    gamma_raw = alpha * beta
    gamma_sum = gamma_raw.sum(dim=1, keepdim=True)
    gamma     = gamma_raw / torch.clamp(gamma_sum, min=1e-30)
    return _to_numpy(gamma)


def _acumular_gpu_tensor(mfccs, gamma, secuencia, s_means,
                         fonemas_unicos, dimensiones_mfcc, device):
    acum_means = {f: np.zeros((3, dimensiones_mfcc)) for f in fonemas_unicos}
    acum_vars  = {f: np.zeros((3, dimensiones_mfcc)) for f in fonemas_unicos}
    acum_den   = {f: np.zeros((3, 1))               for f in fonemas_unicos}

    mfccs_t   = _to_tensor(mfccs,              device)
    gamma_t   = _to_tensor(gamma,              device)
    s_means_t = _to_tensor(np.array(s_means), device)

    for idx_f, f in enumerate(secuencia):
        for s in range(3):
            idx_super = idx_f * 3 + s
            g_col     = gamma_t[:, idx_super]
            acum_means[f][s] += _to_numpy((g_col.unsqueeze(1) * mfccs_t).sum(dim=0))
            diff = mfccs_t - s_means_t[idx_super]
            acum_vars[f][s]  += _to_numpy((g_col.unsqueeze(1) * diff**2).sum(dim=0))
            acum_den[f][s]   += _to_numpy(g_col.sum())

    return acum_means, acum_vars, acum_den


# ──────────────────────────────────────────────────────────────────────────────
# Procesador GPU — hilo dedicado que drena la cola GPU_BATCH a BATCH_SIZE
# audios a la vez. Corre en el hilo principal para tener acceso directo
# al contexto CUDA (PyTorch requiere que GPU ops ocurran en el mismo hilo
# que creó el contexto, o en hilos con contexto propio).
# ──────────────────────────────────────────────────────────────────────────────

def _procesar_batch_gpu(batch, inventario_snap, fonemas_unicos,
                        dimensiones_mfcc, total_audios, device):
    """
    batch : lista de (idx_audio, mfccs, secuencia)
    Devuelve lista de (r_means, r_vars, r_den).
    """
    resultados = []
    for idx_audio, mfccs, secuencia in batch:
        s_means, s_vars, s_A = _concatenar_modelos_numpy(secuencia, inventario_snap)
        n_estados = len(s_means)
        pi        = np.zeros(n_estados)
        pi[0]     = 1.0

        gamma = _hmm_gpu(mfccs, pi, s_A, s_means, s_vars, device)

        r_means, r_vars, r_den = _acumular_gpu_tensor(
            mfccs, gamma, secuencia, s_means,
            fonemas_unicos, dimensiones_mfcc, device
        )
        print(f"  [GPU] [{idx_audio+1}/{total_audios}] fonemas={len(secuencia)}")
        resultados.append((r_means, r_vars, r_den))

    return resultados


# ──────────────────────────────────────────────────────────────────────────────
# Concatenación de modelos (versión original, para uso interno)
# ──────────────────────────────────────────────────────────────────────────────

def concatenar_modelos(secuencia_fonemas, inventario_hmms):
    return _concatenar_modelos_numpy(secuencia_fonemas, inventario_hmms)


# ──────────────────────────────────────────────────────────────────────────────
# Worker: carga audio + extrae MFCCs  (FASE 1 — sin cambios)
# ──────────────────────────────────────────────────────────────────────────────

def _cargar_audio(args):
    idx, archivo_mp3, texto, carpeta_audios, total_audios = args
    ruta = Path(carpeta_audios) / archivo_mp3
    print(f"  Cargando [{idx+1}/{total_audios}]: {ruta}")
    if not ruta.exists():
        return idx, None, None
    try:
        audio, _ = librosa.load(str(ruta), sr=16000)
        mfccs    = AcusticFrontEnd(audio)
        if len(mfccs) == 0:
            return idx, None, None
        return idx, mfccs, texto
    except Exception as e:
        print(f"Error {ruta}: {e}")
        return idx, None, None


# ──────────────────────────────────────────────────────────────────────────────
# Mezcla de acumuladores parciales en el dict global
# ──────────────────────────────────────────────────────────────────────────────

def _merge(acum_means, acum_vars, acum_den,
           r_means, r_vars, r_den, fonemas_unicos):
    for f in fonemas_unicos:
        acum_means[f] += r_means[f]
        acum_vars[f]  += r_vars[f]
        acum_den[f]   += r_den[f]


# ──────────────────────────────────────────────────────────────────────────────
# Visualización
# ──────────────────────────────────────────────────────────────────────────────

def graficar_modelo(ruta_pkl, fonemas_a_comparar=['A', 'SIL']):
    try:
        with open(ruta_pkl, 'rb') as f:
            inventario = pickle.load(f)
    except FileNotFoundError:
        print("No se encontró el archivo .pkl")
        return

    fig, axes = plt.subplots(len(fonemas_a_comparar), 1, figsize=(10, 8))
    if len(fonemas_a_comparar) == 1:
        axes = [axes]

    for i, f_name in enumerate(fonemas_a_comparar):
        if f_name in inventario:
            data = np.array(inventario[f_name]['means'])
            im   = axes[i].imshow(data, aspect='auto', cmap='viridis')
            axes[i].set_title(f"Huella Acústica: {f_name}")
            axes[i].set_ylabel("Estados")
            axes[i].set_xlabel("Coeficientes MFCC")
            fig.colorbar(im, ax=axes[i], label='Amplitud')
        else:
            axes[i].text(0.5, 0.5, f"{f_name} no encontrado",
                         ha='center', va='center')

    plt.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# Entrenamiento
# ──────────────────────────────────────────────────────────────────────────────

def Entrenamiento():
    dimensiones_mfcc = 13

    archivo        = "./ds/cv-corpus-25.0-2026-03-09/es/train.tsv"
    carpeta_audios = Path("./ds/cv-corpus-25.0-2026-03-09/es/clips")

    metadata = pd.read_csv(
        archivo, sep='\t',
        usecols=['path', 'sentence'],
        quoting=csv.QUOTE_NONE,
        on_bad_lines='skip'
    )
    MAX_LENGTH = 50000
    metadata   = metadata.head(MAX_LENGTH)
    total_audios = len(metadata)
    print(f"Total audios: {total_audios}")

    # ── Lexicon ──
    lex_df  = pd.read_csv("lexicon.csv")
    lexicon = {
        row['texto']: ast.literal_eval(row['fonemas'])
        for _, row in lex_df.iterrows()
    }

    fonemas_unicos = [
        'A', 'B', 'CH', 'D', 'E',
        'F', 'G', 'I', 'J', 'K',
        'L', 'LL', 'M', 'N', 'NH',
        'O', 'P', 'R', 'RR', 'S',
        'T', 'U', 'V', 'Y', 'SIL'
    ]

    # ── Inicialización HMM ──
    inventario = {
        f: {
            'means': np.zeros((3, dimensiones_mfcc)),
            'vars':  np.ones((3, dimensiones_mfcc)),
            'trans': np.array([
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.5],
                [0.0, 0.0, 1.0]
            ])
        }
        for f in fonemas_unicos
    }

    # Workers I/O (Fase 1) — sin cambios
    n_io_workers = max(1, cpu_count() - 1)
    # Workers HMM CPU (Fase 2)
    # Reservamos 1-2 núcleos para el hilo GPU y el proceso principal
    n_hmm_workers = max(1, cpu_count() - 2)

    print(f"Workers I/O      : {n_io_workers}")
    print(f"Workers HMM CPU  : {n_hmm_workers}  (batch={CPU_BATCH_SIZE})")
    print(f"HMM GPU          : {'sí' if GPU_AVAILABLE else 'no'}  (batch={GPU_BATCH_SIZE})")

    for iteration in range(15):
        print(f"\n{'='*60}")
        print(f"Iteración {iteration}")
        print(f"{'='*60}")

        acum_means = {f: np.zeros((3, dimensiones_mfcc)) for f in fonemas_unicos}
        acum_vars  = {f: np.zeros((3, dimensiones_mfcc)) for f in fonemas_unicos}
        acum_den   = {f: np.zeros((3, 1))               for f in fonemas_unicos}

        # ─────────────────────────────────────────────────────────
        # FASE 1: carga de audios en paralelo (CPU, I/O-bound)
        # SIN CAMBIOS respecto a la versión anterior.
        # ─────────────────────────────────────────────────────────
        tareas_io = [
            (idx, row['path'], row['sentence'],
             str(carpeta_audios), total_audios)
            for idx, row in metadata.iterrows()
        ]

        print("Cargando audios en paralelo...")
        with Pool(processes=n_io_workers) as pool:
            resultados_io = pool.map(_cargar_audio, tareas_io)

        # ─────────────────────────────────────────────────────────
        # Preparar lista de trabajos válidos con fonemas resueltos
        # ─────────────────────────────────────────────────────────
        trabajos = []
        for idx_audio, mfccs, texto in resultados_io:
            if mfccs is None or texto is None:
                continue
            secuencia = []
            for palabra in str(texto).upper().split():
                if palabra in lexicon:
                    secuencia.extend(lexicon[palabra])
            secuencia = [
                f.strip() for f in secuencia
                if f.strip() and f.strip() in fonemas_unicos
            ]
            if not secuencia:
                continue
            trabajos.append((idx_audio, mfccs, secuencia))

        # ─────────────────────────────────────────────────────────
        # FASE 2 — Iteración 0: Bootstrap exclusivo (CPU, sin F/B)
        # ─────────────────────────────────────────────────────────
        if iteration == 0:
            print("Bootstrap (alineación uniforme)...")
            for idx_audio, mfccs, secuencia in trabajos:
                total_frames  = len(mfccs)
                total_estados = len(secuencia) * 3
                if total_estados == 0:
                    continue
                fps = max(total_frames // total_estados, 1)

                for idx_f, f in enumerate(secuencia):
                    for s in range(3):
                        idx_g  = idx_f * 3 + s
                        inicio = idx_g * fps
                        fin    = (total_frames
                                  if idx_g == total_estados - 1
                                  else inicio + fps)
                        pedazo = mfccs[inicio:fin]
                        if len(pedazo) > 0:
                            acum_means[f][s] += pedazo.sum(axis=0)
                            acum_den[f][s]   += len(pedazo)
                            mean_est = pedazo.mean(axis=0)
                            acum_vars[f][s] += ((pedazo - mean_est) ** 2).sum(axis=0)

                print(f"  [Bootstrap] [{idx_audio+1}/{total_audios}] fonemas={len(secuencia)}")

        else:
            # ─────────────────────────────────────────────────────
            # FASE 2 — Iteración 1+: Forward/Backward con doble
            # batch paralelo CPU + GPU simultáneos.
            #
            # Estrategia:
            #   • Los trabajos se dividen en dos colas intercaladas:
            #     - cola_gpu : índices pares   → procesados en GPU
            #     - cola_cpu : índices impares → procesados en CPU
            #     (Si no hay GPU, todos van a CPU.)
            #   • El hilo principal drena la cola GPU en rondas de
            #     GPU_BATCH_SIZE mientras el Pool de CPU procesa su
            #     propia cola en paralelo.
            #   • Se usa un hilo secundario (threading.Thread) para
            #     lanzar el Pool CPU sin bloquear el hilo GPU.
            #   • Al terminar ambos se mezclan los acumuladores.
            #
            # Por qué threading y no multiprocessing para la GPU:
            #   PyTorch CUDA requiere que las operaciones ocurran en
            #   un contexto con el mismo dispositivo CUDA. Usar un
            #   Process separado obliga a re-inicializar el contexto
            #   CUDA, lo que es lento y propenso a errores. Un Thread
            #   comparte el contexto del proceso principal.
            # ─────────────────────────────────────────────────────

            print("Forward/Backward con doble batch CPU+GPU...")

            # Snapshot del inventario (serializable para los workers)
            inventario_snap = {
                f: {
                    'means': inventario[f]['means'].copy(),
                    'vars':  inventario[f]['vars'].copy(),
                    'trans': inventario[f]['trans'].copy()
                }
                for f in fonemas_unicos
            }

            if GPU_AVAILABLE:
                # Repartir: pares → GPU, impares → CPU
                 cola_gpu = [t for i, t in enumerate(trabajos) if i % 2 == 0]
                 cola_cpu = [t for i, t in enumerate(trabajos) if i % 2 != 0]
            else:
                # Sin GPU: todo a CPU
                cola_gpu = []
                cola_cpu = trabajos

            # Resultados parciales (listas thread-safe por separado)
            resultados_gpu = []
            resultados_cpu = []
            lock_cpu       = threading.Lock()

            # ── Función que corre el Pool CPU en un hilo secundario ──
            def _run_cpu_pool():
                if not cola_cpu:
                    return
                # Armar tareas para el worker
                tareas_cpu = [
                    (idx_audio, mfccs, secuencia,
                     inventario_snap, fonemas_unicos,
                     dimensiones_mfcc, total_audios)
                    for idx_audio, mfccs, secuencia in cola_cpu
                ]
                # Procesar en sub-batches de CPU_BATCH_SIZE
                with Pool(processes=n_hmm_workers) as cpu_pool:
                    for i in range(0, len(tareas_cpu), CPU_BATCH_SIZE):
                        sub = tareas_cpu[i:i + CPU_BATCH_SIZE]
                        parciales = cpu_pool.map(_worker_cpu_fb, sub)
                        with lock_cpu:
                            resultados_cpu.extend(parciales)

            # Lanzar CPU en hilo paralelo
            hilo_cpu = threading.Thread(target=_run_cpu_pool, daemon=True)
            hilo_cpu.start()

            # ── GPU corre en el hilo principal en rondas de GPU_BATCH_SIZE ──
            if GPU_AVAILABLE and cola_gpu:
                for i in range(0, len(cola_gpu), GPU_BATCH_SIZE):
                    batch = cola_gpu[i:i + GPU_BATCH_SIZE]
                    parciales_gpu = _procesar_batch_gpu(
                        batch, inventario_snap,
                        fonemas_unicos, dimensiones_mfcc,
                        total_audios, DEVICE
                    )
                    resultados_gpu.extend(parciales_gpu)

            # Esperar a que CPU termine
            hilo_cpu.join()

            # ── Mezclar todos los acumuladores parciales ──
            for r_means, r_vars, r_den in resultados_gpu + resultados_cpu:
                _merge(acum_means, acum_vars, acum_den,
                       r_means, r_vars, r_den, fonemas_unicos)

            print(f"  Procesados: {len(resultados_gpu)} GPU + {len(resultados_cpu)} CPU")

        # ── Actualización global de parámetros ──
        for f in fonemas_unicos:
            for s in range(3):
                if acum_den[f][s] > 1e-6:
                    inventario[f]['means'][s] = (
                        acum_means[f][s] / acum_den[f][s])
                    inventario[f]['vars'][s] = np.maximum(
                        acum_vars[f][s] / acum_den[f][s], 1e-4)

        # Checkpoint por iteración
        with open(f"inventario_iter{iteration}.pkl", 'wb') as fh:
            pickle.dump(inventario, fh)
        print(f"Checkpoint guardado: inventario_iter{iteration}.pkl")
        print(f"  [Diagnóstico] means['A'][0] = {inventario['A']['means'][0]}")

    print("\nEntrenamiento finalizado")
    return inventario