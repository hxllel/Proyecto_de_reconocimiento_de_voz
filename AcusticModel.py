import math
import pickle
import re
import unicodedata
import numpy as np
import pandas as pd
from pathlib import Path
import csv
import soundfile as sf
import librosa
import ast
from multiprocessing import Pool, cpu_count

# ── PyTorch y detección de CUDA ──
try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
    DEVICE = torch.device("cuda" if GPU_AVAILABLE else "cpu")
    if GPU_AVAILABLE:
        print(f"[AcousticModel] PyTorch CUDA disponible: {torch.cuda.get_device_name(0)}")
    else:
        print("[AcousticModel] PyTorch instalado pero CUDA no está disponible (usando CPU)")
except ImportError:
    torch = None
    GPU_AVAILABLE = False
    DEVICE = None
    print("[AcousticModel] PyTorch no instalado (usando CPU)")

# ─────────────────────────────────────────────────────────────────────────────
# Configuración
# ─────────────────────────────────────────────────────────────────────────────
CPU_BATCH_SIZE     = 16
CONVERGENCIA_UMBRAL = 0.01   # early stopping: delta norma de means
N_MIX              = 8       # número de mezclas gaussianas por estado HMM

# VAD — detección de voz por energía de frame
# Ajustar VAD_PERCENTIL si el corpus es muy ruidoso (subir) o muy limpio (bajar)
VAD_PERCENTIL      = 20      # frames por debajo del percentil P → silencio
VAD_MIN_HABLA_MS   = 80      # segmento de habla mínimo en ms
VAD_MIN_SIL_MS     = 40      # silencio mínimo entre palabras en ms
SR                 = 16_000  # sample rate
HOP_MS             = 10      # ms por frame MFCC (debe coincidir con AcusticFrontEnd)
HOP_FRAMES         = 1       # 1 frame = HOP_MS ms


# ─────────────────────────────────────────────────────────────────────────────
# Normalización de texto
# ─────────────────────────────────────────────────────────────────────────────

def normalizar_texto(texto: str) -> str:
    """
    Función unificada para Lexicon.py, AcusticModel.py y Viterbi.py.
    Conserva acentos (relevantes fonémicamente: sí ≠ si).
    Elimina todo lo que no sea letra española ni espacio.
    """
    if not isinstance(texto, str):
        return ""
    texto = unicodedata.normalize("NFC", texto)
    texto = texto.upper()
    texto = re.sub(r"[^A-ZÁÉÍÓÚÜÑ\s]", "", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


def construir_lexico(ruta_csv: str, fonemas_validos: set) -> dict:
    """
    Carga el léxico normalizando claves y filtrando fonemas inválidos.
    Dos pasadas: primero entradas limpias (prioridad), luego sucias normalizadas.
    """
    lex_df = pd.read_csv(ruta_csv)
    lexico = {}

    for _, row in lex_df.iterrows():
        clave_orig = str(row['texto']).upper()
        if clave_orig == normalizar_texto(clave_orig):
            try:
                fons = ast.literal_eval(row['fonemas'])
            except Exception:
                continue
            fons_ok = [f for f in fons if f in fonemas_validos]
            if fons_ok:
                lexico[clave_orig] = fons_ok

    for _, row in lex_df.iterrows():
        clave_norm = normalizar_texto(str(row['texto']))
        if not clave_norm or clave_norm in lexico:
            continue
        try:
            fons = ast.literal_eval(row['fonemas'])
        except Exception:
            continue
        fons_ok = [f for f in fons if f in fonemas_validos]
        if fons_ok:
            lexico[clave_norm] = fons_ok

    return lexico


def texto_a_secuencia(texto: str, lexico: dict, fonemas_validos: set) -> list:
    secuencia = []
    for palabra in str(texto).upper().split():
        palabra_norm = normalizar_texto(palabra)
        if palabra_norm in lexico:
            secuencia.extend(lexico[palabra_norm])
    return [f for f in secuencia if f in fonemas_validos]


# ─────────────────────────────────────────────────────────────────────────────
# VAD — Voice Activity Detection por energía de frame
#
# Cómo funciona:
#   1. Calcula la energía RMS de cada frame MFCC (coeficiente 0 ≈ log-energía)
#   2. Umbral = percentil P de la distribución de energías del audio
#   3. Frames bajo el umbral → silencio; sobre el umbral → habla
#   4. Aplica suavizado mínimo: segmentos de habla/silencio muy cortos
#      se fusionan con su vecino para evitar fragmentación excesiva
#
# Por qué es importante para el entrenamiento:
#   - SIL recibe frames de pausas reales → aprende la distribución del silencio
#   - Los fonemas reciben frames limpios de habla → mejor alineación Baum-Welch
#   - Reduce la longitud efectiva del HMM concatenado → menos overflow numérico
# ─────────────────────────────────────────────────────────────────────────────

def _vad_segmentar(mfccs: np.ndarray) -> list[tuple[int, int, bool]]:
    """
    Segmenta una secuencia de MFCCs en regiones de habla y silencio.

    Parámetros
    ----------
    mfccs : (T, D)  — coeficientes MFCC, D >= 1

    Retorna
    -------
    Lista de (inicio, fin, es_habla) donde inicio:fin son índices de frame.
    Los segmentos son contiguos y cubren [0, T).

    Por qué norma L2 en vez de coeficiente 0:
      El coef 0 es log-energía solo si el frontend usa DCT estándar sin
      normalización de cepstrum. La norma L2 del vector completo es
      siempre un proxy robusto de la energía total del frame.
    """
    T = len(mfccs)
    if T == 0:
        return []

    # Energía = norma L2 del vector MFCC completo (robusto entre frontends)
    energia  = np.linalg.norm(mfccs, axis=1).astype(np.float64)
    umbral   = np.percentile(energia, VAD_PERCENTIL)
    es_habla = energia > umbral

    min_h = max(1, int(VAD_MIN_HABLA_MS / HOP_MS))
    min_s = max(1, int(VAD_MIN_SIL_MS   / HOP_MS))

    # Construir segmentos crudos
    segs   = []
    inicio = 0
    estado = bool(es_habla[0])
    for t in range(1, T):
        if bool(es_habla[t]) != estado:
            segs.append([inicio, t, estado])
            inicio, estado = t, bool(es_habla[t])
    segs.append([inicio, T, estado])

    # Suavizado bidireccional: segmentos cortos se absorben en su vecino anterior
    cambiado = True
    while cambiado and len(segs) > 1:
        cambiado, nuevos = False, [segs[0]]
        for seg in segs[1:]:
            ini, fin, habla = seg
            if (fin - ini) < (min_h if habla else min_s):
                nuevos[-1][1] = fin   # absorber en anterior
                cambiado = True
            else:
                nuevos.append(seg)
        segs = nuevos
    # Caso borde: primer segmento corto sin anterior → fusionar con el segundo
    if len(segs) > 1:
        ini, fin, habla = segs[0]
        if (fin - ini) < (min_h if habla else min_s):
            segs[1][0] = ini
            segs = segs[1:]

    return [(s[0], s[1], s[2]) for s in segs]


def _extraer_segmentos_habla(mfccs: np.ndarray,
                              sil_frames: int = 3
                              ) -> list[np.ndarray]:
    """
    Devuelve lista de arrays MFCC, uno por segmento de habla.
    Añade `sil_frames` frames de contexto silencioso antes y después
    para que el HMM de SIL tenga ejemplos reales en cada segmento.
    """
    T = len(mfccs)
    segs = _vad_segmentar(mfccs)
    resultado = []
    for ini, fin, es_habla in segs:
        if not es_habla:
            continue
        # Añadir contexto de silencio
        ini_ctx = max(0, ini - sil_frames)
        fin_ctx = min(T, fin + sil_frames)
        resultado.append(mfccs[ini_ctx:fin_ctx])
    # Si el VAD no encontró ningún segmento de habla, devolver todo el audio
    return resultado if resultado else [mfccs]


def _sil_frames_de(mfccs: np.ndarray) -> np.ndarray | None:
    """
    Devuelve los frames de silencio del audio (para acumular estadísticas de SIL).
    """
    segs = _vad_segmentar(mfccs)
    sil_segs = [mfccs[ini:fin] for ini, fin, habla in segs if not habla]
    if not sil_segs:
        return None
    return np.concatenate(sil_segs, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# HMM — concatenación de modelos
# ─────────────────────────────────────────────────────────────────────────────

def _concatenar_modelos(secuencia_fonemas, inventario_hmms):
    """
    Concatena modelos GMM-HMM. Cada estado tiene N_MIX mezclas gaussianas.
    Retorna listas de (weights, means, vars) por estado y la matriz de transición.
    """
    super_weights = []  # lista de arrays (N_MIX,)
    super_means   = []  # lista de arrays (N_MIX, D)
    super_vars    = []  # lista de arrays (N_MIX, D)
    n_fonemas     = len(secuencia_fonemas)
    total_states  = n_fonemas * 3
    super_A       = np.zeros((total_states, total_states))

    for idx, f in enumerate(secuencia_fonemas):
        hmm_f = inventario_hmms[f]
        for s in range(3):
            super_weights.append(np.array(hmm_f['weights'][s], dtype=np.float64))
            super_means.append(np.array(hmm_f['means'][s],   dtype=np.float64))
            super_vars.append(np.array(hmm_f['vars'][s],     dtype=np.float64))
        offset = idx * 3
        super_A[offset:offset+3, offset:offset+3] = np.array(hmm_f['trans'])
        if idx < n_fonemas - 1:
            super_A[offset+2, offset+3] = 0.5
            super_A[offset+2, offset+2] = 0.5

    return super_weights, super_means, super_vars, super_A.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# HMM — Forward + Backward + Gamma
# ─────────────────────────────────────────────────────────────────────────────

def _gmm_log_emission(obs, weights_list, means_list, vars_list):
    """
    Calcula la log-emisión GMM para cada frame y cada estado.
    obs           : (T, D)
    weights_list  : lista de N arrays (K,)   — pesos de mezcla por estado
    means_list    : lista de N arrays (K, D) — medias por estado
    vars_list     : lista de N arrays (K, D) — varianzas por estado
    Retorna log_B : (T, N)  log-probabilidad de emisión por frame y estado
    """
    T = len(obs)
    N = len(weights_list)
    log_B = np.full((T, N), -np.inf)
    for n in range(N):
        w = weights_list[n]                            # (K,)
        m = means_list[n]                              # (K, D)
        v = np.maximum(vars_list[n], 1e-6)             # (K, D)
        # diff: (T, K, D)
        diff = obs[:, np.newaxis, :] - m[np.newaxis, :, :]
        # log-gaussian per component: (T, K)
        log_gauss = -0.5 * (np.sum(np.log(2.0 * np.pi * v), axis=1)
                            + np.sum(diff**2 / v, axis=2))
        # log-mixture: log Σ_k w_k * N(o|m_k, v_k)  via log-sum-exp
        log_wk = np.log(np.maximum(w, 1e-300))         # (K,)
        log_comp = log_gauss + log_wk[np.newaxis, :]   # (T, K)
        max_lc   = log_comp.max(axis=1, keepdims=True)
        log_B[:, n] = (max_lc[:, 0]
                       + np.log(np.sum(np.exp(log_comp - max_lc), axis=1)
                                + 1e-300))
    return log_B


def _hmm_cpu(mfccs, pi, A, weights, means, vars_):
    """
    Forward-Backward con emisión GMM.
    weights/means/vars_: listas de N arrays por estado (ver _gmm_log_emission).
    Retorna gamma (T, N) y también las responsabilidades de mezcla r (T, N, K)
    para el paso-M del GMM.
    """
    T    = len(mfccs)
    N    = len(means)
    A_n  = np.array(A,  dtype=np.float64)
    pi_n = np.array(pi, dtype=np.float64)
    obs  = mfccs.astype(np.float64)

    # ── Emisión GMM (T, N) ────────────────────────────────────────────────────
    log_B = _gmm_log_emission(obs, weights, means, vars_)
    log_B -= log_B.max(axis=1, keepdims=True)
    B     = np.maximum(np.exp(log_B), 1e-300)

    # ── Forward escalado ──────────────────────────────────────────────────────
    alpha     = np.empty((T, N), dtype=np.float64)
    scales    = np.empty(T,      dtype=np.float64)
    alpha[0]  = pi_n * B[0]
    scales[0] = alpha[0].sum() or 1e-300
    alpha[0] /= scales[0]
    for t in range(1, T):
        alpha[t]  = (alpha[t-1] @ A_n) * B[t]
        scales[t] = alpha[t].sum() or 1e-300
        alpha[t] /= scales[t]

    # ── Backward ──────────────────────────────────────────────────────────────
    beta      = np.empty((T, N), dtype=np.float64)
    beta[T-1] = 1.0
    for t in range(T-2, -1, -1):
        raw     = (A_n * (B[t+1] * beta[t+1])).sum(axis=1)
        raw     = np.maximum(raw, 0.0)
        s       = raw.sum() or 1e-300
        beta[t] = raw / s

    # ── Gamma de estado (T, N) ────────────────────────────────────────────────
    gamma_raw = np.maximum(alpha * beta, 0.0)
    row_sum   = np.maximum(gamma_raw.sum(axis=1, keepdims=True), 1e-300)
    gamma     = gamma_raw / row_sum   # (T, N)

    # ── Responsabilidades de mezcla r[t, n, k] ────────────────────────────────
    # r[t,n,k] = gamma[t,n] * posterior_k(o_t | estado n)
    K = len(weights[0])
    r = np.zeros((T, N, K), dtype=np.float64)
    for n in range(N):
        w = weights[n]                              # (K,)
        m = means[n]                                # (K, D)
        v = np.maximum(vars_[n], 1e-6)              # (K, D)
        diff      = obs[:, np.newaxis, :] - m[np.newaxis, :, :]   # (T,K,D)
        log_gauss = -0.5 * (np.sum(np.log(2*np.pi*v), axis=1)
                            + np.sum(diff**2/v, axis=2))           # (T,K)
        log_wk    = np.log(np.maximum(w, 1e-300))                  # (K,)
        log_comp  = log_gauss + log_wk[np.newaxis, :]              # (T,K)
        max_lc    = log_comp.max(axis=1, keepdims=True)
        post      = np.exp(log_comp - max_lc)                      # (T,K)
        post     /= post.sum(axis=1, keepdims=True) + 1e-300       # normalizar
        r[:, n, :] = gamma[:, n:n+1] * post                       # (T,K)

    return gamma, r


# ─────────────────────────────────────────────────────────────────────────────
# Acumulación de estadísticas
# ─────────────────────────────────────────────────────────────────────────────

def _acumular_cpu(mfccs, gamma, r, secuencia, fonemas_unicos, dimensiones_mfcc):
    """
    Acumula estadísticas suficientes para el paso-M del GMM-HMM.
    r : (T, N_super, K)  responsabilidades de mezcla (ya ponderadas por gamma).
    Retorna (loc_wden, loc_sum, loc_sq, loc_den):
      loc_wden[f][s][k] = Σ_t r[t,n,k]                (masa por mezcla)
      loc_sum[f][s][k]  = Σ_t r[t,n,k] * o_t          (1er momento)
      loc_sq[f][s][k]   = Σ_t r[t,n,k] * o_t²         (2do momento)
      loc_den[f][s]     = Σ_t gamma[t,n]               (masa total del estado)
    """
    obs = mfccs.astype(np.float64)    # (T, D)
    K   = r.shape[2]

    loc_wden = {f: np.zeros((3, K))                for f in fonemas_unicos}
    loc_sum  = {f: np.zeros((3, K, dimensiones_mfcc)) for f in fonemas_unicos}
    loc_sq   = {f: np.zeros((3, K, dimensiones_mfcc)) for f in fonemas_unicos}
    loc_den  = {f: np.zeros((3,))                  for f in fonemas_unicos}

    for idx_f, f in enumerate(secuencia):
        for s in range(3):
            n       = idx_f * 3 + s
            rns     = r[:, n, :]                      # (T, K)
            g_col   = gamma[:, n]                     # (T,)
            g_sum   = g_col.sum()
            if g_sum < 1e-300:
                continue
            loc_den[f][s]     += g_sum
            loc_wden[f][s]    += rns.sum(axis=0)      # (K,)
            # (K, D) = r^T @ obs
            loc_sum[f][s]     += rns.T @ obs
            loc_sq[f][s]      += rns.T @ (obs**2)

    return loc_wden, loc_sum, loc_sq, loc_den


# ─────────────────────────────────────────────────────────────────────────────
# Worker CPU — Baum-Welch por SEGMENTO de habla (con VAD)
#
# Diferencia clave respecto a la versión anterior:
#   ANTES: Viterbi/F-B sobre el audio completo (incluye silencios)
#   AHORA: VAD segmenta el audio → F-B por cada segmento de habla
#          SIL recibe frames de silencio reales por separado
#
# Cada segmento tiene su propia secuencia fonémica proporcional a su longitud.
# ─────────────────────────────────────────────────────────────────────────────

def _worker_cpu_fb(args):
    (mfccs, secuencia, inventario_snap, fonemas_unicos, dimensiones_mfcc) = args
    mfccs = np.array(mfccs, dtype=np.float64)
    K = N_MIX

    # Acumuladores GMM
    wden_total = {f: np.zeros((3, K))                   for f in fonemas_unicos}
    sum_total  = {f: np.zeros((3, K, dimensiones_mfcc)) for f in fonemas_unicos}
    sq_total   = {f: np.zeros((3, K, dimensiones_mfcc)) for f in fonemas_unicos}
    den_total  = {f: np.zeros((3,))                     for f in fonemas_unicos}

    # ── Baum-Welch sobre el audio completo (Embedded Training) ───────────────
    sec_completa = ['SIL'] + secuencia + ['SIL']

    s_weights, s_means, s_vars, s_A = _concatenar_modelos(sec_completa, inventario_snap)
    n_estados = len(s_means)
    pi        = np.zeros(n_estados)
    pi[0]     = 1.0

    gamma, r = _hmm_cpu(mfccs, pi, s_A, s_weights, s_means, s_vars)

    loc_wden, loc_sum, loc_sq, loc_d = _acumular_cpu(
        mfccs, gamma, r, sec_completa, fonemas_unicos, dimensiones_mfcc
    )

    for f in fonemas_unicos:
        wden_total[f] += loc_wden[f]
        sum_total[f]  += loc_sum[f]
        sq_total[f]   += loc_sq[f]
        den_total[f]  += loc_d[f]

    return wden_total, sum_total, sq_total, den_total


# ─────────────────────────────────────────────────────────────────────────────
# Funciones HMM en GPU (PyTorch CUDA)
# ─────────────────────────────────────────────────────────────────────────────

def _gmm_log_emission_gpu(obs_t, weights_t, means_t, vars_t):
    """
    Calcula la log-emisión GMM para cada frame y cada estado en GPU usando tensores.
    obs_t     : (T, D)
    weights_t : (N, K)
    means_t   : (N, K, D)
    vars_t    : (N, K, D)
    """
    # obs_t shape: (T, D) -> (T, 1, 1, D)
    diff = obs_t.unsqueeze(1).unsqueeze(2) - means_t.unsqueeze(0)  # (T, N, K, D)
    vars_expanded = vars_t.unsqueeze(0)  # (1, N, K, D)
    
    # log-gaussiana por componente: (T, N, K)
    log_gauss = -0.5 * (
        torch.sum(torch.log(2.0 * math.pi * vars_expanded), dim=-1)
        + torch.sum(diff**2 / vars_expanded, dim=-1)
    )
    
    # log-peso por componente: (1, N, K)
    log_wk = torch.log(torch.clamp(weights_t, min=1e-300)).unsqueeze(0)
    
    log_comp = log_gauss + log_wk  # (T, N, K)
    log_B = torch.logsumexp(log_comp, dim=-1)  # (T, N)
    
    return log_B, log_comp


def _hmm_gpu(obs_t, pi_t, A_t, weights_t, means_t, vars_t):
    """
    Forward-Backward con emisión GMM en GPU.
    """
    T = obs_t.shape[0]
    N = means_t.shape[0]

    # Emisión GMM (T, N)
    log_B, log_comp = _gmm_log_emission_gpu(obs_t, weights_t, means_t, vars_t)
    log_B_scaled = log_B - log_B.max(dim=1, keepdim=True).values
    B = torch.clamp(torch.exp(log_B_scaled), min=1e-300)

    # Forward
    alpha = torch.zeros((T, N), dtype=torch.float64, device=obs_t.device)
    scales = torch.zeros(T, dtype=torch.float64, device=obs_t.device)
    alpha[0] = pi_t * B[0]
    scales[0] = alpha[0].sum().clamp(min=1e-300)
    alpha[0] /= scales[0]
    for t in range(1, T):
        alpha[t] = (alpha[t-1] @ A_t) * B[t]
        scales[t] = alpha[t].sum().clamp(min=1e-300)
        alpha[t] /= scales[t]

    # Backward
    beta = torch.zeros((T, N), dtype=torch.float64, device=obs_t.device)
    beta[T-1] = 1.0
    for t in range(T-2, -1, -1):
        raw = (A_t * (B[t+1] * beta[t+1])).sum(dim=1)
        raw = torch.clamp(raw, min=0.0)
        s = raw.sum().clamp(min=1e-300)
        beta[t] = raw / s

    # Gamma de estado (T, N)
    gamma_raw = torch.clamp(alpha * beta, min=0.0)
    row_sum = torch.clamp(gamma_raw.sum(dim=1, keepdim=True), min=1e-300)
    gamma = gamma_raw / row_sum   # (T, N)

    # Responsabilidades de mezcla r[t, n, k]
    post = torch.softmax(log_comp, dim=-1)
    r = gamma.unsqueeze(-1) * post

    return gamma, r


def _acumular_gpu(obs_t, gamma, r, secuencia, fonemas_unicos, dimensiones_mfcc, device):
    """
    Acumula estadísticas suficientes en GPU y las retorna en CPU (NumPy).
    """
    K = r.shape[2]
    loc_wden = {f: torch.zeros((3, K), dtype=torch.float64, device=device) for f in fonemas_unicos}
    loc_sum  = {f: torch.zeros((3, K, dimensiones_mfcc), dtype=torch.float64, device=device) for f in fonemas_unicos}
    loc_sq   = {f: torch.zeros((3, K, dimensiones_mfcc), dtype=torch.float64, device=device) for f in fonemas_unicos}
    loc_den  = {f: torch.zeros((3,), dtype=torch.float64, device=device) for f in fonemas_unicos}

    obs_sq_t = obs_t ** 2

    for idx_f, f in enumerate(secuencia):
        for s in range(3):
            n = idx_f * 3 + s
            rns = r[:, n, :]        # (T, K)
            g_col = gamma[:, n]     # (T,)
            g_sum = g_col.sum()
            if g_sum < 1e-300:
                continue
            loc_den[f][s]  += g_sum
            loc_wden[f][s] += rns.sum(dim=0)
            loc_sum[f][s]  += torch.mm(rns.t(), obs_t)
            loc_sq[f][s]   += torch.mm(rns.t(), obs_sq_t)

    # Transferir a CPU numpy
    loc_wden_cpu = {f: loc_wden[f].cpu().numpy() for f in fonemas_unicos}
    loc_sum_cpu  = {f: loc_sum[f].cpu().numpy() for f in fonemas_unicos}
    loc_sq_cpu   = {f: loc_sq[f].cpu().numpy() for f in fonemas_unicos}
    loc_den_cpu  = {f: loc_den[f].cpu().numpy() for f in fonemas_unicos}

    return loc_wden_cpu, loc_sum_cpu, loc_sq_cpu, loc_den_cpu


# ─────────────────────────────────────────────────────────────────────────────
# Merge de resultados
# ─────────────────────────────────────────────────────────────────────────────

def _merge_resultados(resultados, fonemas_unicos, dimensiones_mfcc):
    """
    Paso-M del GMM-HMM: combina estadísticas suficientes de todos los audios
    y actualiza pesos, medias y varianzas de cada mezcla.
    """
    K = N_MIX
    total_wden = {f: np.zeros((3, K))                   for f in fonemas_unicos}
    total_sum  = {f: np.zeros((3, K, dimensiones_mfcc)) for f in fonemas_unicos}
    total_sq   = {f: np.zeros((3, K, dimensiones_mfcc)) for f in fonemas_unicos}
    total_den  = {f: np.zeros((3,))                     for f in fonemas_unicos}

    for loc_wden, loc_sum, loc_sq, loc_den in resultados:
        for f in fonemas_unicos:
            total_wden[f] += loc_wden[f]
            total_sum[f]  += loc_sum[f]
            total_sq[f]   += loc_sq[f]
            total_den[f]  += loc_den[f]

    final_weights = {}
    final_means   = {}
    final_vars    = {}
    for f in fonemas_unicos:
        final_weights[f] = np.zeros((3, K))
        final_means[f]   = np.zeros((3, K, dimensiones_mfcc))
        final_vars[f]    = np.full((3, K, dimensiones_mfcc), 1e-4)
        for s in range(3):
            wden = total_wden[f][s]        # (K,)
            den  = total_den[f][s]         # escalar
            if den < 1e-300:
                # sin datos: distribución uniforme, varianza unitaria
                final_weights[f][s] = np.full(K, 1.0 / K)
                continue
            # Pesos normalizados
            w = np.maximum(wden, 1e-300)
            final_weights[f][s] = w / w.sum()
            # Medias y varianzas por mezcla
            for k in range(K):
                if wden[k] > 1e-300:
                    mu_k = total_sum[f][s, k] / wden[k]
                    final_means[f][s, k]  = mu_k
                    final_vars[f][s, k]   = np.maximum(
                        total_sq[f][s, k] / wden[k] - mu_k**2, 1e-4)

    return final_weights, final_means, final_vars


# ─────────────────────────────────────────────────────────────────────────────
# Worker de carga de audio
# ─────────────────────────────────────────────────────────────────────────────

def _cargar_audio(args):
    idx, archivo_mp3, texto, carpeta_audios, total_audios = args
    from AcusticFrontEnd import AcusticFrontEnd
    ruta = Path(carpeta_audios) / archivo_mp3
    print(f"  Cargando [{idx+1}/{total_audios}]: {ruta}")
    if not ruta.exists():
        return idx, None, None
    try:
        

        audio, sr_orig = sf.read(str(ruta))

        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)

        if sr_orig != SR:
            audio = librosa.resample(audio, orig_sr=sr_orig, target_sr=SR)
        mfccs    = AcusticFrontEnd(audio)
        if len(mfccs) == 0:
            return idx, None, None
        return idx, mfccs, texto
    except Exception as e:
        print(f"Error {ruta}: {e}")
        return idx, None, None


# ─────────────────────────────────────────────────────────────────────────────
# Convergencia
# ─────────────────────────────────────────────────────────────────────────────

def _delta_means(inv_anterior, inv_nuevo, fonemas_unicos):
    deltas = []
    for f in fonemas_unicos:
        # Para GMM, comparar la media de mezclas ponderada por sus pesos
        w_new = np.array(inv_nuevo[f]['weights'])      # (3, K)
        m_new = np.array(inv_nuevo[f]['means'])        # (3, K, D)
        m_old = np.array(inv_anterior[f]['means'])     # (3, K, D)
        # Media ponderada por estado: (3, D)
        mu_new = (w_new[:, :, np.newaxis] * m_new).sum(axis=1)
        mu_old = (w_new[:, :, np.newaxis] * m_old).sum(axis=1)
        deltas.append(np.linalg.norm(mu_new - mu_old))
    return float(np.mean(deltas))


# ─────────────────────────────────────────────────────────────────────────────
# Viterbi fonémico con VAD
#
# Diferencia respecto a la versión anterior:
#   ANTES: Viterbi sobre el audio completo
#   AHORA: VAD segmenta → Viterbi por segmento de habla → concatena alineación
#
# Esto es lo que permite reconocer oraciones completas correctamente.
# ─────────────────────────────────────────────────────────────────────────────

def _viterbi_segmento(obs, fonemas, inventario):
    """Viterbi sobre un único segmento de habla con emisión GMM."""
    T         = len(obs)
    N_estados = len(fonemas) * 3

    all_weights, all_means, all_vars = [], [], []
    for f in fonemas:
        for s in range(3):
            all_weights.append(np.array(inventario[f]['weights'][s], dtype=np.float64))
            all_means.append(np.array(inventario[f]['means'][s],     dtype=np.float64))
            all_vars.append(np.array(inventario[f]['vars'][s],       dtype=np.float64))

    A = np.full((N_estados, N_estados), -np.inf)
    for idx_f, f in enumerate(fonemas):
        trans  = np.array(inventario[f]['trans'], dtype=np.float64)
        offset = idx_f * 3
        for i in range(3):
            for j in range(3):
                if trans[i, j] > 0:
                    A[offset+i, offset+j] = math.log(trans[i, j])
        if idx_f < len(fonemas) - 1:
            A[offset+2, offset+3] = math.log(0.5)

    log_B = _gmm_log_emission(obs, all_weights, all_means, all_vars)
    log_B -= log_B.max(axis=1, keepdims=True)

    vit    = np.full((T, N_estados), -np.inf)
    backtr = np.zeros((T, N_estados), dtype=np.int32)
    vit[0, 0] = log_B[0, 0]

    for t in range(1, T):
        prev      = vit[t-1, :, np.newaxis] + A
        best_prev = prev.max(axis=0)
        best_from = prev.argmax(axis=0)
        vit[t]    = best_prev + log_B[t]
        backtr[t] = best_from

    ultimo = int(np.argmax(vit[T-1]))
    score  = float(vit[T-1, ultimo])

    camino = [ultimo]
    for t in range(T-1, 0, -1):
        camino.append(int(backtr[t, camino[-1]]))
    camino.reverse()

    alineacion = [fonemas[s // 3] for s in camino]
    return score, alineacion


def _viterbi_con_vad(obs, fonemas, inventario):
    """
    Viterbi sobre múltiples segmentos detectados por VAD.
    Retorna score total y alineación fonémica completa (con SIL en pausas).
    """
    obs = np.array(obs, dtype=np.float64)
    segs = _vad_segmentar(obs)

    alineacion_total = []
    score_total      = 0.0
    frames_habla     = sum(fin - ini for ini, fin, h in segs if h)

    for ini, fin, es_habla in segs:
        seg_obs = obs[ini:fin]
        if not es_habla:
            alineacion_total.extend(['SIL'] * (fin - ini))
            continue
        if len(seg_obs) < 3 or not fonemas:
            alineacion_total.extend(['SIL'] * (fin - ini))
            continue

        # Distribuir fonemas proporcional a frames de habla en este segmento
        proporcion = (fin - ini) / max(frames_habla, 1)
        n_fon      = max(1, round(len(fonemas) * proporcion))
        sec_seg    = fonemas[:n_fon]
        # Consumir fonemas usados para el siguiente segmento
        fonemas    = fonemas[n_fon:]

        score, alin = _viterbi_segmento(seg_obs, sec_seg, inventario)
        score_total += score
        alineacion_total.extend(alin)

    return score_total, alineacion_total


# ─────────────────────────────────────────────────────────────────────────────
# Segmentación de alineación fonémica → palabras (DP)
# ─────────────────────────────────────────────────────────────────────────────

def _alineacion_a_palabras(alineacion, lexico):
    fonemas_seq, prev = [], None
    for f in alineacion:
        if f != prev:
            fonemas_seq.append(f)
            prev = f

    while fonemas_seq and fonemas_seq[0]  == 'SIL': fonemas_seq.pop(0)
    while fonemas_seq and fonemas_seq[-1] == 'SIL': fonemas_seq.pop()
    if not fonemas_seq:
        return []

    idx_inv: dict = {}
    for palabra, fons in lexico.items():
        if fons:
            idx_inv.setdefault(fons[0], []).append((palabra, fons))

    n   = len(fonemas_seq)
    INF = float('inf')
    dp_costo  = [INF] * (n + 1)
    dp_camino = [None] * (n + 1)
    dp_costo[0] = 0.0

    for i in range(n):
        if dp_costo[i] == INF:
            continue
        for palabra, fons in idx_inv.get(fonemas_seq[i], []):
            j = i + len(fons)
            if j <= n and fonemas_seq[i:j] == fons:
                c = dp_costo[i] + 1
                if c < dp_costo[j]:
                    dp_costo[j]  = c
                    dp_camino[j] = (i, palabra)
        if dp_costo[i+1] > dp_costo[i] + 10:
            dp_costo[i+1]  = dp_costo[i] + 10
            dp_camino[i+1] = (i, f'[{fonemas_seq[i]}]')

    palabras, pos = [], n
    while pos > 0 and dp_camino[pos] is not None:
        prev_pos, palabra = dp_camino[pos]
        palabras.append(palabra)
        pos = prev_pos
    palabras.reverse()
    return palabras


# ─────────────────────────────────────────────────────────────────────────────
# WER
# ─────────────────────────────────────────────────────────────────────────────

def _wer(referencia: list, hipotesis: list) -> float:
    r, h = referencia, hipotesis
    n, m = len(r), len(h)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    d = np.zeros((n+1, m+1), dtype=np.int32)
    for i in range(n+1): d[i, 0] = i
    for j in range(m+1): d[0, j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            costo   = 0 if r[i-1] == h[j-1] else 1
            d[i, j] = min(d[i-1, j]+1, d[i, j-1]+1, d[i-1, j-1]+costo)
    return d[n, m] / n


def _viterbi_phone_loop(obs, inventario, fonemas_unicos, log_ins_pen=-2.0):
    """
    Decodificador de Viterbi con topología de Phone Loop (ergódica/estrella).
    Emisión GMM de N_MIX mezclas por estado.
    """
    T = len(obs)
    P = len(fonemas_unicos)
    N_estados = P * 3

    # Construir pesos, medias y varianzas GMM de todos los estados
    all_weights, all_means, all_vars = [], [], []
    for f in fonemas_unicos:
        for s in range(3):
            all_weights.append(np.array(inventario[f]['weights'][s], dtype=np.float64))
            all_means.append(np.array(inventario[f]['means'][s],     dtype=np.float64))
            all_vars.append(np.array(inventario[f]['vars'][s],       dtype=np.float64))

    # Matriz de transición del Phone Loop HMM
    A = np.full((N_estados, N_estados), -np.inf)
    for idx_f, f in enumerate(fonemas_unicos):
        trans  = np.array(inventario[f]['trans'], dtype=np.float64)
        offset = idx_f * 3
        A[offset+0, offset+0] = math.log(trans[0,0]) if trans[0,0] > 0 else -np.inf
        A[offset+0, offset+1] = math.log(trans[0,1]) if trans[0,1] > 0 else -np.inf
        A[offset+1, offset+1] = math.log(trans[1,1]) if trans[1,1] > 0 else -np.inf
        A[offset+1, offset+2] = math.log(trans[1,2]) if trans[1,2] > 0 else -np.inf
        A[offset+2, offset+2] = math.log(0.5)
        for dest_idx in range(P):
            A[offset+2, dest_idx*3] = math.log(0.5 / P) + log_ins_pen

    # Log-emisiones GMM vectorizadas (T, N_estados)
    log_B = _gmm_log_emission(obs, all_weights, all_means, all_vars)
    log_B -= log_B.max(axis=1, keepdims=True)

    # Inicialización
    pi = np.full(N_estados, -np.inf)
    if 'SIL' in fonemas_unicos:
        sil_idx = fonemas_unicos.index('SIL')
        pi[sil_idx * 3] = 0.0
    else:
        for q in range(P):
            pi[q * 3] = math.log(1.0 / P)

    viterbi = np.full((T, N_estados), -np.inf)
    backtr  = np.zeros((T, N_estados), dtype=np.int32)
    viterbi[0] = pi + log_B[0]

    for t in range(1, T):
        prev      = viterbi[t-1, :, np.newaxis] + A
        best_prev = prev.max(axis=0)
        best_from = prev.argmax(axis=0)
        viterbi[t] = best_prev + log_B[t]
        backtr[t]  = best_from

    ultimo_estado = int(np.argmax(viterbi[T-1]))
    score         = float(viterbi[T-1, ultimo_estado])

    camino = [ultimo_estado]
    for t in range(T-1, 0, -1):
        camino.append(int(backtr[t, camino[-1]]))
    camino.reverse()

    alineacion = [fonemas_unicos[s // 3] for s in camino]
    return score, alineacion


# ─────────────────────────────────────────────────────────────────────────────
# Worker de validación
# ─────────────────────────────────────────────────────────────────────────────

def _worker_validacion(args):
    idx, mfccs, ref_palabras, inventario_snap, lexico, fonemas_unicos = args
    if mfccs is None or not ref_palabras:
        return None

    secuencia_ref = []
    for p in ref_palabras:
        if p in lexico:
            secuencia_ref.extend(lexico[p])
    secuencia_ref = [f for f in secuencia_ref if f in fonemas_unicos]
    if not secuencia_ref:
        return None

    try:
        obs = np.array(mfccs, dtype=np.float64)
        _, alineacion = _viterbi_phone_loop(obs, inventario_snap, fonemas_unicos, log_ins_pen=-2.0)

        # Colapsar alineación → secuencia fonémica hipótesis
        hip_fonemas, prev = [], None
        for f in alineacion:
            if f != prev and f != 'SIL':
                hip_fonemas.append(f)
                prev = f

        # Referencia también colapsada sin SIL
        ref_fonemas = [f for f in secuencia_ref if f != 'SIL']

        # PER (Phone Error Rate) real
        return _wer(ref_fonemas, hip_fonemas)

    except Exception as e:
        print(f"  [VAL] Error audio {idx}: {e}")
        return None

# ─────────────────────────────────────────────────────────────────────────────
# Validación
# ─────────────────────────────────────────────────────────────────────────────

# Caché global: los audios de validación se cargan y procesan solo una vez.
_cache_resultados_val_io = None

def validar(inventario, lexico, fonemas_unicos,
            carpeta_audios, archivo_val,
            max_val=500, n_workers=4) -> float:
    global _cache_resultados_val_io

    # ── Carga única de audios de validación ────────────────────────────────────
    if _cache_resultados_val_io is None:
        print(f"\n  [Validación] Cargando {max_val} audios de validación (solo una vez)...")
        meta_val = pd.read_csv(
            archivo_val, sep='\t',
            usecols=['path', 'sentence'],
            quoting=csv.QUOTE_NONE,
            on_bad_lines='skip'
        ).head(max_val)

        tareas_io = [
            (i, row['path'], row['sentence'], str(carpeta_audios), len(meta_val))
            for i, (_, row) in enumerate(meta_val.iterrows())
        ]
        with Pool(processes=n_workers) as pool:
            resultados_io = pool.map(_cargar_audio, tareas_io)

        _cache_resultados_val_io = []
        for idx, mfccs, texto in resultados_io:
            if mfccs is None or texto is None:
                continue
            ref = [normalizar_texto(p)
                   for p in str(texto).upper().split()
                   if normalizar_texto(p) in lexico]
            if ref:
                _cache_resultados_val_io.append((idx, mfccs, ref))
        del resultados_io
        print(f"  [Validación] Listos en caché: {len(_cache_resultados_val_io)} audios.")
    else:
        print(f"\n  [Validación] Usando caché ({len(_cache_resultados_val_io)} audios, sin volver a cargar).")

    # ── Snapshot del inventario y reconocimiento ───────────────────────────────
    inventario_snap = {
        f: {k: inventario[f][k].copy() for k in ('weights','means','vars','trans')}
        for f in fonemas_unicos
    }

    tareas_val = [
        (idx, mfccs, ref, inventario_snap, lexico, fonemas_unicos)
        for idx, mfccs, ref in _cache_resultados_val_io
    ]

    print(f"  [Validación] Reconociendo {len(tareas_val)} audios...")
    with Pool(processes=n_workers) as pool:
        wers = pool.map(_worker_validacion, tareas_val)

    wers_ok = [w for w in wers if w is not None]
    if not wers_ok:
        print("  [Validación] Sin resultados.")
        return float('nan')

    wer_avg = float(np.mean(wers_ok))
    wer_med = float(np.median(wers_ok))
    print(f"  [Validación] PER promedio   : {wer_avg*100:.2f}%")
    print(f"  [Validación] PER mediana    : {wer_med*100:.2f}%")
    print(f"  [Validación] PER < 50%      : "
      f"{sum(1 for w in wers_ok if w < 0.5)}/{len(wers_ok)}")
    return wer_avg


# ─────────────────────────────────────────────────────────────────────────────
# Entrenamiento
# ─────────────────────────────────────────────────────────────────────────────

def Entrenamiento():
    import gc
    dimensiones_mfcc = 39

    archivo        = "./ds/cv-corpus-25.0-2026-03-09/es/train.tsv"
    archivo_val    = "./ds/cv-corpus-25.0-2026-03-09/es/test.tsv"
    carpeta_audios = Path("./ds/cv-corpus-25.0-2026-03-09/es/clips")

    # Cargar el corpus COMPLETO de entrenamiento (sin truncar).
    # MAX_LENGTH audios serán seleccionados en cada iteración para variabilidad.
    metadata = pd.read_csv(
        archivo, sep='\t',
        usecols=['path', 'sentence'],
        quoting=csv.QUOTE_NONE,
        on_bad_lines='skip'
    ).reset_index(drop=True)

    MAX_LENGTH   = 10000  # Audios a importar y entrenar por iteración
    total_audios = len(metadata)
    print(f"Total audios disponibles en el corpus: {total_audios}")
    print(f"Audios por iteración (MAX_LENGTH): {MAX_LENGTH}")

    fonemas_unicos = [
        'A','B','CH','D','E','F','G','I','J','K',
        'L','LL','M','N','NH','O','P','R','RR','S',
        'T','U','V','Y','SIL'
    ]

    print("Construyendo léxico normalizado...")
    lexico = construir_lexico("lexicon.csv", set(fonemas_unicos))
    print(f"Entradas válidas en léxico: {len(lexico)}")

    inventario = {
        f: {
            'weights': np.full((3, N_MIX), 1.0 / N_MIX),          # pesos uniformes
            'means':   np.random.randn(3, N_MIX, dimensiones_mfcc) * 0.1,  # pequeña perturbación
            'vars':    np.ones((3, N_MIX, dimensiones_mfcc)),
            'trans':   np.array([[0.5,0.5,0.0],[0.0,0.5,0.5],[0.0,0.0,1.0]])
        }
        for f in fonemas_unicos
    }

    n_io_workers  = max(1, cpu_count() - 1)
    n_hmm_workers = max(1, cpu_count() - 1)
    print(f"Workers I/O     : {n_io_workers}")
    print(f"Workers HMM CPU : {n_hmm_workers}  (batch={CPU_BATCH_SIZE})")

    historial_wer   = []
    inventario_prev = None
    inicio_iter     = 0

    # ── Intentar reanudar desde checkpoint existente ──────────────────────────
    for it in range(11, -1, -1):
        ckpt_path = Path(f"inventario_iter{it}.pkl")
        if ckpt_path.exists():
            try:
                with open(ckpt_path, 'rb') as fh:
                    inventario_cargado = pickle.load(fh)
                sil = inventario_cargado['SIL']
                # Verificar que el checkpoint sea GMM (shape 3D) y dimensiones correctas
                means_ok = (sil['means'].ndim == 3
                            and sil['means'].shape[0] == 3
                            and sil['means'].shape[1] == N_MIX
                            and sil['means'].shape[2] == dimensiones_mfcc)
                if means_ok and 'weights' in sil:
                    inventario = inventario_cargado
                    inicio_iter = it + 1
                    print(f"✓ Reanudando desde checkpoint GMM: {ckpt_path} (Siguiente iteración: {inicio_iter})")
                    inventario_prev = {
                        f: {
                            'means':   inventario[f]['means'].copy(),
                            'weights': inventario[f]['weights'].copy(),
                        }
                        for f in fonemas_unicos
                    }
                    break
                else:
                    print(f"  Checkpoint {ckpt_path} es de formato antiguo (sin GMM) — ignorando.")
            except Exception as e:
                print(f"Error al cargar checkpoint {ckpt_path}: {e}")

    # ── Crear pool HMM persistente (sin datos globales) ───────────────────────
    print("Inicializando Pool HMM persistente...")
    pool_hmm = Pool(processes=n_hmm_workers)

    try:
        for iteration in range(inicio_iter, 12):
            print(f"\n{'='*60}\nIteración {iteration}\n{'='*60}")

            # ── FASE 1: Carga de MAX_LENGTH audios nuevos por iteración ────────
            # Indexación modular para rotar el corpus y maximizar la variabilidad
            start_idx = (iteration * MAX_LENGTH) % total_audios
            indices   = [(start_idx + i) % total_audios for i in range(MAX_LENGTH)]
            batch_meta = metadata.iloc[indices]
            print(f"  Cargando {MAX_LENGTH} audios (corpus [{start_idx}:{(start_idx+MAX_LENGTH-1)%total_audios}])...")

            tareas_io = [
                (i, row['path'], row['sentence'], str(carpeta_audios), MAX_LENGTH)
                for i, (_, row) in enumerate(batch_meta.iterrows())
            ]
            with Pool(processes=n_io_workers) as pool_io:
                resultados_io = pool_io.map(_cargar_audio, tareas_io)

            # ── Resolver fonemas ──────────────────────────────────────────────
            trabajos  = []
            n_match, n_total = 0, 0
            for idx_audio, mfccs, texto in resultados_io:
                if mfccs is None or texto is None:
                    continue
                palabras  = str(texto).upper().split()
                n_total  += len(palabras)
                secuencia = texto_a_secuencia(texto, lexico, set(fonemas_unicos))
                n_match  += sum(1 for p in palabras if normalizar_texto(p) in lexico)
                if not secuencia:
                    continue
                trabajos.append((idx_audio, mfccs, secuencia))
            del resultados_io

            cobertura = n_match / max(n_total, 1) * 100
            print(f"  Cobertura léxico: {cobertura:.1f}%  ({n_match}/{n_total})")
            print(f"  Audios con fonemas: {len(trabajos)}")

            # ── FASE 2: Bootstrap (iteración 0) ───────────────────────────────
            if iteration == 0:
                print("Bootstrap GMM (alineación uniforme → inicializar mezclas con perturbación)...")

                acum_sum = {f: np.zeros((3, dimensiones_mfcc)) for f in fonemas_unicos}
                acum_sq  = {f: np.zeros((3, dimensiones_mfcc)) for f in fonemas_unicos}
                acum_den = {f: np.zeros((3,))                  for f in fonemas_unicos}

                for idx_audio, mfccs, secuencia in trabajos:
                    mfccs = np.array(mfccs, dtype=np.float64)
                    sec_completa  = ['SIL'] + secuencia + ['SIL']
                    total_frames  = len(mfccs)
                    total_estados = len(sec_completa) * 3
                    if total_estados == 0:
                        continue
                    fps = max(total_frames // total_estados, 1)

                    for idx_f, f in enumerate(sec_completa):
                        for s in range(3):
                            idx_g  = idx_f * 3 + s
                            inicio = idx_g * fps
                            fin    = (total_frames
                                      if idx_g == total_estados - 1
                                      else inicio + fps)
                            pedazo = mfccs[inicio:fin]
                            if len(pedazo) == 0:
                                continue
                            acum_sum[f][s] += pedazo.sum(axis=0)
                            acum_den[f][s] += len(pedazo)
                            acum_sq[f][s]  += (pedazo**2).sum(axis=0)

                # Calcular media/varianza global por estado y perturbar para crear K mezclas
                for f in fonemas_unicos:
                    for s in range(3):
                        d = acum_den[f][s]
                        if d > 1e-300:
                            mu_g  = acum_sum[f][s] / d
                            var_g = np.maximum(acum_sq[f][s] / d - mu_g**2, 1e-4)
                        else:
                            mu_g  = np.zeros(dimensiones_mfcc)
                            var_g = np.ones(dimensiones_mfcc)
                        # Inicializar K mezclas: media global + pequeña perturbación
                        sigma_g = np.sqrt(var_g)
                        for k in range(N_MIX):
                            perturb = np.random.randn(dimensiones_mfcc) * 0.2 * sigma_g
                            inventario[f]['means'][s, k] = mu_g + perturb
                            inventario[f]['vars'][s, k]  = var_g
                        inventario[f]['weights'][s] = np.full(N_MIX, 1.0 / N_MIX)
                del acum_sum, acum_sq, acum_den

            else:
                # ── FASE 2: Baum-Welch completo (iteración 1+) ────────────────
                inventario_snap = {
                    f: {k: inventario[f][k].copy() for k in ('weights','means','vars','trans')}
                    for f in fonemas_unicos
                }

                # Pasar mfccs y secuencia directamente — sin estado global
                tareas_fb = [
                    (mfccs, secuencia, inventario_snap, fonemas_unicos, dimensiones_mfcc)
                    for _, mfccs, secuencia in trabajos
                ]

                todos_resultados = []
                if GPU_AVAILABLE:
                    print("Forward/Backward completo (GPU, PyTorch CUDA)...")
                    for idx, (mfccs, secuencia, snap, f_unicos, dim_mfcc) in enumerate(tareas_fb):
                        sec_completa = ['SIL'] + secuencia + ['SIL']
                        s_weights, s_means, s_vars, s_A = _concatenar_modelos(sec_completa, snap)
                        
                        # Convertir a tensores GPU
                        obs_t = torch.tensor(mfccs, dtype=torch.float64, device=DEVICE)
                        weights_t = torch.tensor(np.stack(s_weights), dtype=torch.float64, device=DEVICE)
                        means_t = torch.tensor(np.stack(s_means), dtype=torch.float64, device=DEVICE)
                        vars_t = torch.tensor(np.stack(s_vars), dtype=torch.float64, device=DEVICE)
                        A_t = torch.tensor(s_A, dtype=torch.float64, device=DEVICE)
                        
                        n_estados = len(s_means)
                        pi = np.zeros(n_estados)
                        pi[0] = 1.0
                        pi_t = torch.tensor(pi, dtype=torch.float64, device=DEVICE)
                        
                        gamma_t, r_t = _hmm_gpu(obs_t, pi_t, A_t, weights_t, means_t, vars_t)
                        
                        wden_t, sum_t, sq_t, den_t = _acumular_gpu(
                            obs_t, gamma_t, r_t, sec_completa, f_unicos, dim_mfcc, DEVICE
                        )
                        todos_resultados.append((wden_t, sum_t, sq_t, den_t))
                        
                        if (idx + 1) % 500 == 0 or (idx + 1) == len(tareas_fb):
                            print(f"  Procesados {idx+1}/{len(tareas_fb)} audios en GPU")
                else:
                    print("Forward/Backward completo (paralelo, HMM pool persistente CPU)...")
                    for i in range(0, len(tareas_fb), CPU_BATCH_SIZE):
                        sub       = tareas_fb[i:i + CPU_BATCH_SIZE]
                        parciales = pool_hmm.map(_worker_cpu_fb, sub)
                        todos_resultados.extend(parciales)
                        print(f"  Batch {i//CPU_BATCH_SIZE+1}/"
                              f"{math.ceil(len(tareas_fb)/CPU_BATCH_SIZE)} listo")

                del tareas_fb, inventario_snap

                final_weights, final_means, final_vars = _merge_resultados(
                    todos_resultados, fonemas_unicos, dimensiones_mfcc)
                del todos_resultados

                for f in fonemas_unicos:
                    inventario[f]['weights'] = final_weights[f]
                    inventario[f]['means']   = final_means[f]
                    inventario[f]['vars']    = final_vars[f]
                del final_weights, final_means, final_vars

                if GPU_AVAILABLE:
                    torch.cuda.empty_cache()

                print(f"  Total procesados: {len(trabajos)} audios")

            # Liberar el lote de audio de esta iteración
            del trabajos
            gc.collect()

            # ── Convergencia ──────────────────────────────────────────────────
            if inventario_prev is not None:
                delta = _delta_means(inventario_prev, inventario, fonemas_unicos)
                print(f"  Delta means: {delta:.6f}")
                if delta < CONVERGENCIA_UMBRAL and iteration >= 3:
                    print(f"  ✓ Convergencia en iteración {iteration}. Deteniendo.")
                    with open(f"inventario_iter{iteration}.pkl", 'wb') as fh:
                        pickle.dump(inventario, fh)
                    wer = validar(inventario, lexico, fonemas_unicos,
                                  carpeta_audios, archivo_val,
                                  max_val=MAX_LENGTH // 2,
                                  n_workers=n_io_workers)
                    historial_wer.append((iteration, wer))
                    break

            inventario_prev = {
                f: {
                    'means':   inventario[f]['means'].copy(),
                    'weights': inventario[f]['weights'].copy(),
                }
                for f in fonemas_unicos
            }

            # ── Checkpoint ────────────────────────────────────────────────────
            with open(f"inventario_iter{iteration}.pkl", 'wb') as fh:
                pickle.dump(inventario, fh)
            print(f"Checkpoint: inventario_iter{iteration}.pkl")
            print(f"  SIL means[0,0] = {inventario['SIL']['means'][0, 0, :5]} ...")
            print(f"  A   means[0,0] = {inventario['A']['means'][0, 0, :5]} ...")
            print(f"  SIL weights[0] = {inventario['SIL']['weights'][0]} ...")

            # ── Validación (caché: solo carga audios en la primera llamada) ───
            wer = validar(inventario, lexico, fonemas_unicos,
                          carpeta_audios, archivo_val,
                          max_val=MAX_LENGTH // 2,
                          n_workers=n_io_workers)
            historial_wer.append((iteration, wer))

    finally:
        pool_hmm.close()
        pool_hmm.join()
        print("Pool HMM cerrado.")

    # ── Resumen ───────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("ENTRENAMIENTO FINALIZADO")
    print("="*60)
    wers_validos = [(it, w) for it, w in historial_wer if not math.isnan(w)]
    print(f"{'Iter':>5}  {'WER':>8}")
    mejor_w = min(w for _, w in wers_validos) if wers_validos else float('nan')
    for it, w in historial_wer:
        marca = " <- mejor" if not math.isnan(w) and w == mejor_w else ""
        print(f"{it:>5}  {w*100:>7.2f}%{marca}")

    if wers_validos:
        mejor_iter = min(wers_validos, key=lambda x: x[1])
        print(f"\nMejor modelo: iteración {mejor_iter[0]}"
              f" — WER={mejor_iter[1]*100:.2f}%")
        print(f"Archivo: inventario_iter{mejor_iter[0]}.pkl")

    return inventario