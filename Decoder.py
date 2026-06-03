"""
Viterbi.py  —  Decodificador de voz para español
=================================================
Usa:
  • modelo_acustico.pkl  — HMMs por fonema (25 fonemas, 3 estados/fonema)
  • modelo_markov.pkl    — Bigrama de palabras (probabilidades lineales)
  • lexicon.csv          — Mapeo palabra → secuencia de fonemas

Flujo:
  audio (wav/mp3) ──► MFCCs ──► Viterbi fonémico ──► búsqueda en léxico
                                                  ──► rescoring con bigrama
                                                  ──► texto reconocido
"""

import os
import tempfile
os.environ['NUMBA_CACHE_DIR'] = tempfile.gettempdir()

import pickle
import math
import numpy as np
import librosa
from pathlib import Path
from LanguageModel import HMMLenguaje, pos_tag


# ──────────────────────────────────────────────────────────────────────────────
# Carga de modelos
# ──────────────────────────────────────────────────────────────────────────────

_pos_cache = {}

def pos_tag_cached(palabra: str) -> str:
    palabra_up = palabra.upper()
    if palabra_up not in _pos_cache:
        _pos_cache[palabra_up] = pos_tag(palabra_up)
    return _pos_cache[palabra_up]


def cargar_modelos(ruta_acustico: str, RUTA_HMM: str):
    import sys
    from LanguageModel import HMMLenguaje
    sys.modules['__main__'].HMMLenguaje = HMMLenguaje

    with open(ruta_acustico, "rb") as f:
        inventario = pickle.load(f)
    with open(RUTA_HMM, "rb") as f:
        hmm = pickle.load(f)
    return inventario, hmm


# ──────────────────────────────────────────────────────────────────────────────
# Frontend acústico  (idéntico al que se usó en entrenamiento)
# Intenta importar AcusticFrontEnd del proyecto; si no está disponible,
# usa librosa directamente con los mismos parámetros.
# ──────────────────────────────────────────────────────────────────────────────

def _calcular_deltas_fallback(mfcc: np.ndarray, width: int = 5) -> np.ndarray:
    T, D = mfcc.shape
    if T < 3:
        return np.zeros_like(mfcc)
    half_width = width // 2
    denom = 2 * sum(n**2 for n in range(1, half_width + 1))
    padded = np.pad(mfcc, ((half_width, half_width), (0, 0)), mode='edge')
    deltas = np.zeros_like(mfcc)
    for n in range(1, half_width + 1):
        deltas += n * (padded[half_width + n : T + half_width + n] - padded[half_width - n : T + half_width - n])
    return deltas / denom


def extraer_mfcc(audio: np.ndarray, sr: int = 16_000) -> np.ndarray:
    """
    Devuelve array (T, 39) en float64.
    Intenta usar AcusticFrontEnd del proyecto; si no existe lo reemplaza
    por librosa con los mismos hiperparámetros estándar más deltas.
    """
    try:
        from AcusticFrontEnd import AcusticFrontEnd  # type: ignore
        mfccs = AcusticFrontEnd(audio)
        print("Usando AcusticFrontEnd")
    except ImportError:
        static_mfcc = librosa.feature.mfcc(
            y=audio, sr=sr,
            n_mfcc=13,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window="hamming",
        ).T  # (T, 13)
        print("Usando librosa")
        delta = _calcular_deltas_fallback(static_mfcc)
        delta_delta = _calcular_deltas_fallback(delta)
        mfccs = np.hstack((static_mfcc, delta, delta_delta))
    return np.array(mfccs, dtype=np.float64)


def cargar_audio(ruta: str, sr: int = 16_000) -> np.ndarray:
    try:
        print("Cargando audio")
        audio, _ = librosa.load(ruta, sr=sr, mono=True)
    except Exception as e:
        print(f"Error al cargar el audio: {e}")
        return None

    return audio


# ──────────────────────────────────────────────────────────────────────────────
# Emisión log-gaussiana  (vectorizada, estable)
# ──────────────────────────────────────────────────────────────────────────────

def _gmm_log_emission(obs: np.ndarray, weights_list: list, means_list: list, vars_list: list) -> np.ndarray:
    """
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
        diff = obs[:, np.newaxis, :] - m[np.newaxis, :, :]   # (T, K, D)
        log_gauss = -0.5 * (np.sum(np.log(2.0 * np.pi * v), axis=1)
                            + np.sum(diff**2 / v, axis=2))  # (T, K)
        log_wk = np.log(np.maximum(w, 1e-300))         # (K,)
        log_comp = log_gauss + log_wk[np.newaxis, :]   # (T, K)
        max_lc   = log_comp.max(axis=1, keepdims=True)
        log_B[:, n] = (max_lc[:, 0]
                       + np.log(np.sum(np.exp(log_comp - max_lc), axis=1)
                                + 1e-300))
    return log_B


def _viterbi_phone_loop(
    obs: np.ndarray,
    inventario: dict,
    fonemas_unicos: list[str],
    log_ins_pen: float = -2.0,
) -> tuple[float, list[str]]:
    """
    Ejecuta decodificación de Viterbi con topología Phone Loop (ergódica/estrella)
    sobre todos los fonemas del inventario.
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

    # Matriz de transiciones ergódica
    A = np.full((N_estados, N_estados), -np.inf)
    for idx_f, f in enumerate(fonemas_unicos):
        trans = np.array(inventario[f]["trans"], dtype=np.float64)
        offset = idx_f * 3
        
        # Transiciones internas
        A[offset + 0, offset + 0] = math.log(trans[0, 0]) if trans[0, 0] > 0 else -np.inf
        A[offset + 0, offset + 1] = math.log(trans[0, 1]) if trans[0, 1] > 0 else -np.inf
        A[offset + 1, offset + 1] = math.log(trans[1, 1]) if trans[1, 1] > 0 else -np.inf
        A[offset + 1, offset + 2] = math.log(trans[1, 2]) if trans[1, 2] > 0 else -np.inf
        
        # Transiciones de salida al primer estado de cualquier fonema
        A[offset + 2, offset + 2] = math.log(0.5)
        for dest_idx in range(P):
            A[offset + 2, dest_idx * 3] = math.log(0.5 / P) + log_ins_pen

    log_B = _gmm_log_emission(obs, all_weights, all_means, all_vars)
    log_B -= log_B.max(axis=1, keepdims=True)

    pi = np.full(N_estados, -np.inf)
    if 'SIL' in fonemas_unicos:
        sil_idx = fonemas_unicos.index('SIL')
        pi[sil_idx * 3] = 0.0
    else:
        for q in range(P):
            pi[q * 3] = math.log(1.0 / P)

    viterbi = np.full((T, N_estados), -np.inf)
    backtr = np.zeros((T, N_estados), dtype=np.int32)
    viterbi[0] = pi + log_B[0]

    for t in range(1, T):
        prev = viterbi[t - 1, :, np.newaxis] + A
        best_prev = prev.max(axis=0)
        best_from = prev.argmax(axis=0)
        viterbi[t] = best_prev + log_B[t]
        backtr[t] = best_from

    ultimo_estado = int(np.argmax(viterbi[T - 1]))
    score = float(viterbi[T - 1, ultimo_estado])

    camino = [ultimo_estado]
    for t in range(T - 1, 0, -1):
        camino.append(int(backtr[t, camino[-1]]))
    camino.reverse()

    alineacion = [fonemas_unicos[s // 3] for s in camino]
    return score, alineacion


# ──────────────────────────────────────────────────────────────────────────────
# Viterbi fonémico  —  nivel de estado HMM
# ──────────────────────────────────────────────────────────────────────────────

def _viterbi_fonemico(
    obs:       np.ndarray,        # (T, 39)
    fonemas:   list[str],         # secuencia de fonemas a reconocer
    inventario: dict,             # modelo acústico
    log_ins_pen: float = -10.0,   # penalización de inserción entre fonemas
) -> tuple[float, list[str]]:
    """
    Ejecuta Viterbi sobre los estados HMM concatenados para la secuencia
    de fonemas dada.

    Retorna:
        score   : log-verosimilitud total de la alineación
        alineacion : lista de fonemas alineados a cada frame (len=T)
    """
    T         = len(obs)
    N_f       = len(fonemas)
    N_estados = N_f * 3          # 3 estados Bakis por fonema

    # ── Construir matrices del HMM concatenado para GMM ──
    all_weights = []
    all_means   = []
    all_vars    = []
    for f in fonemas:
        hmm = inventario[f]
        for s in range(3):
            all_weights.append(np.array(hmm["weights"][s], dtype=np.float64))
            all_means.append(np.array(hmm["means"][s],   dtype=np.float64))
            all_vars.append(np.array(hmm["vars"][s],     dtype=np.float64))

    # Matriz de transición del HMM concatenado
    A = np.full((N_estados, N_estados), -np.inf)
    for idx_f, f in enumerate(fonemas):
        trans = np.array(inventario[f]["trans"], dtype=np.float64)
        offset = idx_f * 3
        for i in range(3):
            for j in range(3):
                if trans[i, j] > 0:
                    A[offset + i, offset + j] = math.log(trans[i, j])
        # Transición entre fonemas: del estado 2 de fonema k al estado 0 de k+1
        if idx_f < N_f - 1:
            A[offset + 2, offset + 3] = log_ins_pen  # penalización controlada

    # ── Log-emisión para todos los frames y estados ──
    log_B = _gmm_log_emission(obs, all_weights, all_means, all_vars)           # (T, N_estados)

    # Normalizar por fila (estabilidad numérica)
    log_B -= log_B.max(axis=1, keepdims=True)

    # ── Inicialización ──
    viterbi = np.full((T, N_estados), -np.inf)
    backtr  = np.zeros((T, N_estados), dtype=np.int32)

    viterbi[0, 0] = log_B[0, 0]   # empieza en estado 0 del primer fonema

    # ── Recursión ──
    for t in range(1, T):
        # Para cada estado destino j, encontrar el mejor estado origen i
        prev = viterbi[t - 1, :, np.newaxis] + A        # (N, N) broadcast
        best_prev = prev.max(axis=0)                     # (N,)
        best_from = prev.argmax(axis=0)                  # (N,)

        viterbi[t] = best_prev + log_B[t]
        backtr[t]  = best_from

    # ── Traceback ──
    ultimo_estado = int(np.argmax(viterbi[T - 1]))
    score         = float(viterbi[T - 1, ultimo_estado])

    camino = [ultimo_estado]
    for t in range(T - 1, 0, -1):
        camino.append(int(backtr[t, camino[-1]]))
    camino.reverse()

    # Convertir índice de estado → fonema
    alineacion = [fonemas[s // 3] for s in camino]

    return score, alineacion


# ──────────────────────────────────────────────────────────────────────────────
# Léxico  —  carga y búsqueda
# ──────────────────────────────────────────────────────────────────────────────

def cargar_lexico(ruta_csv: str) -> dict[str, list[str]]:
    """
    Carga un CSV con columnas 'texto' y 'fonemas'.
    La columna 'fonemas' puede ser una lista Python serializada como string
    o una secuencia separada por espacios.
    """
    import ast
    import csv

    lexico = {}
    with open(ruta_csv, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            palabra  = row["texto"].strip().upper()
            raw_fon  = row["fonemas"].strip()
            try:
                fonemas = ast.literal_eval(raw_fon)
            except (ValueError, SyntaxError):
                fonemas = raw_fon.split()
            lexico[palabra] = fonemas
    return lexico


# ──────────────────────────────────────────────────────────────────────────────
# Segmentación de la alineación fonémica en palabras  (léxico inverso)
# ──────────────────────────────────────────────────────────────────────────────

def _alineacion_a_palabras(
    alineacion: list[str],
    lexico: dict[str, list[str]],
) -> list[str]:
    """
    Toma la secuencia de fonemas alineados (con repeticiones por frame)
    y devuelve la lista de palabras más probable usando programación
    dinámica sobre el léxico inverso.

    Estrategia:
      1. Colapsar la alineación de frames en una secuencia de fonemas únicos
         (eliminar repeticiones de frames consecutivos del mismo fonema).
      2. DP: para cada posición i en la secuencia, probar todas las palabras
         del léxico; elegir la que cubre el máximo de fonemas hacia adelante.
    """
    # Paso 1: colapsar repeticiones consecutivas
    fonemas_seq = []
    prev = None
    for f in alineacion:
        if f != prev:
            fonemas_seq.append(f)
            prev = f

    # Eliminar SIL iniciales y finales
    while fonemas_seq and fonemas_seq[0] == "SIL":
        fonemas_seq.pop(0)
    while fonemas_seq and fonemas_seq[-1] == "SIL":
        fonemas_seq.pop()

    if not fonemas_seq:
        return []

    # Paso 2: léxico inverso indexado por primer fonema (para eficiencia)
    lexico_inverso: dict[str, list[tuple[str, list[str]]]] = {}
    for palabra, fons in lexico.items():
        if not fons:
            continue
        inicio = fons[0]
        lexico_inverso.setdefault(inicio, []).append((palabra, fons))

    n = len(fonemas_seq)

    # dp[i] = (costo, lista de palabras) para llegar a la posición i
    INF = float("inf")
    dp_costo  = [INF] * (n + 1)
    dp_camino = [None] * (n + 1)
    dp_costo[0] = 0.0

    for i in range(n):
        if dp_costo[i] == INF:
            continue
        primer = fonemas_seq[i]
        candidatas = lexico_inverso.get(primer, [])
        for palabra, fons in candidatas:
            j = i + len(fons)
            if j > n:
                continue
            # Verificar coincidencia exacta (tolerancia 0)
            if fonemas_seq[i:j] == fons:
                nuevo_costo = dp_costo[i] + 1  # cada palabra = 1 paso
                if nuevo_costo < dp_costo[j]:
                    dp_costo[j]  = nuevo_costo
                    dp_camino[j] = (i, palabra)

        # Si no se encontró ninguna palabra en i, avanzar 1 fonema con penalización
        if dp_costo[i + 1] > dp_costo[i] + 10:
            dp_costo[i + 1]  = dp_costo[i] + 10
            dp_camino[i + 1] = (i, f"[{primer}]")  # fonema desconocido

    # Traceback
    palabras = []
    pos = n
    while pos > 0 and dp_camino[pos] is not None:
        prev_pos, palabra = dp_camino[pos]
        palabras.append(palabra)
        pos = prev_pos

    palabras.reverse()
    return palabras


# ──────────────────────────────────────────────────────────────────────────────
# Rescoring con modelo de Markov (bigrama)
# ──────────────────────────────────────────────────────────────────────────────

def obtener_candidatos(anterior: str, hmm: HMMLenguaje, lexico: dict, top_n: int = 50) -> list[str]:
    """
    Retorna las palabras candidatas más probables a seguir a 'anterior'
    según las transiciones de POS y emisiones del modelo de lenguaje.
    """
    if anterior == "<s>":
        pos_prev = None
    else:
        pos_prev = pos_tag_cached(anterior)
    
    scores = {}
    for pos in hmm.estados:
        if pos_prev is None:
            p_trans = hmm.pi.get(pos, 1e-10)
        else:
            p_trans = hmm.A.get(pos_prev, {}).get(pos, 1e-10)
            
        if p_trans < 1e-5:
            continue
            
        emisiones = hmm.B.get(pos, {})
        for palabra in emisiones.keys():
            if palabra not in lexico:
                continue
            if palabra not in scores:
                p_word = hmm.prob_palabra(palabra, pos_anterior=pos_prev)
                scores[palabra] = p_word
                
    sorted_cand = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    candidatas = [w for w, _ in sorted_cand[:top_n]]
    if not candidatas:
        candidatas = list(lexico.keys())[:top_n]
    return candidatas


def _log_prob_hmm(
    palabras: list[str],
    hmm:      HMMLenguaje,
    lambda_lm: float = 0.3,
) -> float:
    """
    Calcula log P(palabras) usando el HMM de lenguaje (POS bigrama).
    """
    if not palabras:
        return 0.0
    
    # Primera palabra
    p_init = hmm.prob_palabra(palabras[0], pos_anterior=None)
    score = math.log(max(p_init, 1e-20))
    
    # Resto de palabras
    for i in range(1, len(palabras)):
        pos_prev = pos_tag_cached(palabras[i-1])
        p = hmm.prob_palabra(palabras[i], pos_anterior=pos_prev)
        score += math.log(max(p, 1e-20))
        
    return score * lambda_lm


# ──────────────────────────────────────────────────────────────────────────────
# Decodificador principal
# ──────────────────────────────────────────────────────────────────────────────

def reconocer(
    ruta_audio:     str,
    inventario:     dict,
    hmm:            HMMLenguaje,
    lexico:         dict,
    fonemas_unicos: list[str] | None = None,
    lambda_lm:      float = 0.3,
    verbose:        bool  = True,
) -> str:
    """
    Reconoce el habla en `ruta_audio` y devuelve el texto transcrito.
    """
    if fonemas_unicos is None:
        fonemas_unicos = list(inventario.keys())

    # ── 1. Carga y extracción de características ──────────────────────────────
    if verbose:
        print(f"[1/4] Cargando audio: {ruta_audio}")
    audio = cargar_audio(ruta_audio)
    obs   = extraer_mfcc(audio)
    T     = len(obs)
    if verbose:
        print(f"      Frames: {T}  ({T * 0.01:.2f} s a 10 ms/frame)")

    # ── 2. Viterbi sobre todos los fonemas (Phone Loop) ──────────────────────
    if verbose:
        print("[2/4] Viterbi fonémico con Phone Loop...")

    score, alineacion = _viterbi_phone_loop(obs, inventario, fonemas_unicos, log_ins_pen=-2.0)

    if verbose:
        # Mostrar secuencia colapsada
        colapsado = []
        prev = None
        for f in alineacion:
            if f != prev:
                colapsado.append(f)
                prev = f
        print(f"      Fonemas detectados: {' '.join(colapsado)}")

    # ── 3. Segmentación en palabras ───────────────────────────────────────────
    if verbose:
        print("[3/4] Segmentando en palabras...")
    palabras = _alineacion_a_palabras(alineacion, lexico)

    if verbose:
        print(f"      Hipótesis inicial: {' '.join(palabras)}")

    # ── 4. Rescoring con modelo de lenguaje (HMM) ─────────────────────────────
    if verbose:
        print("[4/4] Rescoring con modelo de lenguaje (HMM)...")

    # Si el léxico produjo palabras, calcular score LM
    if palabras:
        score_lm = _log_prob_hmm(palabras, hmm, lambda_lm)
        if verbose:
            print(f"      Score LM: {score_lm:.4f}")
    else:
        if verbose:
            print("      Sin hipótesis de palabras.")

    resultado = " ".join(palabras)
    if verbose:
        print(f"\n  > Transcripción: '{resultado}'\n")
    return resultado


# ──────────────────────────────────────────────────────────────────────────────
# Decodificación guiada por léxico  (mejor para vocabulario cerrado)
# ──────────────────────────────────────────────────────────────────────────────

def reconocer_guiado(
    ruta_audio:   str,
    inventario:   dict,
    hmm:          "HMMLenguaje",
    lexico:       dict,
    beam_size:    int   = 10,
    lambda_lm:    float = 0.5,
    max_palabras: int   = 30,
    verbose:      bool  = True,
) -> str:
    """
    Decodificación guiada por léxico con rescoring acústico + LM.

    """
    import math
    import numpy as np

    # ── 0. Carga de audio y extracción de features ─────────────────────────
    if verbose:
        print(f"[Guiado] Cargando audio: {ruta_audio}")
    audio = cargar_audio(ruta_audio)
    obs   = extraer_mfcc(audio)          # (T, 39)
    T     = len(obs)
    fonemas_unicos = list(inventario.keys())
    if verbose:
        print(f"         Frames: {T}")

    # ── 1. Phone Loop Viterbi → alineación fonémica ────────────────────────
    if verbose:
        print("         Ejecutando Phone Loop Viterbi...")
    _, alineacion = _viterbi_phone_loop(
        obs, inventario, fonemas_unicos, log_ins_pen=-2.0
    )

    # Colapsar repeticiones consecutivas
    fonemas_seq = []
    prev_f = None
    for f in alineacion:
        if f != prev_f:
            fonemas_seq.append(f)
            prev_f = f
    # Quitar silencios de borde
    while fonemas_seq and fonemas_seq[0] == 'SIL':
        fonemas_seq.pop(0)
    while fonemas_seq and fonemas_seq[-1] == 'SIL':
        fonemas_seq.pop()

    if not fonemas_seq:
        if verbose:
            print("         Sin fonemas detectados.")
        return ""

    if verbose:
        print(f"         Fonemas colapsados ({len(fonemas_seq)}): {' '.join(fonemas_seq)}")

    n = len(fonemas_seq)

    # ── 2. Mapa fonema → frames: estimar cuántos frames corresponden
    #       a cada posición de la secuencia colapsada ────────────────────────
    # Contar cuántos frames de la alineación original pertenecen a cada
    # emisión del fonema colapsado → nos da límites de frames por fonema.
    frame_boundaries = []   # frame_boundaries[i] = (frame_ini, frame_fin) del fonema i
    col_idx = 0             # índice en fonemas_seq
    run_start = 0
    prev_f = None
    for t, f in enumerate(alineacion):
        if f != prev_f:
            if prev_f is not None and prev_f != 'SIL':
                # Este bloque prev_f ya terminó
                # pero la secuencia colapsada no tiene SIL internos aquí
                pass
            prev_f = f
    # Reconstruir límites de frames por posición en fonemas_seq
    # (sin SIL de borde, como en fonemas_seq)
    _seq_nob = []   # alineación sin SIL de borde (misma que fonemas_seq)
    _in_content = False
    _last_content = len(alineacion) - 1
    for t in range(len(alineacion) - 1, -1, -1):
        if alineacion[t] != 'SIL':
            _last_content = t
            break
    for t, f in enumerate(alineacion):
        if not _in_content and f == 'SIL':
            continue
        if t > _last_content:
            break
        _in_content = True
        _seq_nob.append((t, f))

    # Construir bloques colapsados con rangos de frames
    frame_ranges = []   # frame_ranges[i] = (t_ini, t_fin) para fonemas_seq[i]
    if _seq_nob:
        cur_f   = _seq_nob[0][1]
        cur_ini = _seq_nob[0][0]
        for t, f in _seq_nob[1:]:
            if f != cur_f:
                frame_ranges.append((cur_ini, t - 1))
                cur_f   = f
                cur_ini = t
        frame_ranges.append((cur_ini, _seq_nob[-1][0]))

    # frame_ranges[i] = rango de frames del fonema colapsado i
    # Para una palabra que cubre fonemas_seq[i:j],
    # los frames son [frame_ranges[i][0], frame_ranges[j-1][1]]

    # ── 3. Léxico inverso (primer fonema → candidatas) ─────────────────────
    lexico_inv: dict[str, list[tuple[str, list[str]]]] = {}
    for palabra, fons in lexico.items():
        if fons:
            lexico_inv.setdefault(fons[0], []).append((palabra, fons))

    # ── 4. Tolerancia fonémica: distancia de edición simple ───────────────
    tol = 1   # max sustituciones/eliminaciones permitidas

    def _edit_dist(a: list, b: list) -> int:
        """Distancia de edición (Levenshtein) entre dos listas."""
        la, lb = len(a), len(b)
        dp = list(range(lb + 1))
        for i in range(1, la + 1):
            prev, dp[0] = dp[0], i
            for j in range(1, lb + 1):
                tmp = dp[j]
                if a[i-1] == b[j-1]:
                    dp[j] = prev
                else:
                    dp[j] = 1 + min(prev, dp[j], dp[j-1])
                prev = tmp
        return dp[lb]

    # ── 5. Beam Search DP ──────────────────────────────────────────────────
    # Estado: (costo_acumulado, n_palabras, lista_palabras)
    # beam[i] = lista de estados que llegan a la posición fonémica i
    if verbose:
        print(f"         Beam Search con scores AM+LM (beam={beam_size}, tol={tol})...")

    # beam[i]: list of [cost_float, n_words_int, words_list]
    beam: list = [None] * (n + 1)
    beam[0] = [[0.0, 0, []]]

    for i in range(n):
        if beam[i] is None:
            continue

        # Podar al tamaño del beam
        if len(beam[i]) > beam_size:
            beam[i].sort(key=lambda x: x[0])
            beam[i] = beam[i][:beam_size]

        primer = fonemas_seq[i]

        # Saltar SIL sin costo
        if primer == 'SIL':
            if beam[i + 1] is None:
                beam[i + 1] = []
            for entry in beam[i]:
                beam[i + 1].append(list(entry))
            continue

        # Candidatas: palabras cuyo primer fonema = primer (o fonemas similares)
        candidatas_exactas = lexico_inv.get(primer, [])

        # También buscar con el fonema siguiente si hay confusión fonémica frecuente
        # (el phone-loop puede confundir fonemas adyacentes)
        candidatas_fuzzy = []
        if tol > 0:
            # Buscar palabras que empiecen con cualquier fonema pero encajen
            # con tol=1 en el segmento
            for f_alt, cands in lexico_inv.items():
                if f_alt == primer:
                    continue
                for (palabra, fons) in cands:
                    j = i + len(fons)
                    if j > n:
                        continue
                    if _edit_dist(fonemas_seq[i:j], fons) <= tol:
                        candidatas_fuzzy.append((palabra, fons, 1))  # penalización por fuzzy

        for (palabra, fons) in candidatas_exactas:
            j = i + len(fons)
            if j > n:
                continue

            # Verificar: match exacto O dentro de tolerancia
            seg = fonemas_seq[i:j]
            ed = _edit_dist(seg, fons)
            if ed > tol:
                continue

            # Score acústico AM: Viterbi fonémico sobre los frames de esta palabra
            if frame_ranges and i < len(frame_ranges) and (j-1) < len(frame_ranges):
                t_ini = frame_ranges[i][0]
                t_fin = frame_ranges[j - 1][1]
                obs_seg = obs[t_ini : t_fin + 1]
            else:
                # fallback: dividir frames uniformemente
                t_ini = int(i / n * T)
                t_fin = int(j / n * T)
                obs_seg = obs[t_ini:t_fin + 1]

            if len(obs_seg) >= 3:
                am_score, _ = _viterbi_fonemico(obs_seg, fons, inventario)
                # Normalizar por número de frames para que palabras largas
                # no sean penalizadas por tener más frames
                am_cost = -am_score / max(len(obs_seg), 1)
            else:
                am_cost = 50.0   # muy poco audio → penalizar

            for entry in beam[i]:
                prev_cost, n_words, prev_words = entry
                if n_words >= max_palabras:
                    continue

                # LM score
                anterior = prev_words[-1] if prev_words else None
                if anterior is None:
                    p_lm = hmm.prob_palabra(palabra, pos_anterior=None)
                else:
                    pos_prev = pos_tag_cached(anterior)
                    p_lm = hmm.prob_palabra(palabra, pos_anterior=pos_prev)
                lm_cost = -math.log(max(p_lm, 1e-20))

                # Penalización por fuzzy match
                fuzzy_pen = ed * 2.0

                # Costo combinado: AM es más fiable, LM es regularizador
                new_cost = prev_cost + am_cost + lambda_lm * lm_cost + fuzzy_pen

                if beam[j] is None:
                    beam[j] = []
                beam[j].append([new_cost, n_words + 1, prev_words + [palabra]])

        # Fuzzy candidatas externas (fonema inicial diferente)
        for (palabra, fons, _) in candidatas_fuzzy:
            j = i + len(fons)
            if j > n:
                continue
            if frame_ranges and i < len(frame_ranges) and (j-1) < len(frame_ranges):
                t_ini = frame_ranges[i][0]
                t_fin = frame_ranges[j - 1][1]
                obs_seg = obs[t_ini : t_fin + 1]
            else:
                t_ini = int(i / n * T)
                t_fin = int(j / n * T)
                obs_seg = obs[t_ini:t_fin + 1]

            if len(obs_seg) >= 3:
                am_score, _ = _viterbi_fonemico(obs_seg, fons, inventario)
                am_cost = -am_score / max(len(obs_seg), 1)
            else:
                am_cost = 50.0

            for entry in beam[i]:
                prev_cost, n_words, prev_words = entry
                if n_words >= max_palabras:
                    continue
                anterior = prev_words[-1] if prev_words else None
                if anterior is None:
                    p_lm = hmm.prob_palabra(palabra, pos_anterior=None)
                else:
                    pos_prev = pos_tag_cached(anterior)
                    p_lm = hmm.prob_palabra(palabra, pos_anterior=pos_prev)
                lm_cost = -math.log(max(p_lm, 1e-20))
                ed2 = _edit_dist(fonemas_seq[i:j], fons)
                fuzzy_pen = ed2 * 2.0
                new_cost = prev_cost + am_cost + lambda_lm * lm_cost + fuzzy_pen
                if beam[j] is None:
                    beam[j] = []
                beam[j].append([new_cost, n_words + 1, prev_words + [palabra]])

        # Fallback: saltar fonema desconocido (costo alto, para que sea último recurso)
        skip_cost = 15.0
        if beam[i + 1] is None:
            beam[i + 1] = []
        for entry in beam[i]:
            prev_cost, n_words, prev_words = entry
            beam[i + 1].append([prev_cost + skip_cost, n_words, prev_words])

    # ── 6. Extraer mejor hipótesis (desde posición más avanzada) ──────────
    mejor_palabras: list[str] = []
    mejor_costo = float('inf')

    # Buscar desde n hacia 0, preferir posiciones más avanzadas
    for pos in range(n, max(n - 5, -1), -1):
        if beam[pos] is not None and beam[pos]:
            beam[pos].sort(key=lambda x: x[0])
            cand_cost, _, cand_words = beam[pos][0]
            if cand_words:   # evitar retornar lista vacía
                mejor_palabras = cand_words
                mejor_costo    = cand_cost
                if verbose:
                    print(f"         Mejor hipótesis en posición {pos}/{n} "
                          f"(costo={mejor_costo:.2f}, {len(mejor_palabras)} palabras)")
                break

    resultado = " ".join(mejor_palabras)
    if verbose:
        print(f"\n  > Transcripción guiada: '{resultado}'\n")
    return resultado

# ──────────────────────────────────────────────────────────────────────────────
# Utilidad: siguiente palabra más probable dado un contexto
# ──────────────────────────────────────────────────────────────────────────────

def predecir_siguiente(
    palabras_previas: list[str],
    hmm: HMMLenguaje,
    top_n: int = 5,
) -> list[tuple[str, float]]:
    """
    Dado un contexto (lista de palabras previas), devuelve las `top_n`
    palabras siguientes más probables según el HMM de lenguaje.
    """
    anterior = palabras_previas[-1].upper() if palabras_previas else "<s>"
    if anterior == "<s>":
        pos_prev = None
    else:
        pos_prev = pos_tag_cached(anterior)
        
    scores = {}
    for pos in hmm.estados:
        emisiones = hmm.B.get(pos, {})
        for palabra in emisiones.keys():
            if palabra not in scores:
                p_word = hmm.prob_palabra(palabra, pos_anterior=pos_prev)
                scores[palabra] = p_word
                
    candidatos = list(scores.items())
    candidatos.sort(key=lambda x: -x[1])
    return candidatos[:top_n]


# ──────────────────────────────────────────────────────────────────────────────
# CLI  —  uso directo: python Decoder.py audio.wav
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # ── Rutas por defecto ──
    RUTA_ACUSTICO = "modelo_acustico.pkl"
    RUTA_HMM      = "hmm_lenguaje.pkl"
    RUTA_LEXICO   = "lexicon.csv"

    if len(sys.argv) < 2:
        print("Uso: python Decoder.py <audio> [acustico.pkl] [hmm_lenguaje.pkl] [lexicon.csv]")
        print()
        print("Ejemplo:")
        print("  python Decoder.py mi_audio.wav")
        print("  python Decoder.py mi_audio.wav modelo_acustico.pkl hmm_lenguaje.pkl lexicon.csv")
        sys.exit(1)

    ruta_audio = sys.argv[1]
    if len(sys.argv) > 2:
        RUTA_ACUSTICO = sys.argv[2]
    if len(sys.argv) > 3:
        RUTA_HMM = sys.argv[3]
    if len(sys.argv) > 4:
        RUTA_LEXICO = sys.argv[4]

    print("Cargando modelos...")
    inventario, hmm = cargar_modelos(RUTA_ACUSTICO, RUTA_HMM)
    lexico = cargar_lexico(RUTA_LEXICO)
    print(f"  Fonemas  : {len(inventario)}")
    print(f"  Palabras en HMM: {len(hmm.vocabulario)}")
    print(f"  Palabras en léxico: {len(lexico)}")
    print()

    # Decodificación estándar (más rápida)
    texto = reconocer(
        ruta_audio  = ruta_audio,
        inventario  = inventario,
        hmm         = hmm,
        lexico      = lexico,
        lambda_lm   = 0.3,
        verbose     = True,
    )
    print(f"Resultado final: {texto}")

    # Predicción de siguiente palabra (demo)
    palabras = texto.split()
    if palabras:
        print(f"\nSiguiente palabra más probable después de '{palabras[-1]}':")
        for w, p in predecir_siguiente(palabras, hmm, top_n=5):
            print(f"  {w:<20} p={p:.4f}")