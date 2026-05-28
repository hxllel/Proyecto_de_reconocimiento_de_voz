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

import pickle
import math
import numpy as np
import librosa
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# Carga de modelos
# ──────────────────────────────────────────────────────────────────────────────

def cargar_modelos(ruta_acustico: str, ruta_markov: str):
    with open(ruta_acustico, "rb") as f:
        inventario = pickle.load(f)
    with open(ruta_markov, "rb") as f:
        markov = pickle.load(f)
    return inventario, markov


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
    except ImportError:
        static_mfcc = librosa.feature.mfcc(
            y=audio, sr=sr,
            n_mfcc=13,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window="hamming",
        ).T  # (T, 13)
        delta = _calcular_deltas_fallback(static_mfcc)
        delta_delta = _calcular_deltas_fallback(delta)
        mfccs = np.hstack((static_mfcc, delta, delta_delta))
    return np.array(mfccs, dtype=np.float64)


def cargar_audio(ruta: str, sr: int = 16_000) -> np.ndarray:
    audio, _ = librosa.load(ruta, sr=sr, mono=True)
    return audio


# ──────────────────────────────────────────────────────────────────────────────
# Emisión log-gaussiana  (vectorizada, estable)
# ──────────────────────────────────────────────────────────────────────────────

def _log_emision(obs: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    """
    obs    : (T, D)
    means  : (N, D)   — N estados del HMM concatenado
    vars_  : (N, D)
    return : (T, N)   log P(obs_t | estado_n)
    """
    vars_ = np.maximum(vars_, 1e-6)
    diff  = obs[:, np.newaxis, :] - means[np.newaxis, :, :]   # (T, N, D)
    log_b = -0.5 * (np.log(2.0 * np.pi * vars_) + diff ** 2 / vars_)
    return log_b.sum(axis=2)                                   # (T, N)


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

    # Construir medias y varianzas
    all_means = []
    all_vars = []
    for f in fonemas_unicos:
        all_means.extend(inventario[f]["means"])
        all_vars.extend(inventario[f]["vars"])
    means_a = np.array(all_means, dtype=np.float64)
    vars_a = np.maximum(np.array(all_vars, dtype=np.float64), 1e-6)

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

    log_B = _log_emision(obs, means_a, vars_a)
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
    obs:       np.ndarray,        # (T, 13)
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

    # ── Construir matrices del HMM concatenado ──
    all_means = []
    all_vars  = []
    for f in fonemas:
        hmm = inventario[f]
        all_means.extend(hmm["means"])   # 3 filas de (13,)
        all_vars.extend(hmm["vars"])

    means_a = np.array(all_means, dtype=np.float64)   # (N_estados, 13)
    vars_a  = np.array(all_vars,  dtype=np.float64)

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
    log_B = _log_emision(obs, means_a, vars_a)           # (T, N_estados)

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

def _log_prob_bigrama(
    palabras: list[str],
    markov:   dict,
    lambda_lm: float = 0.3,     # peso del modelo de lenguaje
    unk_log_prob: float = -20.0,
) -> float:
    """
    Calcula log P(palabras) según el bigrama.
    Retorna la suma de log-probabilidades.
    """
    score    = 0.0
    anterior = "<s>"
    for palabra in palabras:
        if anterior in markov and palabra in markov[anterior]:
            p = markov[anterior][palabra]["probabilidad"]
            score += math.log(max(p, 1e-20))
        else:
            score += unk_log_prob
        anterior = palabra
    # Probabilidad del fin de secuencia
    if anterior in markov and "</s>" in markov[anterior]:
        p = markov[anterior]["</s>"]["probabilidad"]
        score += math.log(max(p, 1e-20))
    return score * lambda_lm


# ──────────────────────────────────────────────────────────────────────────────
# Decodificador principal
# ──────────────────────────────────────────────────────────────────────────────

def reconocer(
    ruta_audio:     str,
    inventario:     dict,
    markov:         dict,
    lexico:         dict,
    fonemas_unicos: list[str] | None = None,
    lambda_lm:      float = 0.3,
    verbose:        bool  = True,
) -> str:
    """
    Reconoce el habla en `ruta_audio` y devuelve el texto transcrito.

    Parámetros
    ----------
    ruta_audio     : ruta al archivo de audio (.wav / .mp3 / .ogg / etc.)
    inventario     : modelo acústico cargado con cargar_modelos()
    markov         : modelo de Markov cargado con cargar_modelos()
    lexico         : léxico cargado con cargar_lexico()
    fonemas_unicos : lista de fonemas válidos (opcional; se infiere del inventario)
    lambda_lm      : peso del modelo de lenguaje en el rescoring [0, 1]
    verbose        : imprime información de diagnóstico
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

    # ── 4. Rescoring con modelo de Markov ─────────────────────────────────────
    if verbose:
        print("[4/4] Rescoring con modelo de Markov...")

    # Si el léxico produjo palabras, calcular score LM
    if palabras:
        score_lm = _log_prob_bigrama(palabras, markov, lambda_lm)
        if verbose:
            print(f"      Score LM: {score_lm:.4f}")
    else:
        if verbose:
            print("      Sin hipótesis de palabras.")

    resultado = " ".join(palabras)
    if verbose:
        print(f"\n  ▶ Transcripción: '{resultado}'\n")
    return resultado


# ──────────────────────────────────────────────────────────────────────────────
# Decodificación guiada por léxico  (mejor para vocabulario cerrado)
# ──────────────────────────────────────────────────────────────────────────────

def reconocer_guiado(
    ruta_audio:  str,
    inventario:  dict,
    markov:      dict,
    lexico:      dict,
    beam_size:   int   = 10,
    lambda_lm:   float = 0.5,
    max_palabras: int  = 30,
    verbose:     bool  = True,
) -> str:
    """
    Decodificación con beam search a nivel de palabra.

    En cada paso expande las `beam_size` hipótesis más probables añadiendo
    una nueva palabra del léxico. El score combinado es:

        score = score_acústico + lambda_lm * score_LM

    Esta función es más lenta pero más precisa que reconocer().
    """
    if verbose:
        print(f"[Guiado] Cargando audio: {ruta_audio}")
    audio = cargar_audio(ruta_audio)
    obs   = extraer_mfcc(audio)
    T     = len(obs)
    if verbose:
        print(f"         Frames: {T}")

    # Pre-calcular score acústico para cada palabra del léxico
    # score_acustico[palabra] = log-verosimilitud del Viterbi de esa palabra
    if verbose:
        print("         Pre-calculando scores acústicos por palabra...")

    cache_score: dict[str, float] = {}

    def score_palabra(palabra: str) -> float:
        if palabra in cache_score:
            return cache_score[palabra]
        fonemas = lexico.get(palabra)
        if not fonemas:
            cache_score[palabra] = -1e9
            return -1e9
        sc, _ = _viterbi_fonemico(obs, fonemas, inventario)
        cache_score[palabra] = sc
        return sc

    # Beam: lista de (score_total, palabras, frame_actual)
    # Empieza con hipótesis vacía
    beam = [(0.0, [], 0)]

    for step in range(max_palabras):
        nuevas = []
        for score_total, palabras_hasta_ahora, frame_inicio in beam:
            anterior = palabras_hasta_ahora[-1] if palabras_hasta_ahora else "<s>"

            # Candidatos del modelo de Markov
            if anterior in markov:
                candidatos = list(markov[anterior].keys())
            else:
                candidatos = list(lexico.keys())[:beam_size * 5]

            for palabra in candidatos:
                if palabra in ("</s>", "<s>"):
                    continue
                if palabra not in lexico:
                    continue

                sc_ac = score_palabra(palabra)
                sc_lm = math.log(
                    max(markov.get(anterior, {}).get(
                        palabra, {"probabilidad": 1e-20}
                    )["probabilidad"], 1e-20)
                )
                nuevo_score = score_total + sc_ac + lambda_lm * sc_lm
                nuevas.append((nuevo_score, palabras_hasta_ahora + [palabra], 0))

        if not nuevas:
            break

        # Mantener solo el beam
        nuevas.sort(key=lambda x: -x[0])
        beam = nuevas[:beam_size]

        if verbose and step < 3:
            top = beam[0]
            print(f"         Paso {step+1}: '{' '.join(top[1])}'  score={top[0]:.2f}")

        # Condición de parada: la mejor hipótesis termina con </s>
        if beam[0][1] and beam[0][1][-1] == "</s>":
            break

    mejor = beam[0][1] if beam else []
    resultado = " ".join(mejor)
    if verbose:
        print(f"\n  ▶ Transcripción guiada: '{resultado}'\n")
    return resultado


# ──────────────────────────────────────────────────────────────────────────────
# Utilidad: siguiente palabra más probable dado un contexto
# ──────────────────────────────────────────────────────────────────────────────

def predecir_siguiente(
    palabras_previas: list[str],
    markov: dict,
    top_n: int = 5,
) -> list[tuple[str, float]]:
    """
    Dado un contexto (lista de palabras previas), devuelve las `top_n`
    palabras siguientes más probables según el bigrama.

    Ejemplo:
        predecir_siguiente(["EL", "GATO"], markov, top_n=3)
        # [('COME', 0.42), ('DUERME', 0.18), ('CORRE', 0.09)]
    """
    anterior = palabras_previas[-1].upper() if palabras_previas else "<s>"
    # Preservar tokens especiales tal como están en el modelo
    if anterior not in markov and anterior.lower() in ("<s>", "</s>"):
        anterior = anterior.lower()
    if anterior not in markov:
        return []
    candidatos = [
        (w, d["probabilidad"])
        for w, d in markov[anterior].items()
        if w not in ("</s>", "<s>")
    ]
    candidatos.sort(key=lambda x: -x[1])
    return candidatos[:top_n]


# ──────────────────────────────────────────────────────────────────────────────
# CLI  —  uso directo: python Viterbi.py audio.wav
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # ── Rutas por defecto ──
    RUTA_ACUSTICO = "modelo_acustico.pkl"
    RUTA_MARKOV   = "modelo_markov.pkl"
    RUTA_LEXICO   = "lexicon.csv"

    if len(sys.argv) < 2:
        print("Uso: python Viterbi.py <audio> [acustico.pkl] [markov.pkl] [lexicon.csv]")
        print()
        print("Ejemplo:")
        print("  python Viterbi.py mi_audio.wav")
        print("  python Viterbi.py mi_audio.wav modelo_acustico.pkl modelo_markov.pkl lexicon.csv")
        sys.exit(1)

    ruta_audio = sys.argv[1]
    if len(sys.argv) > 2:
        RUTA_ACUSTICO = sys.argv[2]
    if len(sys.argv) > 3:
        RUTA_MARKOV = sys.argv[3]
    if len(sys.argv) > 4:
        RUTA_LEXICO = sys.argv[4]

    print("Cargando modelos...")
    inventario, markov = cargar_modelos(RUTA_ACUSTICO, RUTA_MARKOV)
    lexico = cargar_lexico(RUTA_LEXICO)
    print(f"  Fonemas  : {len(inventario)}")
    print(f"  Palabras en Markov: {len(markov)}")
    print(f"  Palabras en léxico: {len(lexico)}")
    print()

    # Decodificación estándar (más rápida)
    texto = reconocer(
        ruta_audio  = ruta_audio,
        inventario  = inventario,
        markov      = markov,
        lexico      = lexico,
        lambda_lm   = 0.3,
        verbose     = True,
    )
    print(f"Resultado final: {texto}")

    # Predicción de siguiente palabra (demo)
    palabras = texto.split()
    if palabras:
        print(f"\nSiguiente palabra más probable después de '{palabras[-1]}':")
        for w, p in predecir_siguiente(palabras, markov, top_n=5):
            print(f"  {w:<20} p={p:.4f}")