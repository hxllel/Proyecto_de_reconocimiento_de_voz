import pickle
import nltk
import pandas as pd
import csv
from collections import defaultdict, Counter
import numpy as np

nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('punkt', quiet=True)

# ── utilidades ────────────────────────────────────────────────────────────────

def limpiar_texto(texto: str) -> str:
    texto = texto.upper()
    for k, v in {"Á":"A","É":"E","Í":"I","Ó":"O","Ú":"U","Ü":"U"}.items():
        texto = texto.replace(k, v)
    for ch in ".,;:!?¿¡()\"'[]{}":
        texto = texto.replace(ch, "")
    return texto.strip()


def cargar_corpus(archivo: str) -> list[str]:
    print("Leyendo TSV...")
    df = pd.read_csv(
        archivo, sep='\t', usecols=['sentence'],
        quoting=csv.QUOTE_NONE, on_bad_lines='skip'
    )
    return [f for frase in df['sentence'].dropna()
            if (f := limpiar_texto(frase))]


# ── etiquetado POS ────────────────────────────────────────────────────────────

# Mapa reducido: colapsa las ~36 etiquetas Penn a 8 categorías propias del español
_POS_MAP = {
    "NN":"SUST", "NNS":"SUST", "NNP":"PROP", "NNPS":"PROP",
    "VB":"VERB", "VBD":"VERB", "VBG":"VERB", "VBN":"VERB",
    "VBP":"VERB", "VBZ":"VERB",
    "JJ":"ADJ",  "JJR":"ADJ",  "JJS":"ADJ",
    "RB":"ADV",  "RBR":"ADV",  "RBS":"ADV",
    "DT":"DET",  "PRP":"PRON", "PRP$":"PRON",
    "IN":"PREP", "CC":"CONJ",
}

def pos_tag(palabra: str) -> str:
    """Etiqueta UNA palabra; colapsa a categoría reducida."""
    raw = nltk.pos_tag([palabra.lower()])[0][1]
    return _POS_MAP.get(raw, "OTRO")


# ── HMM ──────────────────────────────────────────────────────────────────────

class HMMLenguaje:
    """
    HMM bigrama para modelado de lenguaje en ASR.

    Estados ocultos : etiquetas POS  (ej. SUST, VERB, ADJ…)
    Observaciones   : palabras del vocabulario

    Parámetros
    ----------
    A  : P(pos_t | pos_{t-1})          — matriz de transición
    B  : P(palabra | pos)              — matriz de emisión
    pi : P(pos_0)                      — distribución inicial
    """

    # tokens especiales
    START = "<s>"
    END   = "</s>"

    def __init__(self):
        # conteos crudos
        self._trans  : Counter = Counter()   # (pos_prev, pos_cur)
        self._emis   : Counter = Counter()   # (pos, palabra)
        self._init   : Counter = Counter()   # pos inicial
        self._pos_cnt: Counter = Counter()   # total por pos

        # probabilidades (se calculan en fit)
        self.A  : dict = {}   # trans[pos_prev][pos_cur]  → prob
        self.B  : dict = {}   # emis[pos][palabra]        → prob
        self.pi : dict = {}   # init[pos]                 → prob

        self.vocabulario : set  = set()
        self.estados     : set  = set()
        self._listo      : bool = False

    # ── entrenamiento ─────────────────────────────────────────────────────────

    def fit(self, corpus: list[str], verbose: bool = True) -> "HMMLenguaje":
        """Estima A, B y π a partir del corpus."""
        total_frases = len(corpus)
        for i, frase in enumerate(corpus):
            if verbose and i % 10_000 == 0:
                print(f"  Procesando frase {i}/{total_frases}…", end="\r")

            palabras = frase.split()
            if not palabras:
                continue

            tags = [pos_tag(p) for p in palabras]

            # distribución inicial
            self._init[tags[0]] += 1

            for t, (palabra, pos) in enumerate(zip(palabras, tags)):
                self.vocabulario.add(palabra)
                self.estados.add(pos)
                self._emis[(pos, palabra)] += 1
                self._pos_cnt[pos] += 1

                if t > 0:
                    self._trans[(tags[t-1], pos)] += 1

        if verbose:
            print(f"\n  Frases procesadas: {total_frases}")
            print(f"  Vocabulario: {len(self.vocabulario):,} palabras")
            print(f"  Estados POS: {self.estados}")

        self._calcular_probabilidades()
        self._listo = True
        return self

    def _calcular_probabilidades(self):
        """Convierte conteos a probabilidades (suavizado +1 de Laplace)."""
        n_estados = len(self.estados)
        n_vocab   = len(self.vocabulario)

        # π  — distribución inicial
        total_init = sum(self._init.values())
        self.pi = {
            pos: (cnt + 1) / (total_init + n_estados)
            for pos, cnt in self._init.items()
        }

        # A  — transiciones POS → POS
        self.A = defaultdict(dict)
        for (p_prev, p_cur), cnt in self._trans.items():
            denom = self._pos_cnt[p_prev] + n_estados
            self.A[p_prev][p_cur] = (cnt + 1) / denom

        # B  — emisiones POS → palabra
        self.B = defaultdict(dict)
        for (pos, palabra), cnt in self._emis.items():
            denom = self._pos_cnt[pos] + n_vocab
            self.B[pos][palabra] = (cnt + 1) / denom

    # ── inferencia ────────────────────────────────────────────────────────────

    def prob_palabra(self, palabra: str, pos_anterior: str | None = None) -> float:
        """
        P(palabra) marginalizada sobre todos los estados POS.
        Si se conoce pos_anterior, condiciona las transiciones.
        """
        if not self._listo:
            raise RuntimeError("Llama a .fit() antes de predecir.")

        total = 0.0
        for pos in self.estados:
            # prob de estar en este estado
            if pos_anterior is None:
                p_estado = self.pi.get(pos, 1e-10)
            else:
                p_estado = self.A.get(pos_anterior, {}).get(pos, 1e-10)

            # prob de emitir la palabra desde este estado
            p_emision = self.B.get(pos, {}).get(palabra, 1e-10)

            total += p_estado * p_emision

        return total

    def top_n_siguientes(self, contexto: str, n: int = 10) -> list[tuple[str, float]]:
        """Devuelve las n palabras más probables dado el contexto (última palabra)."""
        pos_ctx = pos_tag(contexto)
        scores = {
            palabra: self.prob_palabra(palabra, pos_anterior=pos_ctx)
            for palabra in self.vocabulario
        }
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]

    def viterbi(self, palabras: list[str]) -> list[str]:
        """
        Decodificación Viterbi: secuencia de POS más probable para una oración.
        Útil para re-scoring en ASR.
        """
        estados = list(self.estados)
        T = len(palabras)

        # log-probabilidades para evitar underflow
        delta = [{} for _ in range(T)]
        psi   = [{} for _ in range(T)]

        # inicialización
        for s in estados:
            delta[0][s] = (
                np.log(self.pi.get(s, 1e-10)) +
                np.log(self.B.get(s, {}).get(palabras[0], 1e-10))
            )
            psi[0][s] = None

        # recursión
        for t in range(1, T):
            for s in estados:
                probs = {
                    s_prev: delta[t-1][s_prev] +
                            np.log(self.A.get(s_prev, {}).get(s, 1e-10))
                    for s_prev in estados
                }
                mejor = max(probs, key=probs.get)
                delta[t][s] = probs[mejor] + np.log(
                    self.B.get(s, {}).get(palabras[t], 1e-10)
                )
                psi[t][s] = mejor

        # retroceso
        seq = [max(delta[T-1], key=delta[T-1].get)]
        for t in range(T-1, 0, -1):
            seq.append(psi[t][seq[-1]])
        return list(reversed(seq))

    # ── persistencia ──────────────────────────────────────────────────────────

    def guardar(self, ruta: str = "hmm_lenguaje.pkl"):
        with open(ruta, "wb") as f:
            pickle.dump(self, f)
        print(f"Modelo guardado en '{ruta}'.")

    @staticmethod
    def cargar(ruta: str = "hmm_lenguaje.pkl") -> "HMMLenguaje":
        with open(ruta, "rb") as f:
            modelo = pickle.load(f)
        print(f"Modelo cargado desde '{ruta}'.")
        return modelo


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    datos = cargar_corpus(
        "./ds/cv-corpus-25.0-2026-03-09/es/train.tsv"
    )

    print("Entrenando HMM…")
    hmm = HMMLenguaje().fit(datos)
    hmm.guardar("hmm_lenguaje.pkl")

    # ── ejemplo 1: probabilidad de una palabra dado contexto ──────────────
    ctx, palabra = "TODOS", "LOS"
    p = hmm.prob_palabra(palabra, pos_anterior=pos_tag(ctx))
    print(f"\nP({palabra} | contexto='{ctx}') = {p:.6f}")

    # ── ejemplo 2: top-10 palabras más probables tras "TODOS" ─────────────
    print(f"\nTop-10 siguientes a '{ctx}':")
    for w, prob in hmm.top_n_siguientes(ctx, n=10):
        print(f"  {w:<20} P={prob:.6f}")

    # ── ejemplo 3: Viterbi sobre una oración ──────────────────────────────
    oracion = "TODOS LOS NINOS JUEGAN EN EL PARQUE".split()
    tags    = hmm.viterbi(oracion)
    print("\nViterbi POS-tagging:")
    for w, t in zip(oracion, tags):
        print(f"  {w:<20} → {t}")

    # ── carga desde disco ─────────────────────────────────────────────────
    hmm2 = HMMLenguaje.cargar("hmm_lenguaje.pkl")
    print("\nModelo recargado OK:", type(hmm2))


if __name__ == "__main__":
    main()