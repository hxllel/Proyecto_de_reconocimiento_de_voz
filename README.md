# Sistema de Reconocimiento de Voz en Español

Reconocedor automático de voz (ASR) para español, construido **desde cero** con el enfoque clásico de **Modelos Ocultos de Markov (HMM)**. Convierte un audio (grabado con el micrófono o cargado desde un archivo `.wav` / `.mp3`) en texto.

El sistema tiene los componentes de un reconocedor tradicional, cada uno en su propio módulo:

1. **Front-end acústico**: extracción de características MFCC con sus deltas.
2. **Modelo acústico**: un HMM de 3 estados por fonema con mezclas gaussianas (GMM), entrenado con Baum-Welch.
3. **Léxico**: diccionario de pronunciación palabra → fonemas, generado con reglas ortográficas del español.
4. **Modelo de lenguaje**: un HMM sobre categorías gramaticales (POS) que estima qué palabra es más probable dado el contexto.
5. **Decodificador**: Viterbi sobre fonemas más alineación con el léxico y *rescoring* con el modelo de lenguaje.

Los modelos se entrenaron con el corpus en español de **Mozilla Common Voice**.

---

## Tabla de contenido

- [Características](#características)
- [Tecnologías](#tecnologías)
- [Arquitectura](#arquitectura)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Módulos](#módulos)
- [Inventario de fonemas](#inventario-de-fonemas)
- [Instalación](#instalación)
- [Uso](#uso)
- [Entrenamiento de los modelos](#entrenamiento-de-los-modelos)
- [Parámetros principales](#parámetros-principales)

---

## Características

- **Transcripción de voz a texto** en español a partir de un archivo de audio o de una grabación en vivo.
- **Menú interactivo** en consola: grabar, transcribir un archivo o entrenar el modelo.
- **Grabación desde el micrófono** a 16 kHz con duración configurable.
- **Extracción de MFCC implementada a mano**: pre-énfasis, ventana de Hamming, FFT, banco de filtros Mel y DCT, más deltas y delta-deltas (39 coeficientes) normalizados por utterance (CMVN).
- **Modelo acústico HMM-GMM** de 3 estados *left-to-right* por fonema, con 8 gaussianas por estado.
- **Entrenamiento Baum-Welch (Forward-Backward)** paralelizado en CPU con `multiprocessing` y acelerado en **GPU con PyTorch/CUDA** cuando hay una disponible.
- **Checkpoints por iteración** (`inventario_iterN.pkl`): el entrenamiento se reanuda donde se quedó y se detiene solo al converger.
- **Validación con WER** (*Word Error Rate*) en cada iteración sobre el conjunto de prueba, guardando el mejor modelo.
- **Detección de actividad de voz (VAD)** por energía para separar habla de silencio.
- **Conversión grafema → fonema** con las reglas del español latinoamericano (`CH`, `LL`, `RR`, `QU`, `C`/`G` ante e/i, `H` muda, `Z`→`S`, `X`→`KS`, etc.).
- **Modelo de lenguaje HMM por categorías gramaticales** con predicción de la siguiente palabra y etiquetado Viterbi.
- **Dos modos de decodificación**:
  - **Estándar** (`reconocer`): *phone loop* Viterbi, alineación con el léxico y *rescoring* con el modelo de lenguaje. Es el más rápido.
  - **Guiado** (`reconocer_guiado`): búsqueda *beam* guiada por el léxico, con puntuación acústica y de lenguaje combinada.

---

## Tecnologías

| Tecnología | Uso |
|---|---|
| **Python 3.10+** | Lenguaje principal |
| [NumPy](https://numpy.org/) | Álgebra vectorizada para MFCC, GMM, Forward-Backward y Viterbi |
| [SciPy](https://scipy.org/) | FFT, DCT y escritura de archivos WAV |
| [librosa](https://librosa.org/) | Carga y remuestreo de audio (`.wav`, `.mp3`) |
| [soundfile](https://python-soundfile.readthedocs.io/) / [audioread](https://github.com/beetbox/audioread) / [pydub](https://github.com/jiaaro/pydub) | Lectura de formatos de audio |
| [sounddevice](https://python-sounddevice.readthedocs.io/) | Grabación desde el micrófono |
| [PyTorch](https://pytorch.org/) (CUDA 11.8) | Aceleración en GPU del entrenamiento (opcional) |
| [pandas](https://pandas.pydata.org/) | Lectura del corpus (archivos `.tsv` de Common Voice) |
| [NLTK](https://www.nltk.org/) | Etiquetado gramatical (POS) para el modelo de lenguaje |
| [scikit-learn](https://scikit-learn.org/), [matplotlib](https://matplotlib.org/) | Utilidades y visualización |
| `pickle` | Guardado de los modelos entrenados |
| [Mozilla Common Voice](https://commonvoice.mozilla.org/es) (es, v25.0) | Corpus de entrenamiento y validación |

---

## Arquitectura

```
          Audio (.wav / .mp3 / micrófono)
                       │
                       ▼
        ┌──────────────────────────────┐
        │  AcusticFrontEnd.py          │  Pre-énfasis → Hamming (25 ms / 10 ms)
        │  Extracción de MFCC          │  → FFT → Banco Mel (26) → log → DCT (13)
        └──────────────┬───────────────┘  → Δ + ΔΔ → CMVN  ⇒  (T × 39)
                       │
                       ▼
        ┌──────────────────────────────┐
        │  Modelo acústico             │  HMM 3 estados × 25 fonemas
        │  modelo_acustico.pkl         │  GMM de 8 componentes por estado
        └──────────────┬───────────────┘
                       │  Viterbi phone loop → secuencia de fonemas
                       ▼
        ┌──────────────────────────────┐
        │  Léxico (lexicon.csv)        │  Alineación fonemas → palabras
        └──────────────┬───────────────┘
                       │  hipótesis de palabras
                       ▼
        ┌──────────────────────────────┐
        │  Modelo de lenguaje          │  HMM POS: P(palabra | categoría anterior)
        │  hmm_lenguaje.pkl            │  Rescoring con peso λ
        └──────────────┬───────────────┘
                       ▼
                 Transcripción
```

---

## Estructura del proyecto

```
Proyecto_de_reconocimiento_de_voz/
├── Main.py                  # Menú interactivo (grabar / transcribir / entrenar)
├── AcusticFrontEnd.py       # Extracción de características MFCC + Δ + ΔΔ
├── AcusticModel.py          # Entrenamiento del modelo acústico HMM-GMM (Baum-Welch)
├── Lexicon.py               # Conversión grafema→fonema y generación de lexicon.csv
├── LanguageModel.py         # Modelo de lenguaje HMM por categorías gramaticales
├── Decoder.py               # Decodificadores estándar y guiado; CLI
├── test_decoder.py          # Prueba de ambos decodificadores con un audio de ejemplo
├── Requirements.txt         # Dependencias de Python
│
├── lexicon.csv              # Léxico de pronunciación (palabra, [fonemas])
├── modelo_acustico.pkl      # Modelo acústico final
├── inventario_iter0..15.pkl # Checkpoints del modelo acústico por iteración
├── hmm_lenguaje.pkl         # Modelo de lenguaje entrenado
├── modelo_markov.pkl        # Modelo de Markov adicional (ningún script actual lo usa)
│
└── test_audios/             # Audios de prueba (clips de Common Voice + grabaciones)
```

---

## Módulos

### `AcusticFrontEnd.py`: front-end acústico

Convierte la señal de audio en una matriz de características `(T, 39)`.

| Función | Descripción |
|---|---|
| `PreEmphasis` | Filtro `y[n] = x[n] − 0.97·x[n−1]` que refuerza las altas frecuencias (fricativas). |
| `windowing_cpu` | Divide la señal en tramas de 25 ms con desplazamiento de 10 ms y ventana de Hamming (vectorizado con *stride tricks*). |
| `mel_filter_bank` | Construye un banco de 26 filtros triangulares en escala Mel. |
| `calcular_deltas` | Calcula las derivadas temporales (Δ y ΔΔ) de los coeficientes. |
| `AcusticFrontEnd` | Pipeline completo: 13 MFCC + 13 Δ + 13 ΔΔ con normalización de media y varianza. |

### `AcusticModel.py`: modelo acústico

Entrena un HMM-GMM por fonema con el algoritmo de Baum-Welch.

- **Topología**: 3 estados *left-to-right* por fonema; cada estado emite con una mezcla de 8 gaussianas diagonales.
- **Modelo de frase**: concatena los HMM de los fonemas de la transcripción (`SIL … SIL`).
- **Forward-Backward** en CPU (`_hmm_cpu`) o en GPU (`_hmm_gpu`, PyTorch), con escalado para evitar *underflow*.
- **Re-estimación** de pesos, medias y varianzas a partir de las ocupaciones acumuladas (`_acumular_*`, `_merge_resultados`).
- **Paralelismo**: un `Pool` de procesos para cargar audio y otro para el Forward-Backward por lotes.
- **VAD** (`_vad_segmentar`) para separar segmentos de habla y de silencio.
- **Validación** (`validar`): decodifica con Viterbi y calcula el WER en cada iteración.
- **`Entrenamiento()`**: bucle principal con reanudación desde checkpoints, *early stopping* por convergencia de las medias y selección del mejor modelo según el WER.

### `Lexicon.py`: léxico de pronunciación

- `normalizar_texto`: pasa a mayúsculas y elimina signos de puntuación, conservando acentos y `Ñ`.
- `texto_a_fonemas`: aplica reglas ortográficas del español para obtener la transcripción fonémica de cada palabra.
- `preparar_secuencia_entrenamiento`: genera la secuencia `SIL + fonemas + SIL` de una frase.
- `main()`: recorre todas las frases del corpus de entrenamiento y genera `lexicon.csv`.

### `LanguageModel.py`: modelo de lenguaje

La clase `HMMLenguaje` modela el lenguaje como un HMM cuyos estados ocultos son categorías gramaticales (SUST, VERB, ADJ, ADV, DET, PRON, PREP, CONJ, PROP, OTRO) y cuyas observaciones son las palabras.

| Método | Descripción |
|---|---|
| `fit(corpus)` | Estima la distribución inicial π, las transiciones A entre categorías y las emisiones B (categoría → palabra). |
| `prob_palabra(palabra, pos_anterior)` | Probabilidad de una palabra dada la categoría anterior. |
| `top_n_siguientes(contexto, n)` | Las *n* palabras siguientes más probables. |
| `viterbi(palabras)` | Secuencia de categorías más probable para una oración. |
| `guardar` / `cargar` | Guardado y carga con `pickle`. |

El etiquetado usa `nltk.pos_tag` (tagger *averaged perceptron*, entrenado en inglés), que se descarga automáticamente la primera vez.

### `Decoder.py`: decodificador

| Función | Descripción |
|---|---|
| `cargar_modelos` / `cargar_lexico` | Cargan el modelo acústico, el de lenguaje y el léxico. |
| `cargar_audio` | Carga el audio a 16 kHz mono con librosa. |
| `extraer_mfcc` | Usa `AcusticFrontEnd`; si no está disponible, usa MFCC de librosa con los mismos parámetros. |
| `_viterbi_phone_loop` | Viterbi sobre un bucle libre de fonemas con penalización de inserción. |
| `_alineacion_a_palabras` | Convierte la secuencia de fonemas en palabras del léxico. |
| `reconocer` | Decodificación estándar con *rescoring* del modelo de lenguaje (λ = 0.3). |
| `reconocer_guiado` | Búsqueda *beam* guiada por el léxico (beam = 10, λ = 0.5) con distancia de edición fonémica. |
| `predecir_siguiente` | Predice las siguientes palabras más probables según el contexto. |

También se puede usar directamente desde la línea de comandos (ver [Uso](#uso)).

### `Main.py`: interfaz de consola

Menú con cuatro opciones:

1. **Grabar** un audio con el micrófono y transcribirlo.
2. **Cargar** un archivo `.wav` o `.mp3` y transcribirlo.
3. **Entrenar** el modelo acústico y guardarlo en `modelo_acustico.pkl`.
4. **Salir**.

Si no encuentra `modelo_acustico.pkl`, usa `inventario_iter15.pkl` como modelo acústico.

### `test_decoder.py`: pruebas

Carga los modelos y transcribe un audio de `test_audios/` con los dos decodificadores (estándar y guiado) para compararlos. Para probar otro audio, cambia la variable `ruta_audio`.

---

## Inventario de fonemas

El modelo acústico usa 25 unidades:

```
A  B  CH  D  E  F  G  I  J  K  L  LL  M  N  NH  O  P  R  RR  S  T  U  V  Y  SIL
```

`NH` representa la `Ñ` y `SIL` el silencio. Las vocales acentuadas se mapean a su vocal base.

---

## Instalación

### Requisitos

- Python 3.10 o superior
- **FFmpeg**, para leer archivos `.mp3`
- **PortAudio**, para grabar con el micrófono (`sounddevice`)
- *(Opcional)* GPU NVIDIA con CUDA 11.8, para acelerar el entrenamiento

En Debian/Ubuntu:

```bash
sudo apt install ffmpeg libportaudio2
```

### Pasos

1. Clonar el repositorio:

   ```bash
   git clone https://github.com/hxllel/Proyecto_de_reconocimiento_de_voz.git
   ```

   ```bash
   cd Proyecto_de_reconocimiento_de_voz
   ```

2. Crear y activar un entorno virtual:

   ```bash
   python -m venv venv
   ```

   ```bash
   source venv/bin/activate
   ```

3. Instalar las dependencias. Las versiones de PyTorch con CUDA necesitan el índice de PyTorch:

   ```bash
   pip install -r Requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
   ```

   Si no tienes GPU NVIDIA, puedes quitar de `Requirements.txt` las líneas de `torch`, `torchaudio`, `torchvision` y `cupy-cuda11x`. El sistema funciona solo con CPU.

---

## Uso

Para transcribir, estos archivos deben estar en la misma carpeta: `Decoder.py`, `AcusticFrontEnd.py`, `LanguageModel.py`, `lexicon.csv`, `modelo_acustico.pkl` (o `inventario_iter15.pkl`) y `hmm_lenguaje.pkl`.

### Menú interactivo

```bash
python Main.py
```

### Línea de comandos

```bash
python Decoder.py test_audios/grabacion.wav
```

Con rutas de modelos personalizadas:

```bash
python Decoder.py mi_audio.wav modelo_acustico.pkl hmm_lenguaje.pkl lexicon.csv
```

### Prueba con los audios de ejemplo

```bash
python test_decoder.py
```

### Desde Python

```python
from Decoder import cargar_modelos, cargar_lexico, reconocer, reconocer_guiado

inventario, hmm = cargar_modelos("modelo_acustico.pkl", "hmm_lenguaje.pkl")
lexico = cargar_lexico("lexicon.csv")

texto = reconocer("test_audios/grabacion.wav", inventario, hmm, lexico)
print(texto)
```

---

## Entrenamiento de los modelos

Los modelos ya entrenados vienen incluidos. Para volver a entrenarlos hace falta el corpus de Common Voice en español, que no está en el repositorio:

1. Descarga el corpus desde <https://commonvoice.mozilla.org/es/datasets> y descomprímelo en `./ds/cv-corpus-25.0-2026-03-09/es/`. Deben existir `train.tsv`, `test.tsv` y la carpeta `clips/`.
2. Genera el léxico:

   ```bash
   python Lexicon.py
   ```

3. Entrena el modelo de lenguaje:

   ```bash
   python LanguageModel.py
   ```

4. Entrena el modelo acústico. Elige la opción 3 del menú, o ejecuta `Entrenamiento()` desde `AcusticModel.py`:

   ```bash
   python Main.py
   ```

   Cada iteración procesa hasta 10 000 audios y guarda un checkpoint `inventario_iterN.pkl`. Si se interrumpe, el entrenamiento se reanuda desde el último checkpoint válido.

> Si usas otra versión del corpus, actualiza la ruta `./ds/cv-corpus-…` en `Lexicon.py`, `LanguageModel.py` y `AcusticModel.py`.

---

## Parámetros principales

| Parámetro | Valor | Archivo |
|---|---|---|
| Frecuencia de muestreo | 16 kHz | `AcusticModel.py`, `Main.py` |
| Ventana / desplazamiento | 25 ms / 10 ms | `AcusticFrontEnd.py` |
| Filtros Mel / coeficientes | 26 / 13 (+Δ+ΔΔ = 39) | `AcusticFrontEnd.py` |
| Estados HMM por fonema | 3 | `AcusticModel.py` |
| Gaussianas por estado (`N_MIX`) | 8 | `AcusticModel.py` |
| Umbral de convergencia | 0.01 | `AcusticModel.py` |
| Audios por iteración (`MAX_LENGTH`) | 10 000 | `AcusticModel.py` |
| Percentil VAD | 20 | `AcusticModel.py` |
| Peso del modelo de lenguaje (λ) | 0.3 (estándar) / 0.5 (guiado) | `Decoder.py` |
| Tamaño del *beam* (guiado) | 10 | `Decoder.py` |
