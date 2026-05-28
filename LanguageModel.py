import pickle
import nltk
import pandas as pd
import csv

from collections import defaultdict, Counter


def limpiar_texto(texto):

    texto = texto.upper()

    reemplazos = {
        "Á": "A",
        "É": "E",
        "Í": "I",
        "Ó": "O",
        "Ú": "U",
        "Ü": "U"
    }

    for k, v in reemplazos.items():
        texto = texto.replace(k, v)

    for char in ".,;:!?¿¡()\"'[]{}":
        texto = texto.replace(char, "")

    return texto.strip()


def corpus():

    corpus = []

    archivo = "./ds/cv-corpus-25.0-2026-03-09/es/train.tsv"

    print("Leyendo TSV...")

    df = pd.read_csv(
        archivo,
        sep='\t',
        usecols=['sentence'],
        quoting=csv.QUOTE_NONE,
        on_bad_lines='skip'
    )

    for frase in df['sentence'].dropna():

        frase = limpiar_texto(frase)

        if frase:
            corpus.append(frase)

    return corpus


def cadena_de_markov(corpus):

    print("Generando bigramas...")

    conteo_bigramas = Counter()
    conteo_palabras = Counter()

    for frase in corpus:

        palabras = frase.split()

        # agregar tokens de inicio y fin
        palabras = ["<s>"] + palabras + ["</s>"]

        conteo_palabras.update(palabras)

        bigramas = list(nltk.bigrams(palabras))

        conteo_bigramas.update(bigramas)

    print("Calculando probabilidades...")

    modelo_markov = defaultdict(dict)

    for (w1, w2), conteo in conteo_bigramas.items():

        probabilidad = conteo / conteo_palabras[w1]

        modelo_markov[w1][w2] = {
            "conteo": conteo,
            "probabilidad": probabilidad
        }

    print("Guardando modelo...")

    with open("modelo_markov.pkl", "wb") as f:
        pickle.dump(dict(modelo_markov), f)

    print("Modelo guardado correctamente.")

    return modelo_markov


def main():

    datos = corpus()

    modelo = cadena_de_markov(datos)

    # ejemplo
    palabra = "TODOS"

    if palabra in modelo:

        print(f"\nTransiciones desde '{palabra}':\n")

        for siguiente, info in modelo[palabra].items():

            print(
                f"{palabra} -> {siguiente} | "
                f"P={info['probabilidad']:.4f} | "
                f"conteo={info['conteo']}"
            )


if __name__ == "__main__":
    main()