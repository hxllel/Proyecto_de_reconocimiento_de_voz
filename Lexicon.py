import pandas as pd
import csv
import ast
import re
import unicodedata


def normalizar_texto(texto):
    """
    Normalización unificada de texto — misma función usada en
    Lexicon.py (construcción), AcusticModel.py (entrenamiento)
    y Viterbi.py (inferencia).

    Qué hace:
      - Unicode NFC: compone caracteres compuestos (e + ́ → é)
      - Mayúsculas
      - Conserva acentos (Á É Í Ó Ú Ü) y Ñ: son fonémicamente
        relevantes en español (sí ≠ si, año ≠ ano)
      - Elimina todo lo que no sea letra española ni espacio:
        puntuación, guiones, apóstrofes, símbolos Unicode raros
      - Colapsa espacios múltiples

    Por qué conservar acentos en vez de quitarlos:
      La versión anterior hacía Á→A, lo que causaba que CAFÉ en el
      léxico quedara como CAFE mientras el corpus normalizado nuevo
      lo dejaba como CAFÉ → missmatch silencioso en el lookup.
      Conservar acentos elimina esa ambigüedad.
    """
    if not isinstance(texto, str):
        return ""
    texto = unicodedata.normalize("NFC", texto)
    texto = texto.upper()
    texto = re.sub(r"[^A-ZÁÉÍÓÚÜÑ\s]", "", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


# Alias para compatibilidad con código existente que llame a limpiar_texto
limpiar_texto = normalizar_texto


def texto_a_fonemas(texto):

    texto = normalizar_texto(texto)   # conserva acentos → los manejamos abajo

    palabras_en_frase = texto.split()

    diccionario_frase = {}

    # Vocales acentuadas → fonema base (el acento es prosódico, no fonémico)
    VOCALES_ACENTUADAS = {
        "Á": "A", "É": "E", "Í": "I", "Ó": "O", "Ú": "U", "Ü": "U",
    }

    # Vocales que determinan el comportamiento de C y G
    VOCALES_PALATALES = {"E", "I", "É", "Í"}

    for palabra in palabras_en_frase:

        fonemas = []
        i = 0

        while i < len(palabra):

            char      = palabra[i]
            siguiente = palabra[i + 1] if i + 1 < len(palabra) else ""

            # Vocal acentuada → fonema base
            if char in VOCALES_ACENTUADAS:
                fonemas.append(VOCALES_ACENTUADAS[char])
                i += 1

            # H muda
            elif char == "H":
                i += 1

            # CH
            elif char == "C" and siguiente == "H":
                fonemas.append("CH")
                i += 2

            # LL
            elif char == "L" and siguiente == "L":
                fonemas.append("LL")
                i += 2

            # RR
            elif char == "R" and siguiente == "R":
                fonemas.append("RR")
                i += 2

            # QU → K  (QUE, QUI)
            elif char == "Q" and siguiente == "U":
                fonemas.append("K")
                i += 2

            # W → U
            elif char == "W":
                fonemas.append("U")
                i += 1

            # V → B  (en español son el mismo fonema)
            elif char == "V":
                fonemas.append("B")
                i += 1

            # Y: consonante excepto al final de palabra (→ I)
            elif char == "Y":
                fonemas.append("I" if i == len(palabra) - 1 else "Y")
                i += 1

            # Ñ → NH
            elif char == "Ñ":
                fonemas.append("NH")
                i += 1

            # C: ce/ci → S,  resto → K
            elif char == "C":
                fonemas.append("S" if siguiente in VOCALES_PALATALES else "K")
                i += 1

            # Z → S  (español estándar latinoamericano)
            elif char == "Z":
                fonemas.append("S")
                i += 1

            # G: gue/gui → G (U muda),  ge/gi → J,  resto → G
            elif char == "G":
                sig2 = palabra[i + 2] if i + 2 < len(palabra) else ""
                if siguiente == "U" and sig2 in VOCALES_PALATALES:
                    fonemas.append("G")
                    i += 2          # consume G y U muda
                elif siguiente in VOCALES_PALATALES:
                    fonemas.append("J")
                    i += 1
                else:
                    fonemas.append("G")
                    i += 1

            # X → K + S  (taxi, éxito)
            elif char == "X":
                fonemas.extend(["K", "S"])
                i += 1

            else:
                fonemas.append(char)
                i += 1

        diccionario_frase[palabra] = fonemas

    return diccionario_frase


def preparar_secuencia_entrenamiento(texto, lexicon):

    texto = normalizar_texto(texto)

    palabras = texto.split()

    secuencia_fonemas = ["SIL"]

    for palabra in palabras:
        if palabra in lexicon:
            secuencia_fonemas.extend(lexicon[palabra])

    secuencia_fonemas.append("SIL")

    return secuencia_fonemas


def main():

    archivo = "./ds/cv-corpus-25.0-2026-03-09/es/train.tsv"

    print("Leyendo TSV...")

    df = pd.read_csv(
        archivo,
        sep='\t',
        usecols=['sentence'],
        quoting=csv.QUOTE_NONE,
        on_bad_lines='skip'
    )

    lexicon_global = {}

    print("Procesando frases...")

    for frase in df['sentence'].dropna():
        resultado_frase = texto_a_fonemas(frase)
        lexicon_global.update(resultado_frase)

    # Filtrar entradas con fonemas vacíos o inválidos
    fonemas_validos = {
        'A','B','CH','D','E','F','G','I','J','K',
        'L','LL','M','N','NH','O','P','R','RR','S',
        'T','U','V','Y','SIL'
    }
    antes = len(lexicon_global)
    lexicon_global = {
        palabra: fons
        for palabra, fons in lexicon_global.items()
        if fons and all(f in fonemas_validos for f in fons)
    }
    print(f"Palabras únicas (antes de filtrar): {antes}")
    print(f"Palabras únicas (válidas):          {len(lexicon_global)}")

    print("Guardando lexicon.csv...")

    with open('lexicon.csv', mode='w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['texto', 'fonemas'])
        for palabra in sorted(lexicon_global.keys()):
            writer.writerow([palabra, str(lexicon_global[palabra])])

    print("¡Proceso completado!")


if __name__ == "__main__":
    main()