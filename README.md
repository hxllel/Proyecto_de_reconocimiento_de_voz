Para probar la efectividad del sistema de reconocimiento de voz, es necesario tener en la misma carpeta los siguientes archivos y carpeta:
-lexicon.csv
-modelo_acustico.pkl
-modelo_markov.pkl
-hmm_lenguaje.pkl
-Decoder.py
-test_audios
Para probar esto, se usa el archivo test_decoder.py, el cual ya trae integrado el procesamiento de los audios de prueba, simplemente es correr el archivo con "python test-decoder.py" e instalar las librerias necesarias en caso de dar error por esto.
