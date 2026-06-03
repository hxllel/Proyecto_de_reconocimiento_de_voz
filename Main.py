import os
import tempfile
os.environ['NUMBA_CACHE_DIR'] = tempfile.gettempdir()

import sounddevice as sd 
from scipy.io.wavfile import write
import numpy as np
import pickle 
from AcusticModel import Entrenamiento
from Decoder import cargar_modelos, cargar_lexico, reconocer

def decodificar_audio(ruta_audio: str):
    # Default paths
    ruta_acustico = "modelo_acustico.pkl"
    if not os.path.exists(ruta_acustico):
        ruta_acustico = "inventario_iter15.pkl"
        if not os.path.exists(ruta_acustico):
            print("Error: No se encontró 'modelo_acustico.pkl' ni 'inventario_iter15.pkl'.")
            return
            
    ruta_hmm = "hmm_lenguaje.pkl"
    if not os.path.exists(ruta_hmm):
        print("Error: No se encontró 'hmm_lenguaje.pkl'.")
        return
        
    ruta_lexico = "lexicon.csv"
    if not os.path.exists(ruta_lexico):
        print("Error: No se encontró 'lexicon.csv'.")
        return
        
    print("Cargando modelos para decodificación...")
    inventario, hmm = cargar_modelos(ruta_acustico, ruta_hmm)
    lexico = cargar_lexico(ruta_lexico)
    
    print("\nEjecutando decodificación estándar...")
    transcripcion = reconocer(
        ruta_audio=ruta_audio,
        inventario=inventario,
        hmm=hmm,
        lexico=lexico,
        verbose=True
    )
    print("=" * 60)
    print("RESULTADO DE LA TRANSCRIPCIÓN:")
    print(f"'{transcripcion}'")
    print("=" * 60)

def main():
    print("=" * 60)
    print("      RECONOCIMIENTO DE VOZ - MENÚ PRINCIPAL")
    print("=" * 60)
    print("1. Grabar un nuevo audio y transcribirlo")
    print("2. Cargar un archivo de audio existente y transcribirlo")
    print("3. Entrenar el modelo acústico")
    print("4. Salir")
    print("-" * 60)
    
    opcion = input("Elige una opción (1-4): ").strip()
    
    if opcion == "1":
        duracion_input = input("Introduce la duración de la grabación en segundos (ej. 5): ").strip()
        try:
            seconds = int(duracion_input)
        except ValueError:
            seconds = 5
            print(f"Duración inválida. Usando valor por defecto: {seconds} segundos.")
            
        fs = 16000  # Frecuencia de muestreo estándar para el modelo acústico (16kHz)
        print(f"\nGrabando durante {seconds} segundos a {fs}Hz...")
        print(">>> ¡Habla ahora!")
        myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype=np.float32)
        sd.wait()
        print("Grabación completada.")
        
        file_name_wav = "grabacion.wav"
        write(file_name_wav, fs, myrecording)
        print(f"Grabación guardada en '{file_name_wav}'.\n")
        
        decodificar_audio(file_name_wav)
        
    elif opcion == "2":
        ruta_audio = input("Introduce la ruta del archivo de audio (.wav o .mp3): ").strip()
        ruta_audio = ruta_audio.strip("'\"")
        
        if not os.path.exists(ruta_audio):
            print(f"Error: El archivo '{ruta_audio}' no existe.")
            return
            
        print(f"\nCargando y procesando archivo: {ruta_audio}...")
        decodificar_audio(ruta_audio)
        
    elif opcion == "3":
        print("\nIniciando entrenamiento del modelo acústico...")
        modelo_entrenado = Entrenamiento()
        with open('modelo_acustico.pkl', 'wb') as f:
            pickle.dump(modelo_entrenado, f)
        print("Entrenamiento completado y guardado en 'modelo_acustico.pkl'.")
        
    elif opcion == "4":
        print("¡Adiós!")
        
    else:
        print("Opción no válida.")

if __name__ == "__main__":
    main()