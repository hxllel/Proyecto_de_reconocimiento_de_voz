import os
import tempfile
os.environ['NUMBA_CACHE_DIR'] = tempfile.gettempdir()

from Decoder import cargar_modelos, cargar_lexico, reconocer, reconocer_guiado

def run_tests():
    # Detect available acoustic model pkl
    ruta_acustico = "modelo_acustico.pkl"
    if not os.path.exists(ruta_acustico):
        ruta_acustico = "inventario_iter15.pkl"
    
    ruta_hmm = "hmm_lenguaje.pkl"
    ruta_lexico = "lexicon.csv"
    #ruta_audio = "./test_audios/common_voice_es_18306544.mp3"
    #ruta_audio = "./test_audios/common_voice_es_18306545.mp3"
    #ruta_audio = "./test_audios/common_voice_es_18306547.mp3"
    ruta_audio = "./test_audios/common_voice_es_18306592.mp3"
    print(f"Acoustic model path: {ruta_acustico}")
    print(f"HMM language model path: {ruta_hmm}")
    print(f"Lexicon path: {ruta_lexico}")
    print(f"Audio file path: {ruta_audio}")
    
    print("\nLoading models...")
    inventario, hmm = cargar_modelos(ruta_acustico, ruta_hmm)
    lexico = cargar_lexico(ruta_lexico)
    
    print("\n--- 1. Testing Standard Decoder (reconocer) ---")
    texto_std = reconocer(ruta_audio, inventario, hmm, lexico, verbose=True)
    print(f"Standard Decoder Output: '{texto_std}'")
    
    print("\n--- 2. Testing Guided Decoder (reconocer_guiado) ---")
    # Using beam_size=5 to keep it fast for testing
    texto_guiado = reconocer_guiado(ruta_audio, inventario, hmm, lexico, beam_size=5, verbose=True)
    print(f"Guided Decoder Output: '{texto_guiado}'")
    
if __name__ == "__main__":
    run_tests()
