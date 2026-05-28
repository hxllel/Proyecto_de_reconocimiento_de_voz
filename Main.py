
import sounddevice as sd 
from scipy.io.wavfile import write
from scipy.io import wavfile
import numpy as np
import pandas as pd
import pyarrow as pa
import io
from Lexicon import texto_a_fonemas
import pickle 
import matplotlib.pyplot as plt
from pydub import AudioSegment
from AcusticModel import Entrenamiento
from Decoder import cargar_modelos, cargar_lexico, reconocer

def main():
    fs = 44100 
    seconds = 15 
    file_name_wav = "grabacion.wav"
    file_name_mp3 = "grabacion.mp3"
    
    #print("Grabando...") 
    
    #myrecording = sd.rec(int(seconds * fs), samplerate=fs, channels = 2)
    #sd.wait() 
    #print("Grabación completada.")

    #write(file_name_wav, fs, myrecording)

    #audio = AudioSegment.from_wav(file_name_wav)
    
    #audio.export(file_name_mp3, format="mp3")
    #inventario, markov = cargar_modelos('modelo_acustico.pkl', 'modelo_markov.pkl')
    #lexicon = cargar_lexico('lexicon.csv')
    #grabacion = AudioSegment.from_wav("./grabacion.wav")
    #resultado = reconocer(grabacion, inventario, markov, lexicon)
    
    
    
    #mfcc = AcusticFrontEnd(myrecording)
    
    modelo_entrenado = Entrenamiento()
    with open('modelo_acustico.pkl', 'wb') as f:
        pickle.dump(modelo_entrenado, f) 

    



if __name__ == "__main__":
    main()
    