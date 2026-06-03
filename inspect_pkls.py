import pickle
import sys
from LanguageModel import HMMLenguaje

def inspect_file(filename):
    print(f"=== Inspecting {filename} ===")
    try:
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        print("Type:", type(data))
        if isinstance(data, dict):
            print("Keys:", list(data.keys()))
            for k in list(data.keys())[:3]:
                print(f"Sample key '{k}':", type(data[k]))
                if isinstance(data[k], dict):
                    print(f"  sub-keys of '{k}':", list(data[k].keys()))
        else:
            print("Attributes/Methods:")
            for attr in dir(data):
                if not attr.startswith('_'):
                    val = getattr(data, attr)
                    if callable(val):
                        print(f"  {attr}(): method")
                    else:
                        print(f"  {attr}: {type(val)}")
            print("vocabulario length:", len(data.vocabulario))
            print("estados:", data.estados)
            print("pi:", data.pi)
            print("Sample A keys:", list(data.A.keys())[:2])
            print("Sample B keys:", list(data.B.keys())[:2])
    except Exception as e:
        print("Error:", e)

inspect_file("hmm_lenguaje.pkl")
inspect_file("modelo_acustico.pkl")
inspect_file("inventario_iter15.pkl")
