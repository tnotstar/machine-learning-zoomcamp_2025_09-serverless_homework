import onnxruntime as ort
import numpy as np
from PIL import Image
from urllib import request
from io import BytesIO

# Nombre del modelo dentro del contenedor Docker (según enunciado)
MODEL_NAME = 'hair_classifier_empty.onnx'

# Inicializamos la sesión fuera del handler para que se cargue solo una vez (Cold Start optimization)
session = ort.InferenceSession(MODEL_NAME)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

def download_image(url):
    with request.urlopen(url) as resp:
        buffer = resp.read()
    stream = BytesIO(buffer)
    img = Image.open(stream)
    return img

def prepare_image(img, target_size):
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(target_size, Image.NEAREST)
    return img

def preprocess_input(x):
    # 1. Escalar a [0, 1]
    x = x / 255.0
    
    # 2. Normalización ImageNet
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    x = (x - mean) / std
    
    # 3. Transponer a (Channels, Height, Width) -> PyTorch format
    x = x.transpose((2, 0, 1))
    
    # 4. Batch dimension
    x = np.expand_dims(x, axis=0)
    
    return x.astype('float32')

def predict(url):
    target_size = (200, 200) # Tu respuesta de la Q2
    
    img = download_image(url)
    img_resized = prepare_image(img, target_size)
    
    x = np.array(img_resized, dtype='float32')
    X_input = preprocess_input(x)
    
    outputs = session.run([output_name], {input_name: X_input})
    prediction = outputs[0][0][0] # Obtener el valor escalar
    
    return float(prediction)

# --- FUNCIÓN PRINCIPAL DE LAMBDA ---
def lambda_handler(event, context):
    url = event['url']
    result = predict(url)
    return result