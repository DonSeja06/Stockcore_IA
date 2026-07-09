from flask import Flask, request, jsonify
import cv2
import numpy as np
import base64
from google import genai
import PIL.Image
import io
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

app = Flask(__name__)

@app.route('/api/vision/contar', methods=['POST'])
def contar_objetos():
    try:
        if 'imagen' not in request.files:
            return jsonify({"error": "No se envió ninguna imagen"}), 400
            
        archivo = request.files['imagen']
        archivo_bytes = archivo.read()
        
        img_gemini = PIL.Image.open(io.BytesIO(archivo_bytes))
        prompt = "¿Qué artículo de ferretería es este? Responde SOLO con el nombre genérico y descriptivo (ej. Perno Hexagonal de Acero, Bidón de Pintura 5L, Martillo de Goma). Nada de explicaciones."
        
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[prompt, img_gemini]
        )
        nombre_detectado = response.text.strip()
        print(f"Gemini detectó: {nombre_detectado}")
        
        npimg = np.frombuffer(archivo_bytes, np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (15, 15), 0)
        _, threshold = cv2.threshold(blur, 200, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        kernel = np.ones((11,11), np.uint8)
        dilated = cv2.dilate(threshold, kernel, iterations=2)
        
        contornos, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        cantidad_real = 0
        for c in contornos:
            area = cv2.contourArea(c)
            if area > 5000: 
                cantidad_real += 1
                x, y, w, h = cv2.boundingRect(c)
                cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 3)
                cv2.putText(img, f"#{cantidad_real}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
        _, buffer = cv2.imencode('.jpg', img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            "mensaje": "Análisis completo",
            "cantidad_detectada": cantidad_real, 
            "producto": nombre_detectado,
            "imagen_procesada": img_base64 
        }), 200

    except Exception as e:
        print(f"Error en Python: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/vision/comprobar-conexion', methods=['GET'])
def comprobarConexion():
    return jsonify({"mensaje": "Conexión exitosa"}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)