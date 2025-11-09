import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# --- Setup and Model Loading ---
app = Flask(__name__)

MODEL_PATH = 'model.keras'# Load your trained model (Only once for efficiency)
# Global variable to hold the model instance
global model
model = None 

try:
    # 2. Check the path explicitly and print the status
    if os.path.exists(MODEL_PATH):
        print(f"✅ Model file found at: {MODEL_PATH}") 
        
        # 3. Load the model
        model = load_model(MODEL_PATH)
        model._make_predict_function() # CRITICAL for Flask
        
        print('✅ Model loaded successfully.')
    else:
        # 4. If the path check fails, stop and print the exact path being tested
        print(f"❌ ERROR: Model file NOT FOUND at: {MODEL_PATH}")
        print("HINT: Try moving the file next to app.py and using a relative path: 'mnist_cnn_model.keras'")

except Exception as e:
    print(f"❌ FATAL ERROR during model loading (file might be incompatible): {e}")
# --- Image Preprocessing Function ---
def preprocess_image(img_file):
    """
    ड्रॉइंग कैनवास से छवि प्राप्त करता है (काला अंक, सफ़ेद पृष्ठभूमि) 
    और इसे **MNIST डिफ़ॉल्ट (सफ़ेद अंक, काली पृष्ठभूमि)** में परिवर्तित करता है।
    """
    from PIL import Image
    import numpy as np
    
    img = Image.open(img_file).convert('L') 
    
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    
    img_array = np.array(img) 

    img_array = img_array.astype('float32') / 255.0
    
   
    img_array = 1.0 - img_array 
    print("DEBUG: Image forcefully inverted (Now 1=White Digit, 0=Black Background).")
    
    img_array = np.expand_dims(img_array, axis=-1) 
    img_array = np.expand_dims(img_array, axis=0)
    
    
    
    return img_array



# --- Flask Routes ---
@app.route('/', methods=['GET'])
def index():
    """Renders the main web page (index.html)."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the image upload and returns the prediction."""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    img_file = request.files['file']
    
    if img_file.filename == '':
        return jsonify({'error': 'No image selected for uploading'}), 400
    
    if img_file:
        try:
            # Preprocess the image
            processed_img = preprocess_image(img_file)
            
            # Make the prediction
            predictions = model.predict(processed_img)
            
            # Get the predicted digit (index of the highest probability)
            predicted_class = np.argmax(predictions[0])
            
            # Get the confidence score
            confidence = float(predictions[0][predicted_class])
            
            response = {
                'prediction': int(predicted_class),
                'confidence': f"{confidence * 100:.2f}%"
            }
            
            return jsonify(response)
        
        except Exception as e:
            return jsonify({'error': f'An error occurred during prediction: {str(e)}'}), 500

if __name__ == '__main__':
    # You might want to use a different port like 8000
    # app.run(debug=True, port=8000) 
    app.run(debug=True) # Run Flask app on http://127.0.0.1:5000/