from flask import Flask, request, render_template, url_for
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)

# Load the trained Keras model
model_path = r'C:\Users\SUMIT\OneDrive\Desktop\render-demo1\my_model.keras'
model = load_model(model_path)

# Set up upload folder for saving images
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Check if a file is uploaded
    if 'file' not in request.files:
        return render_template('index.html', prediction_text='No file uploaded.')

    file = request.files['file']

    if file.filename == '':
        return render_template('index.html', prediction_text='No file selected.')

    try:
        # Save the uploaded file
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
        file.save(file_path)

        # Preprocess the image
        image = Image.open(file_path).convert('L')  # Convert to grayscale
        image = image.resize((256, 256))  # Resize to match model input shape
        image_array = np.array(image) / 255.0  # Normalize pixel values to [0, 1]
        image_array = np.expand_dims(image_array, axis=(0, -1))  # Add batch and channel dimensions

        # Debugging shape
        print(f"Preprocessed image shape: {image_array.shape}")  # Expected: (1, 256, 256, 1)
        print(f"Flattened size: {np.prod(image_array.shape[1:])}")  # Expected: 65536

        # Make prediction
        prediction = model.predict(image_array)
        prediction_class = np.argmax(prediction[0])  # Get the index of the highest probability

        # Map prediction to class labels
        class_labels = ['Normal', 'Moderate Osteoporosis', 'Mild Osteoporosis', 'Severe Osteoporosis']
        result_text = class_labels[prediction_class]

        # Return result along with the uploaded image
        return render_template(
            'index.html',
            prediction_text=f'Result: {result_text}',
            uploaded_image=secure_filename(file.filename)
        )
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error processing image: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)
