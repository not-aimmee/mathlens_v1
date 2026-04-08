"""
🧮 Math Expression Recognizer - Single File Application
========================================================

A beautiful, welcoming UI for recognizing mathematical expressions from images.

DEPENDENCIES:
pip install gradio tensorflow numpy opencv-python-headless

USAGE:
1. Add your model loading code in the load_model() function (line 50)
2. Add your preprocessing in preprocess_image() function (line 70)
3. Add your prediction logic in predict_math_expression() function (line 110)
4. Run: python math_recognizer_single_file.py
5. Open the URL shown in terminal (usually http://127.0.0.1:7860)

"""

import gradio as gr
import numpy as np
from PIL import Image
import cv2

# ============================================
# 🎯 STEP 1: ADD YOUR MODEL IMPORTS HERE
# ============================================
# Example imports (uncomment and modify as needed):
# import tensorflow as tf
# from tensorflow import keras
# import torch
# from your_model import MathRecognizerModel

# ============================================
# 📦 STEP 2: LOAD YOUR MODEL
# ============================================

MODEL = None  # This will store your loaded model

def load_model():
    """
    Load your trained model here.
    This function runs once when the app starts.

    Returns:
        model: Your loaded model object

    EXAMPLES:

    # TensorFlow/Keras:
    global MODEL
    MODEL = tf.keras.models.load_model('path/to/model.h5')

    # PyTorch:
    MODEL = torch.load('path/to/model.pth')
    MODEL.eval()

    # Custom model:
    MODEL = YourModelClass()
    MODEL.load_weights('path/to/weights')
    """
    global MODEL

    # TODO: Replace this with your actual model loading
    print("⚠️  Model not loaded - add your model loading code at line 50")
    MODEL = None

    return MODEL

# ============================================
# 🔧 STEP 3: PREPROCESS YOUR IMAGES
# ============================================

def preprocess_image(image):
    """
    Preprocess the uploaded image for your model.

    Args:
        image: PIL Image object or numpy array

    Returns:
        Preprocessed image ready for model input

    COMMON PREPROCESSING STEPS:
    - Convert to grayscale
    - Resize to model input size
    - Normalize pixel values
    - Convert to correct data type/shape
    """

    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)

    # TODO: Add your preprocessing steps here
    # Examples:

    # Convert to grayscale
    # if len(image.shape) == 3:
    #     image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Resize to model input size
    # image = cv2.resize(image, (128, 128))

    # Normalize pixel values to [0, 1]
    # image = image.astype(np.float32) / 255.0

    # Add batch dimension
    # image = np.expand_dims(image, axis=0)

    # Add channel dimension for grayscale
    # image = np.expand_dims(image, axis=-1)

    return image

# ============================================
# 🎯 STEP 4: MAKE PREDICTIONS
# ============================================

def predict_math_expression(image):
    """
    Predict the mathematical expression from the image.

    Args:
        image: Preprocessed image

    Returns:
        tuple: (expression, answer)
            - expression: The mathematical expression as string (e.g., "2x + 5")
            - answer: The calculated result (e.g., "x = 2.5")
    """

    if MODEL is None:
        return "⚠️ Model not loaded", "Add your model in load_model() function"

    try:
        # TODO: Add your model prediction code here

        # Example for TensorFlow/Keras:
        # prediction = MODEL.predict(image)
        # expression = decode_prediction(prediction)

        # Example for PyTorch:
        # import torch
        # with torch.no_grad():
        #     tensor = torch.from_numpy(image).float()
        #     output = MODEL(tensor)
        #     expression = decode_output(output)

        # DEMO MODE - Replace this with your actual prediction
        expression = "2x² + 5x - 3"
        answer = "x = 0.5 or x = -3"

        return expression, answer

    except Exception as e:
        return f"❌ Error: {str(e)}", "Check your prediction code"

# ============================================
# 🔮 OPTIONAL: DECODE MODEL OUTPUT
# ============================================

def decode_output(model_output):
    """
    Decode model output to mathematical expression string.

    Args:
        model_output: Raw output from your model

    Returns:
        str: Mathematical expression
    """
    # TODO: Implement your decoding logic
    # This depends on your model architecture
    # (e.g., sequence-to-sequence, token classification, etc.)

    return "2x + 5"

def calculate_answer(expression):
    """
    Calculate or solve the mathematical expression.

    Args:
        expression: Mathematical expression string

    Returns:
        str: Calculated answer or solution
    """
    # TODO: Implement calculation logic

    # Option 1: Use sympy for symbolic math
    # from sympy import sympify, solve, symbols
    # try:
    #     x = symbols('x')
    #     eq = sympify(expression)
    #     solution = solve(eq, x)
    #     return str(solution)
    # except:
    #     return "Cannot solve"

    # Option 2: Safe evaluation for simple arithmetic
    # import ast
    # import operator
    # # Implement safe eval with whitelist

    return "x = 2.5"

# ============================================
# 🎨 MAIN PREDICTION FUNCTION FOR UI
# ============================================

def recognize_math(image):
    """
    Main function called by the Gradio interface.

    Args:
        image: PIL Image uploaded by user

    Returns:
        tuple: (expression_html, answer_html)
    """
    if image is None:
        return (
            "<div style='text-align: center; color: #999;'>📸 Please upload an image first</div>",
            "<div style='text-align: center; color: #999;'>No image provided</div>"
        )

    try:
        # Preprocess the image
        processed_image = preprocess_image(image)

        # Get prediction
        expression, answer = predict_math_expression(processed_image)

        # Format results with beautiful HTML
        expression_html = f"""
        <div style='
            background: linear-gradient(135deg, #f5f3ff 0%, #ede9fe 100%);
            padding: 30px;
            border-radius: 15px;
            border: 3px solid #a78bfa;
            text-align: center;
        '>
            <p style='
                color: #7c3aed;
                font-size: 14px;
                font-weight: bold;
                text-transform: uppercase;
                letter-spacing: 1px;
                margin-bottom: 10px;
            '>📝 Predicted Expression</p>
            <p style='
                font-size: 32px;
                font-weight: bold;
                color: #1f2937;
                font-family: monospace;
                margin: 0;
            '>{expression}</p>
        </div>
        """

        answer_html = f"""
        <div style='
            background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
            padding: 30px;
            border-radius: 15px;
            border: 3px solid #60a5fa;
            text-align: center;
        '>
            <p style='
                color: #2563eb;
                font-size: 14px;
                font-weight: bold;
                text-transform: uppercase;
                letter-spacing: 1px;
                margin-bottom: 10px;
            '>🎯 Actual Prediction</p>
            <p style='
                font-size: 32px;
                font-weight: bold;
                color: #1f2937;
                font-family: monospace;
                margin: 0;
            '>{answer}</p>
        </div>
        """

        return expression_html, answer_html

    except Exception as e:
        error_html = f"""
        <div style='
            background: #fee2e2;
            padding: 20px;
            border-radius: 10px;
            border: 2px solid #ef4444;
            text-align: center;
            color: #991b1b;
        '>
            <p style='font-size: 18px; font-weight: bold; margin-bottom: 10px;'>❌ Error Processing Image</p>
            <p style='font-size: 14px; margin: 0;'>{str(e)}</p>
        </div>
        """
        return error_html, "<div style='text-align: center; color: #999;'>Please try again</div>"

# ============================================
# 🎨 CREATE THE BEAUTIFUL UI
# ============================================

def create_ui():
    """Create the Gradio interface with custom styling."""

    # Custom CSS for beautiful design
    custom_css = """
    /* Global Styles */
    .gradio-container {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif !important;
    }

    /* Header Styling */
    #header-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border-radius: 20px !important;
        padding: 40px 20px !important;
        margin-bottom: 30px !important;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3) !important;
    }

    #header-box h1 {
        color: white !important;
        font-size: 48px !important;
        font-weight: 800 !important;
        margin: 0 0 10px 0 !important;
        text-align: center !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2) !important;
    }

    #header-box p {
        color: rgba(255,255,255,0.95) !important;
        font-size: 20px !important;
        text-align: center !important;
        margin: 0 !important;
    }

    /* Upload Box Styling */
    .image-container {
        border: 4px dashed #a78bfa !important;
        border-radius: 20px !important;
        background: linear-gradient(135deg, #faf5ff 0%, #f3e8ff 100%) !important;
        padding: 20px !important;
        transition: all 0.3s ease !important;
    }

    .image-container:hover {
        border-color: #7c3aed !important;
        transform: scale(1.02) !important;
        box-shadow: 0 10px 30px rgba(124, 58, 237, 0.2) !important;
    }

    /* Button Styling */
    .primary-button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        border: none !important;
        padding: 20px 40px !important;
        font-size: 20px !important;
        font-weight: bold !important;
        border-radius: 15px !important;
        color: white !important;
        cursor: pointer !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4) !important;
    }

    .primary-button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.5) !important;
    }

    /* Results Styling */
    .output-html {
        min-height: 120px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }

    /* Tips Section */
    #tips-box {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%) !important;
        border-radius: 20px !important;
        padding: 30px !important;
        margin-top: 30px !important;
        border: 2px solid #bae6fd !important;
    }

    /* Footer */
    footer {
        text-align: center !important;
        margin-top: 40px !important;
        padding: 20px !important;
        color: #6b7280 !important;
    }
    """

    # Create the Gradio Blocks interface
    with gr.Blocks(css=custom_css, title="Math Expression Recognizer", theme=gr.themes.Soft()) as demo:

        # Header
        with gr.Box(elem_id="header-box"):
            gr.HTML("""
                <h1>🧮 Math Expression Recognizer</h1>
                <p>✨ Upload any math image and watch the magic happen! ✨</p>
            """)

        # Instructions
        gr.Markdown("""
        ### 📸 How It Works
        **1.** Upload an image of a handwritten or printed math expression
        **2.** Click the "Recognize Math! 🚀" button
        **3.** See the predicted expression and its calculated result!

        *Supported formats: PNG, JPG, JPEG, BMP, GIF, and more!*
        """)

        # Main Content
        with gr.Row():
            # Left Column - Upload
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Upload Your Math Expression")

                image_input = gr.Image(
                    label="Drop image here or click to upload",
                    type="pil",
                    elem_classes="image-container"
                )

                recognize_btn = gr.Button(
                    "🚀 Recognize Math!",
                    variant="primary",
                    size="lg",
                    elem_classes="primary-button"
                )

            # Right Column - Results
            with gr.Column(scale=1):
                gr.Markdown("### 🎉 Results")

                expression_output = gr.HTML(
                    value="<div style='text-align: center; padding: 40px; color: #999;'>📊 Waiting for image upload...</div>",
                    elem_classes="output-html"
                )

                answer_output = gr.HTML(
                    value="<div style='text-align: center; padding: 40px; color: #999;'>🎯 Ready to recognize!</div>",
                    elem_classes="output-html"
                )

        # Tips Section
        with gr.Box(elem_id="tips-box"):
            gr.Markdown("""
            ### 💡 Tips for Best Results

            **✓ Clear Images** - Use well-lit, high-contrast photos
            **✓ Center Expression** - Keep the math expression centered in the frame
            **✓ Any Format** - Both handwritten and printed expressions work great!
            **✓ Good Quality** - Higher resolution images give better results
            """)

        # Examples (optional - add your example images here)
        gr.Markdown("### 🎯 Try These Examples")
        gr.Examples(
            examples=[
                # Add paths to your example images here:
                # ["examples/example1.png"],
                # ["examples/example2.jpg"],
            ],
            inputs=image_input,
            label="Click an example to try it out!"
        )

        # Footer
        gr.HTML("""
            <footer>
                <p style='font-size: 16px; font-weight: bold; color: #667eea;'>
                    Made with ❤️ using Gradio | Powered by Machine Learning 🤖
                </p>
                <p style='font-size: 14px; color: #9ca3af; margin-top: 10px;'>
                    Add your model to make predictions • See instructions in the code
                </p>
            </footer>
        """)

        # Connect button to function
        recognize_btn.click(
            fn=recognize_math,
            inputs=image_input,
            outputs=[expression_output, answer_output]
        )

    return demo

# ============================================
# 🚀 LAUNCH THE APPLICATION
# ============================================

if __name__ == "__main__":
    print("=" * 60)
    print("🧮 Math Expression Recognizer")
    print("=" * 60)
    print()
    print("📦 Loading model...")

    # Load the model
    load_model()

    print()
    print("🎨 Creating user interface...")

    # Create the UI
    demo = create_ui()

    print()
    print("🚀 Launching application...")
    print()
    print("=" * 60)
    print("✅ Server is running!")
    print("=" * 60)
    print()
    print("📍 Open this URL in your browser:")
    print("   http://127.0.0.1:7860")
    print()
    print("🛑 Press Ctrl+C to stop the server")
    print()
    print("⚙️  Configuration:")
    print("   • Share publicly: Set share=True below")
    print("   • Change port: Set server_port=YOUR_PORT below")
    print()
    print("=" * 60)

    # Launch the app
    demo.launch(
        share=False,           # Set to True to create a public link
        server_name="0.0.0.0",  # Makes it accessible on your network
        server_port=7860,      # Default Gradio port (change if needed)
        show_error=True,       # Show detailed errors for debugging
        favicon_path=None      # Add your favicon path if you have one
    )
