import cv2
import numpy as np
import tensorflow as tf
from tkinter import *
from PIL import Image, ImageTk
import os
import time # For potential future use, though not directly used in this animation loop

# --- Configuration for ASL Images ---
ASL_IMAGES_DIR = "asl_images"
ASL_IMAGE_SIZE = (200, 200) # Slightly larger for single display
ANIMATION_DELAY_MS = 800 # Milliseconds to display each sign

# Load the trained model (for webcam prediction)
try:
    model = tf.keras.models.load_model("asl_model.h5")
    model_loaded = True
except Exception as e:
    print(f"ERROR: Could not load ASL prediction model (asl_model.h5): {e}")
    print("Live webcam sign prediction will not be available.")
    model_loaded = False

# Labels for A-Z
labels = [chr(i) for i in range(ord('A'), ord('Z')+1)]

# Initialize GUI
root = Tk()
root.title("ASL Converter and Display")
root.geometry("1000x700")
root.configure(bg="#e3f2fd")

# --- Webcam and Live Prediction Section (NO CHANGES HERE) ---
webcam_frame = LabelFrame(root, text="Live ASL Sign Prediction", font=("Arial", 16, "bold"), bg="#e3f2fd", bd=2, relief="groove")
webcam_frame.pack(side=LEFT, padx=20, pady=20, fill="both", expand=True)

video_label = Label(webcam_frame, bg="#e3f2fd")
video_label.pack(pady=10)

prediction_text = Text(webcam_frame, height=2, width=20, font=("Arial", 24))
prediction_text.pack(pady=10)
prediction_text.insert(END, "Prediction: ")
prediction_text.configure(state='disabled')

cap = None
if model_loaded:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        cap = None

def preprocess_roi(roi):
    roi = cv2.resize(roi, (64, 64))
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi = roi.reshape(1, 64, 64, 1)
    roi = roi.astype("float32") / 255.0
    return roi

def predict_letter(roi):
    processed = preprocess_roi(roi)
    prediction = model.predict(processed, verbose=0)
    class_index = np.argmax(prediction)
    return labels[class_index]

def update_frame():
    if not model_loaded or cap is None:
        prediction_text.configure(state='normal')
        prediction_text.delete(1.0, END)
    if not model_loaded:
        prediction_text.insert(END, "Prediction: N/A\n(Model not loaded)")
    elif cap is None:
        prediction_text.insert(END, "Prediction: N/A\n(Webcam not opened)")
    else:
        ret, frame = cap.read()
        if not ret:
            print("WARNING: Failed to grab frame from webcam.")
            video_label.after(10, update_frame)
            return

        frame = cv2.flip(frame, 1)
        x1, y1, x2, y2 = 200, 100, 450, 350
        roi = frame[y1:y2, x1:x2]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (10, 255, 10), 2)

        predicted = "?"
        try:
            predicted = predict_letter(roi)
        except Exception as e:
            predicted = "?"

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

        prediction_text.configure(state='normal')
        prediction_text.delete(1.0, END)
        prediction_text.insert(END, f"Prediction: {predicted}")

    prediction_text.configure(state='disabled')
    video_label.after(10, update_frame)


# --- Text to ASL Image Animation Section ---
text_to_asl_frame = LabelFrame(root, text="Text to ASL Image Animation", font=("Arial", 16, "bold"), bg="#e3f2fd", bd=2, relief="groove")
text_to_asl_frame.pack(side=RIGHT, padx=20, pady=20, fill="both", expand=True)

Label(text_to_asl_frame, text="Enter Text for ASL Animation:", font=("Arial", 14), bg="#e3f2fd").pack(pady=5)
text_input = Entry(text_to_asl_frame, width=30, font=("Arial", 12))
text_input.pack(pady=5)

# Canvas to display the single animated ASL image
animation_canvas = Canvas(text_to_asl_frame, bg="#ffffff", bd=2, relief="sunken",
                          width=ASL_IMAGE_SIZE[0] + 40, height=ASL_IMAGE_SIZE[1] + 40) # Set initial size
animation_canvas.pack(pady=10)

# Global variables for the animation state
_current_animation_index = 0
_animation_text_chars = []
_current_asl_photo_obj = None # To hold reference to the currently displayed image

def load_asl_image(letter):
    """Loads an ASL image for a given letter (A.png, B.png, etc.)."""
    letter = letter.upper()
    if not 'A' <= letter <= 'Z':
        return None

    image_path_png = os.path.join(ASL_IMAGES_DIR, f"{letter}.png")
    image_path_jpg = os.path.join(ASL_IMAGES_DIR, f"{letter}.jpg")

    chosen_path = None
    if os.path.exists(image_path_png):
        chosen_path = image_path_png
    elif os.path.exists(image_path_jpg):
        chosen_path = image_path_jpg
    else:
        print(f"WARNING: ASL image NOT FOUND for letter '{letter}'. Looked for: {image_path_png} or {image_path_jpg}")
        return None

    try:
        img = Image.open(chosen_path)
        img = img.resize(ASL_IMAGE_SIZE, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(img)
    except Exception as e:
        print(f"ERROR: Could not load/process image '{chosen_path}': {e}")
        return None

def _animate_letter_sequence():
    """Internal function to handle the step-by-step animation."""
    global _current_animation_index, _animation_text_chars, _current_asl_photo_obj

    # Clear previous image/text on canvas
    animation_canvas.delete("all")

    if _current_animation_index < len(_animation_text_chars):
        char = _animation_text_chars[_current_animation_index]
        display_x = animation_canvas.winfo_width() / 2
        display_y = animation_canvas.winfo_height() / 2

        if 'a' <= char.lower() <= 'z':
            _current_asl_photo_obj = load_asl_image(char) # Load new image
            if _current_asl_photo_obj:
                animation_canvas.create_image(display_x, display_y, image=_current_asl_photo_obj, anchor="center")
                animation_canvas.create_text(display_x, display_y + ASL_IMAGE_SIZE[1]/2 + 10,
                                               text=char.upper(), font=("Arial", 16, "bold"), fill="black", anchor="n")
            else:
                animation_canvas.create_text(display_x, display_y,
                                               text=f"'{char.upper()}'\n(Sign Not Found)", font=("Arial", 12), fill="red", anchor="center")
        elif char == ' ':
            animation_canvas.create_text(display_x, display_y,
                                           text="[SPACE]", font=("Arial", 24, "bold"), fill="gray", anchor="center")
        else:
            animation_canvas.create_text(display_x, display_y,
                                           text=f"'{char}'\n(Not ASL Char)", font=("Arial", 16), fill="blue", anchor="center")

        _current_animation_index += 1
        root.after(ANIMATION_DELAY_MS, _animate_letter_sequence) # Schedule next step
    else:
        # Animation finished
        animation_canvas.create_text(animation_canvas.winfo_width()/2, animation_canvas.winfo_height()/2,
                                       text="Animation Complete!", font=("Arial", 16, "bold"), fill="green", anchor="center")
        _current_asl_photo_obj = None # Clear reference


def start_asl_animation():
    """Initiates the ASL letter animation based on input text."""
    global _current_animation_index, _animation_text_chars

    input_text = text_input.get().strip()
    print(f"\n--- Starting ASL Animation for: '{input_text}' ---")

    animation_canvas.delete("all") # Clear canvas before starting new animation

    if not input_text:
        animation_canvas.create_text(animation_canvas.winfo_width()/2, animation_canvas.winfo_height()/2,
                                     text="Please enter text to animate.", font=("Arial", 12), fill="gray", anchor="center")
        print("DEBUG: No text entered for animation.")
        return

    _animation_text_chars = list(input_text) # Convert string to list of characters
    _current_animation_index = 0 # Reset index for new animation

    _animate_letter_sequence() # Start the recursive animation process


convert_button = Button(text_to_asl_frame, text="Start ASL Animation", command=start_asl_animation,
                        font=("Arial", 12), bg="#4CAF50", fg="white", relief="raised")
convert_button.pack(pady=10)

# --- Close handler ---
def on_close():
    if cap:
        cap.release()
    root.destroy()

if model_loaded and cap is not None:
    update_frame()
else:
    prediction_text.configure(state='normal')
    prediction_text.delete(1.0, END)
    if not model_loaded:
        prediction_text.insert(END, "Prediction: N/A\n(Model not loaded)")
    elif cap is None:
        prediction_text.insert(END, "Prediction: N/A\n(Webcam not opened)")
    prediction_text.configure(state='disabled')
    print("WARNING: Webcam or ASL model failed to load. Live prediction might not function.")


root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()