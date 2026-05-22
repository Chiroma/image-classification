import os
from PIL import Image
from transformers import pipeline

print("Loading the image classification model... (This will download MobileNetV2 on your first run)")
# This now uses PyTorch seamlessly in the background!
classifier = pipeline("image-classification", model="google/mobilenet_v2_1.0_224")
print("Model loaded successfully!\n")

def classify_image(image_path):
    if not os.path.exists(image_path):
        print("Error: The file path you entered does not exist.")
        return

    try:
        img = Image.open(image_path)
        print("Analyzing image...")
        predictions = classifier(img)
        
        print("\n--- Predictions ---")
        for index, pred in enumerate(predictions, start=1):
            label = pred['label']
            confidence = round(pred['score'] * 100, 1)
            print(f"{index}. {label} ({confidence}% confidence)")
            
    except Exception as e:
        print(f"An error occurred while processing the image: {e}")

# --- Main Program Loop ---
while True:
    print("\n--- Image Classifier Menu (Python 3.12 + PyTorch) ---")
    print("1. Classify an Image")
    print("2. Quit")
    
    choice = input("Select an option (1 or 2): ")
    if choice == "2":
        print("Goodbye!")
        break
    elif choice == "1":
        path = input("Enter the path or name of your image file (e.g., dog.jpg): ")
        classify_image(path)
    else:
        print("Invalid choice.")