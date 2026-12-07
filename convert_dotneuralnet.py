import os
from ultralytics import YOLO

def export_braille_model():
    model_path = os.path.join("DotNeuralNet", "weights", "yolov8_braille.pt")
    target_onnx = os.path.join("public", "models", "yolov8n-braille.onnx")
    
    print(f"Loading model from {model_path}...")
    model = YOLO(model_path)
    
    print("Exporting model to ONNX format...")
    # Export with specific parameters if needed, but default usually works for web
    # imgsz 640 is standard
    path = model.export(format="onnx", imgsz=640)
    
    print(f"Exported to {path}")
    
    # The default export name might be yolov8_braille.onnx in the same directory as the .pt
    exported_file = os.path.join("DotNeuralNet", "weights", "yolov8_braille.onnx")
    
    if os.path.exists(exported_file):
        # Ensure target directory exists
        os.makedirs(os.path.dirname(target_onnx), exist_ok=True)
        
        # Remove existing if any
        if os.path.exists(target_onnx):
            os.remove(target_onnx)
            
        os.rename(exported_file, target_onnx)
        print(f"Successfully moved model to {target_onnx}")
    else:
        print("Error: Could not find exported ONNX file.")

if __name__ == "__main__":
    export_braille_model()
