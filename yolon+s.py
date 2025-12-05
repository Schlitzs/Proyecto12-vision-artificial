import cv2
import time
import torch
import torchvision # <--- Usaremos esto que es más estable
from ultralytics import YOLO

# --- CONFIGURACIÓN ---
MODEL_PATHS = ['yolov8n.pt', 'yolov8s.pt']  # Rutas a los modelos YOLOv8
CONF_THRESHOLD = 0.50 
IOU_THRESHOLD = 0.45 

class EnsembleDetector:
    def __init__(self, models_list):
        print(f"Cargando {len(models_list)} modelos para el Ensemble...")
        self.models = []
        for path in models_list:
            model = YOLO(path) 
            self.models.append(model)
        print("Modelos cargados correctamente.")

    def detect_ensemble(self, frame):
        all_preds = []

        # 1. Obtener predicciones de cada modelo
        for model in self.models:
            # verbose=False evita llenar la consola de texto
            results = model(frame, conf=CONF_THRESHOLD, verbose=False)
            all_preds.append(results[0].boxes.data)

        # 2. Si no hay detecciones en ninguno, devolver imagen limpia
        if not all_preds:
            return frame
        
        # Juntar todas las cajas (concatenar)
        combined_preds = torch.cat(all_preds, dim=0)
        
        if len(combined_preds) == 0:
            return frame

        # --- AQUI ESTÁ EL CAMBIO (FIX) ---
        # Usamos torchvision.ops.nms en lugar de la función de ultralytics
        boxes = combined_preds[:, :4]  # Coordenadas x1,y1,x2,y2
        scores = combined_preds[:, 4]  # Confianza
        
        # NMS devuelve los índices de las cajas que debemos mantener
        keep_indices = torchvision.ops.nms(boxes, scores, IOU_THRESHOLD)
        
        # Filtramos para quedarnos solo con las cajas ganadoras
        final_boxes = combined_preds[keep_indices]

        return self.draw_boxes(frame, final_boxes)

    def draw_boxes(self, frame, boxes):
        img = frame.copy()
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2, conf, cls = box.tolist()
                
                # Nombre de la clase
                class_name = self.models[0].names[int(cls)]
                label = f"{class_name} {conf:.2f}"
                
                # Dibujar
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(img, label, (int(x1), int(y1)-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return img

# --- BLOQUE PRINCIPAL ---
if __name__ == "__main__":
    cap = cv2.VideoCapture(0) # Prueba 0 o 1 si tienes varias cámaras
    
    if not cap.isOpened():
        print("Error: No se detecta la cámara.")
        exit()

    ensemble = EnsembleDetector(MODEL_PATHS)
    print("Iniciando detección... Presiona 'q' para salir.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break

        # --- AGREGA ESTA LÍNEA ---
        # Reducimos la imagen a 640x480 para que sea más rápido procesarla
        frame = cv2.resize(frame, (640, 480)) 
        # -------------------------

        start_time = time.time()
        
        # Detección
        frame_resultado = ensemble.detect_ensemble(frame)
        
        # FPS
        fps = 1.0 / (time.time() - start_time) if (time.time() - start_time) > 0 else 0
        cv2.putText(frame_resultado, f"Ensemble FPS: {fps:.1f}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow("Proyecto 12: Ensemble", frame_resultado)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()