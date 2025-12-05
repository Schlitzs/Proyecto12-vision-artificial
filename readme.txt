# Proyecto 12: Ensemble de Modelos con YOLOv8

Este proyecto implementa una estrategia de **Ensemble Learning** (Aprendizaje en Conjunto) para la detección de objetos en tiempo real. Combina las predicciones de dos modelos YOLOv8 de diferentes tamaños (Nano y Small/Medium) para mejorar la robustez y la confianza de las detecciones.

##  Descripción

El objetivo es demostrar cómo la fusión de modelos puede superar las limitaciones de un detector individual. El sistema:
1.  Captura video de la webcam.
2.  Ejecuta inferencia simultánea en dos modelos (`yolov8n` y `yolov8s`).
3.  Combina los resultados y aplica **NMS (Non-Maximum Suppression)** para eliminar duplicados.
4.  Muestra el resultado final con un contador de FPS para evaluar el rendimiento.

##  Requisitos

* Python 3.8 o superior
* Cámara Web (USB o integrada)
* VS Code (Recomendado)

### Librerías Principales
* `ultralytics` (YOLOv8)
* `torch` & `torchvision` (Procesamiento de tensores y NMS)
* `opencv-python` (Manipulación de imagen)

##  Instalación y Uso

1.  **Crear y activar un entorno virtual**:
    ```bash
    python -m venv venv
    .\venv\Scripts\activate  # En Windows
    ```

2.  **Instalar dependencias**:
    ```bash
    pip install ultralytics opencv-python torch torchvision numpy
    ```

3.  **Ejecutar el detector**:
    ```bash
    python main.py
    ```

##  Análisis Costo-Beneficio (Requisito del Lab)

Durante las pruebas realizadas en un entorno de CPU, se observó el siguiente comportamiento comparativo entre usar un solo modelo y usar el Ensemble:

| Configuración | Modelos Usados | FPS Promedio | Observación de Precisión |
| **Individual** | YOLOv8 Nano | ** 20 FPS** | Rápido, pero con parpadeos en objetos lejanos. |
| **Individual** | YOLOv8 Small | ** 8 FPS** | Lento, pero más estable en la detección. |
| **Individual** | YOLOv8 Medium | ** 4 FPS** | Muy lento, La detección es mucho más estable y precisa. |
| **Ensemble** | Nano + Small | ** 6 FPS** | Más lento, pero con una detección estable y firme. |
| **Ensemble** | Nano + Medium | ** 3 FPS** | Mucho más lento, pero con una detección mucho más precisa, es igual de estable que Nano+Small. |

### Conclusión
El uso del **Ensemble** conlleva un **Costo Computacional alto** (reducción del 70-80% de velocidad en CPU), pero ofrece el **Beneficio de una mayor fiabilidad**. 

##  Autor
Proyecto realizado por: ** Javier Riquelme, Pablo Araya, Daniel Rodriguez y Diego Estay**
Como parte del Laboratorio de Cierre: Visión Clásica a Deep Learning.