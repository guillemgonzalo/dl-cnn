import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
from torchvision import transforms

class GradCAM:
    """
    Clase para implementar Grad-CAM (Gradient-weighted Class Activation Mapping).
    Permite visualizar qué regiones de la imagen son importantes para la clasificación.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Hooks para capturar las activaciones y los gradientes de la capa objetivo
        self.target_layer.register_forward_hook(self._save_activations)
        self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx=None):
        """Genera el mapa de calor para la clase indicada o la de mayor probabilidad."""
        self.model.eval()
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        # Reiniciamos gradientes y calculamos el backward pass
        self.model.zero_grad()
        loss = output[0, class_idx]
        loss.backward()
        
        # Cálculo de los pesos: promedio global de los gradientes (Global Average Pooling)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # Combinación lineal de las activaciones ponderadas por los pesos
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        
        # Aplicamos ReLU para resaltar solo las características que aportan positivamente a la clase
        cam = F.relu(cam)
        
        # Normalización a rango [0, 1]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, class_idx

def visualize_gradcam(model, image_path, config, save_path=None):
    """
    Carga una imagen, genera su mapa de calor Grad-CAM y guarda la superposición resultante.
    """
    # 1. Preparación de la imagen
    img_pil = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((config.input_size, config.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img_pil).unsqueeze(0).to(next(model.parameters()).device)

    # 2. Configuración de la capa objetivo
    # En MelanomaNet, la última capa con información espacial es la penúltima de 'features'
    target_layer = model.features[-2]
    cam_engine = GradCAM(model, target_layer)
    
    # 3. Inferencia y generación de mapa
    heatmap, pred_idx = cam_engine.generate_heatmap(input_tensor)
    
    # 4. Post-procesamiento visual con OpenCV
    # Convertimos la imagen original para poder superponer el mapa
    img_original = np.array(img_pil.resize((config.input_size, config.input_size)))
    img_bgr = cv2.cvtColor(img_original, cv2.COLOR_RGB2BGR)
    
    # Redimensionamos el mapa de calor al tamaño de la imagen original
    heatmap_resized = cv2.resize(heatmap, (config.input_size, config.input_size))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    
    # Fusionamos la imagen original (60%) con el mapa de calor (40%)
    overlay = cv2.addWeighted(img_bgr, 0.6, heatmap_colored, 0.4, 0)
    
    # Añadimos la etiqueta de predicción sobre la imagen
    label = "malignant" if pred_idx == 1 else "benign"
    cv2.putText(overlay, f"Pred: {label}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    if save_path:
        cv2.imwrite(str(save_path), overlay)
        return save_path
    
    return overlay
