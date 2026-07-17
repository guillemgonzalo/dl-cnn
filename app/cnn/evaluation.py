import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, f1_score, roc_auc_score
import torch.nn.functional as F

from .model import MelanomaNet
from .config import CNNConfig

logger = logging.getLogger(__name__)

def run_evaluation(base_path: Path):
    """
    Evalúa el mejor modelo guardado sobre el conjunto de datos de TEST.
    Genera métricas finales y una matriz de confusión visual.
    """
    logger.info("=== INICIANDO EVALUACIÓN FINAL SOBRE EL DATASET DE TEST ===")
    
    # 1. Configuración y Rutas
    config = CNNConfig()
    config.load_best_params()
    
    model_path = Path("models/cnn/best_model.pth")
    test_dir = base_path / "data" / "test"
    
    if not model_path.exists():
        logger.error(f"❌ No se encontró el modelo en {model_path}")
        return
    
    if not test_dir.exists():
        logger.error(f"❌ No se encontró la carpeta de test en {test_dir}")
        return

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    # 2. Cargar Datos de Test
    # Las carpetas de test son 'benign' y 'malignant'
    test_transform = transforms.Compose([
        transforms.Resize((config.input_size, config.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        test_dataset = datasets.ImageFolder(root=str(test_dir), transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
        logger.info(f"Dataset de Test cargado: {len(test_dataset)} imágenes.")
    except Exception as e:
        logger.error(f"❌ Error cargando ImageFolder de Test: {e}")
        return

    # 3. Cargar el Modelo
    model = MelanomaNet(num_classes=2, dropout_rate=config.dropout_rate)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # 4. Inferencia
    all_labels = []
    all_preds = []
    all_probs = []

    logger.info("Ejecutando predicciones en el set de test...")
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            
            probs = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    # 5. Cálculo de Métricas Finales
    labels_np = np.array(all_labels)
    preds_np = np.array(all_preds)
    
    accuracy = 100. * (np.sum(preds_np == labels_np) / len(labels_np))
    f1 = f1_score(labels_np, preds_np, average='binary')
    auc = roc_auc_score(labels_np, all_probs)
    
    print("\n" + "="*50)
    print("📊 RESULTADOS FINALES SOBRE EL DATASET DE TEST")
    print("="*50)
    print(f"Accuracy final: {accuracy:.2f}%")
    print(f"F1-Score final: {f1:.4f}")
    print(f"AUC (ROC) final: {auc:.4f}")
    print("-" * 50)
    print("Reporte de Clasificación:")
    print(classification_report(labels_np, preds_np, target_names=test_dataset.classes))
    print("="*50)

    # 6. Generar y Guardar Matriz de Confusión
    cm = confusion_matrix(labels_np, preds_np)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=test_dataset.classes, 
                yticklabels=test_dataset.classes)
    plt.xlabel('Predicción (Modelo)')
    plt.ylabel('Realidad (Etiqueta)')
    plt.title('Matriz de Confusión - MelanomaNet (Dataset Test)')
    
    save_path = base_path / "images" / "confusion_matrix.png"
    plt.savefig(save_path)
    logger.info(f"✅ Matriz de confusión guardada en {save_path}")
    
    return {
        "accuracy": float(accuracy),
        "f1": float(f1),
        "auc": float(auc)
    }
