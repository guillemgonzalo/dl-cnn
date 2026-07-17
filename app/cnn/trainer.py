import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import logging
import json
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score, roc_auc_score
import optuna # 👈 Necesario para lanzar la excepción de poda

logger = logging.getLogger(__name__)

class EarlyStopping:
    """Detiene el entrenamiento si la pérdida de validación deja de mejorar."""
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

class MelanomaTrainer:
    """
    Controlador de la lógica de entrenamiento y validación.
    Responsable de orquestar el ciclo de vida del modelo e informar métricas.
    """
    def __init__(self, model, config, device=None):
        self.config = config
        self.device = device or torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=3)
        self.early_stopping = EarlyStopping(patience=6)
        
        # Cargamos el récord histórico de precisión para no sobrescribir si el modelo nuevo es peor
        self.best_accuracy = 0.0
        best_params_path = config.model_dir / "best_hyperparams.json"
        if best_params_path.exists():
            try:
                with open(best_params_path, 'r') as f:
                    data = json.load(f)
                    self.best_accuracy = data.get("best_metrics", {}).get("accuracy", 0.0)
                    logger.info(f"Récord histórico detectado: {self.best_accuracy:.2f}%. Solo se guardará si se supera.")
            except Exception:
                pass
        
        self.best_f1 = 0.0

    def _train_one_epoch(self, loader):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(loader, desc="Entrenando", leave=False):
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        return running_loss / len(loader), 100. * correct / total

    def _validate(self, loader):
        self.model.eval()
        running_loss = 0.0
        all_labels = []
        all_preds = []
        all_probs = []

        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                running_loss += loss.item()
                
                probs = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy()) # Probabilidad de clase 1 (Malignant)

        # Cálculo de métricas avanzadas (Requisito Deliverable 1)
        labels_np = np.array(all_labels)
        preds_np = np.array(all_preds)
        
        accuracy = 100. * (np.sum(preds_np == labels_np) / len(labels_np))
        f1 = f1_score(labels_np, preds_np, average='binary')
        
        try:
            auc = roc_auc_score(labels_np, all_probs)
        except Exception:
            auc = 0.0 # En caso de que solo haya una clase en el set de validación

        return running_loss / len(loader), accuracy, f1, auc

    def fit(self, train_loader, val_loader, trial=None):
        """
        Ejecuta el bucle completo de entrenamiento.
        Soporta 'pruning' si se le pasa un objeto trial de Optuna.
        """
        logger.info(f"Iniciando entrenamiento en {self.device} con Early Stopping.")

        for epoch in range(self.config.epochs):
            train_loss, train_acc = self._train_one_epoch(train_loader)
            val_loss, val_acc, val_f1, val_auc = self._validate(val_loader)
            
            self.scheduler.step(val_loss)
            self.early_stopping(val_loss)

            logger.info(
                f"Época [{epoch+1}/{self.config.epochs}] | "
                f"T-Loss: {train_loss:.4f} T-Acc: {train_acc:.2f}% | "
                f"V-Loss: {val_loss:.4f} V-Acc: {val_acc:.2f}% | "
                f"V-F1: {val_f1:.4f} V-AUC: {val_auc:.4f}"
            )

            # --- Lógica de Pruning (Poda) de Optuna ---
            if trial is not None:
                trial.report(val_acc, epoch) # Reportamos la precisión de validación
                if trial.should_prune():
                    logger.info(f"✂️ Trial podado por Optuna en época {epoch+1}.")
                    raise optuna.exceptions.TrialPruned()

            # Guardamos si mejora la precisión
            if val_acc > self.best_accuracy:
                self.best_accuracy = val_acc
                self.best_f1 = val_f1
                self._save_checkpoint("best_model.pth", val_f1, val_auc)
                logger.info(f"✨ Nuevo récord: Acc: {val_acc:.2f}% | F1: {val_f1:.4f} (Modelo guardado)")

            if self.early_stopping.early_stop:
                logger.info(f"🛑 Early Stopping en época {epoch+1}. La pérdida no mejora.")
                break

    def _save_checkpoint(self, filename, f1, auc):
        save_path = self.config.model_dir / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'accuracy': self.best_accuracy,
            'f1_score': f1,
            'auc': auc,
            'config': self.config
        }, save_path)

        # Actualizar JSON de mejores parámetros con las métricas finales
        params_path = self.config.model_dir / "best_hyperparams.json"
        hyperparams = {
            "lr": self.config.learning_rate,
            "wd": self.config.weight_decay,
            "dropout": self.config.dropout_rate,
            "best_metrics": {
                "accuracy": self.best_accuracy,
                "f1_score": f1,
                "auc": auc
            }
        }
        with open(params_path, 'w') as f:
            json.dump(hyperparams, f, indent=4)
        logger.info(f"Hiperparámetros y métricas actualizados en {params_path}")
