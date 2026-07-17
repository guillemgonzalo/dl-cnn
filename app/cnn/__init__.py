from .model import MelanomaNet
from .config import CNNConfig
from .dataset import MelanomaDataModule
from .trainer import MelanomaTrainer
from .hyperparam_search import run_study
from .train_cnn import run_training
from .interpretability import visualize_gradcam
from .evaluation import run_evaluation # 👈 Nuevo

__all__ = [
    'MelanomaNet', 
    'CNNConfig', 
    'MelanomaDataModule', 
    'MelanomaTrainer', 
    'run_study', 
    'run_training',
    'visualize_gradcam',
    'run_evaluation'
]
