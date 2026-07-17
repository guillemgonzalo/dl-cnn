import logging
import pandas as pd
import torch
import random
from datetime import datetime
from pathlib import Path

from data.zip_manager import ZipExtractor
from data.file_manager import FileMover, MelanomaDataService
from image.image_processing import (
    GeometryAnalyzer,
    ColorDistributionAnalyzer,
    ColorHeterogeneityAnalyzer,
    SimpleSymmetryAnalyzer,
    DatasetAnalyzerService,
    MelanomaPatternExplorer,
    SuperResolutionEnhancer
)
from eda.comparasion import DescriptiveStatsComparator, EDAComparisonService, EDAVisualizer
from eda.data_augmentation import get_default_augmentation_service
from data.data_viewer import get_default_viewer
from cnn import run_training, run_study, visualize_gradcam, run_evaluation, MelanomaNet, CNNConfig
from report import generate_melanoma_report # 👈 Importamos el generador de reportes

# Configuración de Logging y Directorios
log_dir = Path("log")
log_dir.mkdir(exist_ok=True)

# Nombre de log con fecha y hora para trazabilidad
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f"pipeline_{timestamp}.log"
log_path = log_dir / log_filename


latest_log_link = log_dir / "pipeline.log"
if latest_log_link.is_symlink() or latest_log_link.exists():
    latest_log_link.unlink()
try:
    latest_log_link.symlink_to(log_filename)
except Exception:
    # Fallback por si hay problemas de permisos con symlinks
    import shutil
    shutil.copy(log_path, latest_log_link)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_path, encoding='utf-8', mode='a'),
        logging.StreamHandler() 
    ],
    force=True 
)
logger = logging.getLogger(__name__)

# --- FUNCIONES DE CADA PASO (STEPS) ---

def step_setup_data(base_path, data_path):
    """Extracción y organización inicial de los datos."""
    logger.info("=== STEP 1: SETUP DATA ===")
    train_path = data_path / "train"
    if train_path.exists():
        logger.info("✅ Datos ya organizados en data/train. Saltando extracción.")
        return train_path

    extractor = ZipExtractor()
    zips = {
        "data_compressed/melanoma_test_data.zip": "data/melanoma_test_data",
        "data_compressed/melanoma_train_data_benign.zip": "data/melanoma_train_data_benign",
        "data_compressed/melanoma_train_data_malignant.zip": "data/melanoma_train_data_malignant"
    }
    for zip_src, dest in zips.items():
        if (base_path / zip_src).exists():
            extractor.extract(zip_src, dest)
        else:
            logger.warning(f"Zip no encontrado: {zip_src}")

    organizer = MelanomaDataService(FileMover())
    organizer.organize(base_path)
    return train_path

def step_image_enhancement(train_path):
    """Mejora de imagen con Super Resolución."""
    logger.info("=== STEP 1.5: IMAGE ENHANCEMENT (FSRCNN + Laplacian) ===")
    
    # Comprobar si hay trabajo pendiente antes de cargar el modelo
    pending_total = 0
    for cat in ["benign", "malignant"]:
        cat_path = train_path / cat
        if not cat_path.exists(): continue
        pending_total += len([f for f in cat_path.glob("*") if f.suffix.lower() in ['.jpg', '.png'] and "_sr" not in f.name])

    if pending_total == 0:
        logger.info("✅ Todas las imágenes ya procesadas por SR. Saltando.")
        return

    enhancer = SuperResolutionEnhancer(model_path="models/FSRCNN_x4.pth")
    enhancer.load_model()
    
    for cat in ["benign", "malignant"]:
        cat_path = train_path / cat
        if cat_path.exists():
            enhancer.upscale_directory(cat_path)

def step_pattern_analysis_and_eda(train_path, base_path):
    """Análisis descriptivo y comparativo de las imágenes."""
    logger.info("=== STEP 2 & 3: PATTERN ANALYSIS & EDA ===")
    
    boxplot_path = base_path / "images" / "eda_boxplots.png"
    if boxplot_path.exists():
        logger.info(f"✅ Análisis de patrones ya realizado ({boxplot_path}). Saltando.")
        # Re-inicializamos los servicios básicos si son necesarios para pasos posteriores
        analyzers = [GeometryAnalyzer(), ColorDistributionAnalyzer(), ColorHeterogeneityAnalyzer(), SimpleSymmetryAnalyzer()]
        explorer = MelanomaPatternExplorer(DatasetAnalyzerService(analyzers))
        eda_service = EDAComparisonService(DescriptiveStatsComparator())
        return explorer, eda_service

    analyzers = [GeometryAnalyzer(), ColorDistributionAnalyzer(), ColorHeterogeneityAnalyzer(), SimpleSymmetryAnalyzer()]
    explorer = MelanomaPatternExplorer(DatasetAnalyzerService(analyzers))
    
    results = explorer.compare_train_data(train_path)
    df_benign = pd.DataFrame(results['benign'])
    df_malignant = pd.DataFrame(results['malignant'])

    eda_service = EDAComparisonService(DescriptiveStatsComparator())
    comparison_report = eda_service.execute_analysis(df_benign, df_malignant)
    
    print("\n--- RESUMEN DE DIFERENCIAS (ORIGINALES) ---")
    print(comparison_report[['benign_avg', 'malignant_avg', 'percentage_change']].head(10))

    EDAVisualizer.save_comparison_plots(
        df_benign, df_malignant, 
        metrics=['total_heterogeneity', 'avg_asymmetry_score', 'brightness'], 
        save_path=boxplot_path
    )
    return explorer, eda_service

def step_data_augmentation(train_path, base_path, explorer, eda_service):
    """Aumento de datos físico (en disco)."""
    logger.info("=== STEP 4: DATA AUGMENTATION (OFFLINE) ===")
    
    augmented_plot_path = base_path / "images" / "eda_boxplots_augmented.png"
    
    # Comprobamos si ya existen imágenes aumentadas (buscando el patrón _aug_)
    has_augmented = any(train_path.rglob("*_aug_*"))
    
    if has_augmented and augmented_plot_path.exists():
        logger.info("✅ Aumento de datos ya realizado y analizado. Saltando.")
        return

    aug_service = get_default_augmentation_service()
    aug_service.augment_directory(train_path / "benign", variants_per_image=3)
    aug_service.augment_directory(train_path / "malignant", variants_per_image=3)

    logger.info("=== STEP 4.5: POST-AUGMENTATION ANALYSIS ===")
    results_post = explorer.compare_train_data(train_path)
    df_benign_post = pd.DataFrame(results_post['benign'])
    df_malignant_post = pd.DataFrame(results_post['malignant'])
    
    comparison_report_post = eda_service.execute_analysis(df_benign_post, df_malignant_post)
    print("\n--- RESUMEN DE DIFERENCIAS (POST-AUGMENTATION) ---")
    print(comparison_report_post[['benign_avg', 'malignant_avg', 'percentage_change']].head(10))

    EDAVisualizer.save_comparison_plots(
        df_benign_post, df_malignant_post, 
        metrics=['total_heterogeneity', 'avg_asymmetry_score', 'brightness'], 
        save_path=augmented_plot_path
    )

def step_visualizations(train_path, base_path):
    """Generación de mosaicos de imágenes."""
    logger.info("=== STEP 5: SAVING VISUALIZATIONS ===")
    output_folder = base_path / "images"
    benign_summary = output_folder / "summary_benign.png"
    malignant_summary = output_folder / "summary_malignant.png"
    
    if benign_summary.exists() and malignant_summary.exists():
        logger.info("✅ Visualizaciones ya generadas. Saltando.")
        return

    viewer = get_default_viewer()
    viewer.visualize_category(train_path / "benign", limit=20, save_path=benign_summary)
    viewer.visualize_category(train_path / "malignant", limit=20, save_path=malignant_summary)

def step_hyperparameter_search():
    """Búsqueda de mejores parámetros con Optuna."""
    logger.info("=== STEP 5.5: HYPERPARAMETER SEARCH (OPTUNA) ===")
    best_params_path = Path("models/cnn") / "best_hyperparams.json"
    if not best_params_path.exists():
        logger.info("No se encontraron hiperparámetros. Iniciando búsqueda...")
        run_study()
    else:
        logger.info(f"✅ Parámetros encontrados en {best_params_path}. Saltando búsqueda.")

def step_cnn_training():
    """Entrenamiento final del modelo CNN utilizando parámetros de Optuna."""
    logger.info("=== STEP 6: CNN TRAINING ===")
    model_path = Path("models/cnn") / "best_model.pth"
    if model_path.exists():
        logger.info(f"✅ El modelo '{model_path}' ya existe. Saltando entrenamiento.")
    else:
        # run_training ya se encarga de llamar a config.load_best_params()
        run_training()

def step_interpretability(base_path):
    """Generación de mapas de calor con Grad-CAM para interpretabilidad."""
    logger.info("=== STEP 7: INTERPRETABILITY (GRAD-CAM) ===")
    
    output_dir = base_path / "images" / "gradcam"
    # Comprobar si ya existen visualizaciones para evitar repetir el proceso
    if output_dir.exists() and any(output_dir.glob("gradcam_*.jpg")):
        logger.info(f"✅ Visualizaciones Grad-CAM ya existentes en {output_dir}. Saltando.")
        return

    model_path = Path("models/cnn/best_model.pth")
    if not model_path.exists():
        logger.warning("⚠️ No se encontró el modelo entrenado. Saltando Grad-CAM.")
        return

    # 1. Cargar configuración y modelo
    config = CNNConfig()
    config.load_best_params()
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model = MelanomaNet(dropout_rate=config.dropout_rate)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # 2. Seleccionar algunas imágenes de prueba (malignas y benignas)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data_dir = base_path / "data" / "train"
    sample_images = []
    
    for cat in ["benign", "malignant"]:
        cat_path = data_dir / cat
        if cat_path.exists():
            images = list(cat_path.glob("*_sr.jpg"))
            if images:
                # Tomamos 3 ejemplos aleatorios de cada categoría
                sample_images.extend(random.sample(images, min(3, len(images))))

    if not sample_images:
        logger.warning("No se encontraron imágenes procesadas para Grad-CAM.")
        return

    # 3. Generar visualizaciones
    logger.info(f"Generando Grad-CAM para {len(sample_images)} imágenes...")
    for img_path in sample_images:
        save_path = output_dir / f"gradcam_{img_path.name}"
        visualize_gradcam(model, img_path, config, save_path=save_path)
    
    logger.info(f"✅ Visualizaciones Grad-CAM guardadas en {output_dir}")

def step_final_evaluation(base_path):
    """Evaluación rigurosa final sobre el conjunto de TEST."""
    logger.info("=== STEP 8: FINAL EVALUATION (TEST SET) ===")
    
    confusion_matrix_path = base_path / "images" / "confusion_matrix.png"
    if confusion_matrix_path.exists():
        logger.info(f"✅ Evaluación final ya realizada ({confusion_matrix_path}). Saltando.")
        return

    run_evaluation(base_path)

def step_generate_report(base_path):
    """Generación automática del informe técnico final en PDF."""
    logger.info("=== STEP 9: REPORT GENERATION ===")
    report_path = base_path / "Entrega_Melanoma_DL_Guille.pdf"
    if report_path.exists():
        logger.info(f"✅ Reporte ya existente en {report_path}. Saltando.")
        return

    generate_melanoma_report(base_path)

# --- ORQUESTADOR PRINCIPAL ---

def run_pipeline():
    base_path = Path.cwd()
    data_path = base_path / "data"
    logger.info(f"Ruta de ejecución detectada: {base_path}")

    # Lista de ejecución modular: Comenta los pasos que no necesites
    train_path = step_setup_data(base_path, data_path)
    
    step_image_enhancement(train_path)
    
    explorer, eda_service = step_pattern_analysis_and_eda(train_path, base_path)
    
    step_data_augmentation(train_path, base_path, explorer, eda_service)
    
    step_visualizations(train_path, base_path)
    
    step_hyperparameter_search()
    
    step_cnn_training()
    
    step_interpretability(base_path)
    
    step_final_evaluation(base_path)
    
    step_generate_report(base_path) # 👈 Paso final de generación de PDF

if __name__ == "__main__":
    try:
        run_pipeline()
        logger.info("🏁 Pipeline completado con éxito.")
    except Exception as e:
        logger.error(f"❌ Error crítico en el pipeline: {e}", exc_info=True)
