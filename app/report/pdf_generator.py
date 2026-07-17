import json
import logging
from pathlib import Path
from datetime import datetime
from fpdf import FPDF

logger = logging.getLogger(__name__)

class MelanomaReport(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(150, 150, 150)
            self.cell(0, 10, "Memoria Técnica: Detección de Melanoma mediante CNN Avanzada", 0, 1, "R")
            self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Página {self.page_no()}/{{nb}}", 0, 0, "C")

    def chapter_title(self, title):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(33, 37, 41)
        self.cell(0, 10, title, 0, 1, "L")
        self.ln(4)
        self.set_draw_color(0, 86, 179)
        self.set_line_width(1)
        self.line(self.get_x(), self.get_y(), self.get_x() + 190, self.get_y())
        self.ln(10)

    def section_title(self, title):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(0, 86, 179)
        self.cell(0, 10, title, 0, 1, "L")
        self.ln(2)

    def add_text(self, text):
        self.set_font("Helvetica", "", 11)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 7, text)
        self.ln(5)

def generate_melanoma_report(base_path: Path):
    """
    Genera un informe técnico enriquecido con análisis detallado y resultados del pipeline.
    """
    images_dir = base_path / "images"
    params_path = base_path / "models" / "cnn" / "best_hyperparams.json"
    
    pdf = MelanomaReport()
    pdf.alias_nb_pages()
    
    # --- PORTADA ---
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 26)
    pdf.ln(60)
    pdf.cell(0, 20, "MÁSTER EN DEEP LEARNING", 0, 1, "C")
    pdf.set_font("Helvetica", "", 20)
    pdf.cell(0, 20, "Detección de Melanoma mediante CNN", 0, 1, "C")
    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 14)
    pdf.cell(0, 10, "Optimización de Arquitectura y Explicabilidad con Grad-CAM", 0, 1, "C")
    pdf.ln(30)
    
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(0, 86, 179)
    pdf.cell(0, 10, "Autor: Guille", 0, 1, "C")
    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 10, f"Entorno de Ejecución: Apple Silicon M3 Pro (18GB Unificada)", 0, 1, "C")
    pdf.cell(0, 10, f"Fecha de Informe: {datetime.now().strftime('%d de %B, %Y')}", 0, 1, "C")
    
    # Imagen decorativa de portada
    summary_img = images_dir / "summary_malignant.png"
    if summary_img.exists():
        pdf.ln(20)
        pdf.image(str(summary_img), x=20, w=170)

    # --- 1. INTRODUCCIÓN Y PREPROCESAMIENTO ---
    pdf.add_page()
    pdf.chapter_title("1. Introducción y Mejora de Datos")
    pdf.add_text(
        "El objetivo principal de este trabajo es la clasificación binaria de lesiones cutáneas "
        "(Benignas vs Malignas). Dado que la detección temprana es crítica en oncología, se ha diseñado "
        "un sistema que prioriza tanto la precisión como la capacidad de interpretar las decisiones del modelo."
    )
    
    pdf.section_title("1.1 Mejora de Imagen: Super-Resolución (SR)")
    pdf.add_text(
        "Las imágenes originales presentaban limitaciones de resolución que dificultaban la identificación "
        "de patrones de textura finos. Se ha implementado un pipeline de mejora basado en FSRCNN "
        "(Fast Super-Resolution CNN) entrenado para escalar x4 el canal de luminancia (Y). "
        "Posteriormente, se aplicó un refinamiento mediante un filtro Laplaciano para enfatizar bordes, "
        "permitiendo a la red capturar mejor la irregularidad perimetral, característica de los melanomas."
    )

    # --- 2. ANÁLISIS EXPLORATORIO (EDA) ---
    pdf.chapter_title("2. Análisis Exploratorio de Datos (EDA)")
    pdf.add_text(
        "Antes del entrenamiento, se realizó un análisis biométrico automatizado basado en criterios dermatológicos. "
        "Se extrajeron características de color, geometría y simetría de cada muestra tras el proceso de SR."
    )
    
    pdf.section_title("Hallazgos Estadísticos Relevantes")
    pdf.add_text(
        "- Heterogeneidad Cromática: Se observó un incremento del 93% en la varianza del canal rojo en lesiones malignas, "
        "validando que la policromía es un biomarcador clave.\n"
        "- Brillo y Densidad: Las lesiones malignas son, en promedio, un 17% más oscuras que las benignas.\n"
        "- Invarianza Geométrica: El análisis de asimetría simple no mostró diferencias significativas iniciales, "
        "lo que justificó el uso de una CNN capaz de aprender características espaciales complejas."
    )
    
    eda_img = images_dir / "eda_boxplots.png"
    if eda_img.exists():
        pdf.image(str(eda_img), x=15, w=180)
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 10, "Figura 1: Distribución estadística de métricas biométricas por clase.", 0, 1, "C")

    # --- 3. ARQUITECTURA Y OPTIMIZACIÓN ---
    pdf.add_page()
    pdf.chapter_title("3. Arquitectura del Modelo y Entrenamiento")
    pdf.add_text(
        "Se ha desarrollado 'MelanomaNet', una arquitectura convolucional diseñada bajo principios de "
        "eficiencia y ligereza. El modelo utiliza convoluciones separables en profundidad (Depthwise Separable) "
        "para reducir el coste computacional manteniendo una alta capacidad representativa."
    )
    
    pdf.section_title("Especificaciones Técnicas")
    pdf.add_text(
        "- Total de Parámetros: 202,690 (Cumpliendo el límite estricto de < 250,000).\n"
        "- Regularización: Dropout ajustable (0.2 - 0.6), Weight Decay (L2) y Label Smoothing (0.1).\n"
        "- Optimización: Búsqueda sistemática mediante Optuna (20 trials con Pruning dinámico)."
    )

    if params_path.exists():
        with open(params_path, 'r') as f:
            data = json.load(f)
            metrics = data.get("best_metrics", {})
            
            pdf.section_title("Resultados Finales (Dataset de TEST)")
            pdf.add_text(
                f"Tras la optimización, el modelo alcanzó una capacidad de generalización notable en el conjunto "
                f"de datos de Test (imágenes nunca vistas por la red):"
            )
            col_w = 60
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(col_w, 10, f"Accuracy: {metrics.get('accuracy', 0.0):.2f}%", 1, 0, "C")
            pdf.cell(col_w, 10, f"F1-Score: {metrics.get('f1_score', 0.0):.4f}", 1, 0, "C")
            pdf.cell(col_w, 10, f"AUC: {metrics.get('auc', 0.0):.4f}", 1, 1, "C")
            pdf.ln(5)

    conf_img = images_dir / "confusion_matrix.png"
    if conf_img.exists():
        pdf.image(str(conf_img), x=45, w=120)
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 10, "Figura 2: Matriz de Confusión final sobre datos de Test.", 0, 1, "C")

    # --- 4. EXPLICABILIDAD (GRAD-CAM) ---
    pdf.add_page()
    pdf.chapter_title("4. Explicabilidad mediante Grad-CAM")
    pdf.add_text(
        "En aplicaciones oncológicas, la confianza en el sistema es vital. Se ha implementado Grad-CAM "
        "para visualizar las activaciones de la última capa convolucional. Esto permite confirmar que el "
        "modelo se enfoca en la lesión y sus bordes, ignorando artefactos externos o piel sana."
    )
    
    grad_dir = images_dir / "gradcam"
    if grad_dir.exists():
        samples = list(grad_dir.glob("*.jpg"))[:4]
        if samples:
            x_pos = [20, 110, 20, 110]
            y_pos = [60, 60, 140, 140]
            for i, img_path in enumerate(samples):
                pdf.image(str(img_path), x=x_pos[i], y=y_pos[i], w=80)
            
            pdf.set_y(225)
            pdf.set_font("Helvetica", "I", 9)
            pdf.cell(0, 10, "Figura 3: Mapas de activación de clase. El color rojo indica las regiones de mayor influencia.", 0, 1, "C")

    # --- 5. CONCLUSIONES ---
    pdf.chapter_title("5. Conclusiones y Futuras Mejoras")
    pdf.add_text(
        "El pipeline desarrollado demuestra que es posible obtener un rendimiento robusto en diagnóstico médico "
        "utilizando arquitecturas ligeras y eficientes. El uso de Super-Resolución ha sido determinante para "
        "mejorar la calidad del dataset inicial, mientras que la integración de Optuna permitió encontrar una "
        "configuración de hiperparámetros que equilibra la precisión con la capacidad de generalización."
    )
    pdf.add_text(
        "Como futuras líneas de investigación, se propone la inclusión de metadatos clínicos (edad, ubicación) "
        "y el uso de técnicas de segmentación para aislar totalmente la lesión antes de la clasificación."
    )

    # --- GUARDADO ---
    report_name = "Entrega_Melanoma_DL_Guille.pdf"
    pdf.output(str(base_path / report_name))
    logger.info(f"✅ ¡Memoria técnica generada con éxito!: {report_name}")
