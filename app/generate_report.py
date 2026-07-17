import json
import logging
from pathlib import Path
from datetime import datetime
from fpdf import FPDF

# Configuración de logs
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

class MelanomaReport(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.cell(0, 10, "Informe Técnico: Detección de Melanoma con CNN", 0, 1, "R")
            self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Página {self.page_no()}/{{nb}}", 0, 0, "C")

    def chapter_title(self, title):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(33, 37, 41)
        self.cell(0, 10, title, 0, 1, "L")
        self.ln(4)
        self.set_draw_color(0, 86, 179)
        self.line(self.get_x(), self.get_y(), self.get_x() + 190, self.get_y())
        self.ln(10)

    def section_title(self, title):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(0, 86, 179)
        self.cell(0, 10, title, 0, 1, "L")
        self.ln(2)

    def add_text(self, text):
        self.set_font("Helvetica", "", 11)
        self.set_text_color(0, 0, 0)
        self.multi_cell(0, 7, text)
        self.ln(5)

def generate_pdf():
    base_path = Path.cwd()
    images_dir = base_path / "images"
    params_path = base_path / "models" / "cnn" / "best_hyperparams.json"
    
    pdf = MelanomaReport()
    pdf.alias_nb_pages()
    
    # --- PORTADA ---
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 24)
    pdf.ln(40)
    pdf.cell(0, 20, "PROYECTO DE DEEP LEARNING", 0, 1, "C")
    pdf.set_font("Helvetica", "", 18)
    pdf.cell(0, 20, "Detección de Melanoma mediante CNN", 0, 1, "C")
    pdf.ln(20)
    
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Autor: Guille (M3 Pro Edition)", 0, 1, "C")
    pdf.cell(0, 10, f"Fecha: {datetime.now().strftime('%d de %B, %Y')}", 0, 1, "C")
    pdf.ln(40)
    
    # Imagen decorativa si existe
    summary_img = images_dir / "summary_malignant.png"
    if summary_img.exists():
        pdf.image(str(summary_img), x=20, w=170)

    # --- 1. RESUMEN DEL PROYECTO ---
    pdf.add_page()
    pdf.chapter_title("1. Resumen del Proyecto")
    pdf.add_text(
        "Este proyecto presenta un pipeline automatizado de detección de melanoma "
        "optimizado para alta eficiencia hardware y explicabilidad clínica. "
        "El sistema utiliza técnicas avanzadas de visión por computador y redes "
        "neuronales convolucionales para clasificar lesiones cutáneas."
    )
    
    pdf.section_title("Justificación Técnica")
    pdf.add_text(
        "- Super-Resolución (FSRCNN): Implementada para recuperar texturas celulares en imágenes de baja calidad.\n"
        "- Refinamiento Laplaciano: Filtro aplicado para enfatizar bordes irregulares, clave en el diagnóstico.\n"
        "- Arquitectura MelanomaNet: Diseño eficiente de 202,690 parámetros, cumpliendo el límite de 250k."
    )

    # --- 2. MÉTRICAS Y RENDIMIENTO ---
    pdf.chapter_title("2. Métricas y Rendimiento")
    
    if params_path.exists():
        with open(params_path, 'r') as f:
            data = json.load(f)
            metrics = data.get("best_metrics", {})
            
            pdf.section_title("Hiperparámetros Óptimos (Optuna)")
            pdf.add_text(f"- Learning Rate: {data.get('lr', 'N/A')}")
            pdf.add_text(f"- Weight Decay: {data.get('wd', 'N/A')}")
            pdf.add_text(f"- Dropout Rate: {data.get('dropout', 'N/A')}")
            
            pdf.section_title("Resultados en Dataset de TEST")
            acc = metrics.get('accuracy', 'N/A')
            pdf.add_text(f"- Accuracy: {f'{acc:.2f}%' if isinstance(acc, float) else acc}")
            pdf.add_text(f"- F1-Score: {metrics.get('f1_score', 'N/A')}")
            pdf.add_text(f"- AUC (ROC): {metrics.get('auc', 'N/A')}")
    else:
        pdf.add_text("⚠️ No se encontraron métricas finales en el JSON.")

    # Matriz de Confusión
    conf_img = images_dir / "confusion_matrix.png"
    if conf_img.exists():
        pdf.ln(5)
        pdf.image(str(conf_img), x=40, w=130)
        pdf.cell(0, 10, "Figura 1: Matriz de Confusión sobre el set de Test.", 0, 1, "C")

    # --- 3. ANÁLISIS EXPLORATORIO (EDA) ---
    pdf.add_page()
    pdf.chapter_title("3. Análisis Exploratorio de Datos")
    pdf.add_text(
        "El análisis estadístico reveló diferencias significativas entre clases. "
        "Las lesiones malignas mostraron una heterogeneidad cromática superior "
        "en el canal rojo y un brillo inferior en promedio comparado con las benignas."
    )
    
    eda_img = images_dir / "eda_boxplots.png"
    if eda_img.exists():
        pdf.image(str(eda_img), x=15, w=180)
        pdf.cell(0, 10, "Figura 2: Comparativa de métricas biométricas.", 0, 1, "C")

    # --- 4. EXPLICABILIDAD (GRAD-CAM) ---
    pdf.add_page()
    pdf.chapter_title("4. Explicabilidad mediante Grad-CAM")
    pdf.add_text(
        "Se aplicó la técnica Gradient-weighted Class Activation Mapping para visualizar "
        "las zonas que activan la decisión de la red. Esto permite validar que el modelo "
        "se fija en estructuras patológicas y no en ruido de fondo."
    )
    
    grad_dir = images_dir / "gradcam"
    if grad_dir.exists():
        samples = list(grad_dir.glob("*.jpg"))[:4]
        if samples:
            x_pos = [20, 110, 20, 110]
            y_pos = [80, 80, 160, 160]
            for i, img_path in enumerate(samples):
                pdf.image(str(img_path), x=x_pos[i], y=y_pos[i], w=80)
            
            pdf.set_y(245)
            pdf.cell(0, 10, "Figura 3: Mapas de calor Grad-CAM (Predicción vs Realidad).", 0, 1, "C")

    # --- GUARDADO ---
    report_name = "Entrega_Melanoma_DL_Guille.pdf"
    pdf.output(report_name)
    logger.info(f"✅ ¡Reporte generado con éxito!: {report_name}")

if __name__ == "__main__":
    generate_pdf()
