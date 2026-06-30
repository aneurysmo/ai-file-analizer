"""
Demo de Analizador de Documentos Legales con IA + OCR
Soporta PDFs nativos y escaneados (imágenes)
Uso: streamlit run analizador_legal_ocr.py
"""

import streamlit as st
import fitz  # PyMuPDF
import json
import os
import io
import tempfile
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
from PIL import Image
import pytesseract
from pdf2image import convert_from_bytes

# Cargar variables de entorno
load_dotenv()

# =============================================================================
# CONFIGURACIÓN INICIAL
# =============================================================================
PROVEEDOR = os.getenv("PROVEEDOR_IA", "google").lower()

# Configurar Tesseract (ajusta la ruta si lo instalaste en otro lado)
TESSERACT_PATH = os.getenv("TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

if PROVEEDOR == "openai":
    from openai import OpenAI
    if not os.getenv("OPENAI_API_KEY"):
        st.error("⚠️ Falta OPENAI_API_KEY en el archivo .env")
        st.stop()
    cliente_ia = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
elif PROVEEDOR == "google":
    import google.generativeai as genai
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("⚠️ Falta GOOGLE_API_KEY en el archivo .env")
        st.stop()
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
else:
    st.error(f"Proveedor '{PROVEEDOR}' no válido. Usa 'openai' o 'google' en .env")
    st.stop()




# =============================================================================
# FUNCIÓN DE OCR MEJORADA
# =============================================================================

def preprocesar_imagen(imagen_pil):
    """
    Mejora la imagen para OCR:
    - Convierte a escala de grises
    - Aplica umbral binario (threshold)
    - Aumenta contraste
    """
    import cv2
    import numpy as np
    
    # Convertir PIL a numpy array
    img_array = np.array(imagen_pil)
    
    # Si es color, convertir a escala de grises
    if len(img_array.shape) == 3:
        img_gris = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        img_gris = img_array
    
    # Aplicar umbral adaptativo para manejar iluminación irregular
    img_umbral = cv2.adaptiveThreshold(
        img_gris, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 
        31,  # Tamaño del bloque (impar)
        10   # Constante de sustracción
    )
    
    # Reducción de ruido
    img_final = cv2.medianBlur(img_umbral, 3)
    
    return Image.fromarray(img_final)


def extraer_texto_pdf_completo(archivo_bytes):
    """
    Extrae texto de PDF con estrategia dual:
    1. Intenta extracción nativa (PDFs digitales)
    2. Si detecta que es escaneado, aplica OCR con preprocesamiento
    
    Retorna: (texto_completo, es_escaneado, num_paginas, stats_ocr)
    """
    texto_completo = ""
    total_paginas = 0
    stats_ocr = {"paginas_ocr": 0, "paginas_nativas": 0}
    
    try:
        # Primera pasada: intentar extracción nativa
        with fitz.open(stream=archivo_bytes, filetype="pdf") as doc:
            total_paginas = len(doc)
            texto_por_pagina = []
            
            for num_pag, pagina in enumerate(doc):
                texto = pagina.get_text().strip()
                texto_por_pagina.append(texto)
            
            # Detectar si es escaneado: si el promedio de caracteres por página es bajo
            umbral_caracteres = 150  # Menos de 150 chars por página = probablemente escaneado
            paginas_vacias = sum(1 for t in texto_por_pagina if len(t) < umbral_caracteres)
            proporcion_vacias = paginas_vacias / total_paginas if total_paginas > 0 else 0
            
            es_escaneado = proporcion_vacias > 0.5  # Si más del 50% están vacías
            
            if es_escaneado:
                # Estrategia OCR: convertir páginas a imágenes
                st.info(f"🔍 Detectado PDF escaneado ({paginas_vacias}/{total_paginas} págs. sin texto). Aplicando OCR...")
                
                progreso = st.progress(0)
                texto_ocr_total = []
                
                # Convertir PDF a imágenes (solo las páginas que lo necesitan)
                for num_pag in range(total_paginas):
                    if len(texto_por_pagina[num_pag]) < umbral_caracteres:
                        # Esta página necesita OCR
                        try:
                            imagenes = convert_from_bytes(
                                archivo_bytes,
                                first_page=num_pag + 1,
                                last_page=num_pag + 1,
                                dpi=300  # Alta resolución para mejor OCR
                            )
                            if imagenes:
                                img = imagenes[0]
                                # Preprocesar para mejorar OCR
                                img_procesada = preprocesar_imagen(img)
                                
                                # OCR con Tesseract (español + inglés)
                                texto_ocr = pytesseract.image_to_string(
                                    img_procesada,
                                    lang='spa+eng',
                                    config='--psm 6'  # Modo: bloque uniforme de texto
                                )
                                texto_ocr_total.append(texto_ocr)
                                stats_ocr["paginas_ocr"] += 1
                        except Exception as e:
                            st.warning(f"OCR falló en página {num_pag + 1}: {e}")
                            texto_ocr_total.append(f"[Página {num_pag + 1} - OCR no disponible]")
                    else:
                        # Esta página ya tiene texto nativo
                        texto_ocr_total.append(texto_por_pagina[num_pag])
                        stats_ocr["paginas_nativas"] += 1
                    
                    progreso.progress((num_pag + 1) / total_paginas)
                
                texto_completo = "\n\n--- PÁGINA ---\n\n".join(texto_ocr_total)
                progreso.empty()
            else:
                # PDF nativo, usar texto extraído directamente
                texto_completo = "\n\n".join(texto_por_pagina)
                stats_ocr["paginas_nativas"] = total_paginas
            
    except Exception as e:
        st.error(f"Error al leer el PDF: {e}")
        return None, False, 0, stats_ocr
    
    return texto_completo.strip(), es_escaneado, total_paginas, stats_ocr


# =============================================================================
# FUNCIONES DE ANÁLISIS IA (igual que antes)
# =============================================================================

def analizar_documento_openai(texto):
    """Analiza el texto usando GPT-4o-mini de OpenAI."""
    prompt_sistema = """Eres un analista legal senior especializado en revisión de contratos y documentos jurídicos.
    
Tu tarea es analizar el documento proporcionado y extraer ÚNICAMENTE la siguiente información 
en formato JSON válido. No incluyas texto fuera del JSON.

Campos requeridos en el JSON:
- tipo_documento: "contrato", "demanda", "escritura", "poder", "acta", "otro"
- partes_involucradas: lista de objetos con {nombre, rol}
- fechas_clave: lista de objetos con {fecha, descripcion, importancia} donde importancia es "alta", "media" o "baja"
- obligaciones_principales: lista de strings (máximo 5)
- clausulas_riesgo: lista de objetos con {clausula, riesgo, recomendacion}
- montos_mencionados: lista de objetos con {concepto, monto, moneda}
- alertas: lista de strings con cualquier irregularidad, plazo vencido o inconsistencia
- resumen_ejecutivo: string con máximo 150 palabras

Si algún campo no aplica o no se encuentra información, devuelve array vacío [] o string vacío.
NO inventes información. Si el OCR introdujo errores tipográficos, interpreta lo mejor posible."""

    try:
        respuesta = cliente_ia.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": prompt_sistema},
                {"role": "user", "content": f"Analiza el siguiente documento legal:\n\n{texto[:120000]}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=2000
        )
        return json.loads(respuesta.choices[0].message.content)
    except Exception as e:
        st.error(f"Error al llamar a OpenAI: {e}")
        return None


def analizar_documento_google(texto):
    """Analiza el texto usando Gemini Flash de Google."""
    prompt = f"""Eres un analista legal senior. Analiza el siguiente documento y devuelve ÚNICAMENTE un JSON válido 
sin markdown, sin explicaciones.

El JSON debe tener exactamente esta estructura:
{{
  "tipo_documento": "contrato/demanda/escritura/poder/acta/otro",
  "partes_involucradas": [{{"nombre": "", "rol": ""}}],
  "fechas_clave": [{{"fecha": "", "descripcion": "", "importancia": "alta/media/baja"}}],
  "obligaciones_principales": [],
  "clausulas_riesgo": [{{"clausula": "", "riesgo": "", "recomendacion": ""}}],
  "montos_mencionados": [{{"concepto": "", "monto": "", "moneda": ""}}],
  "alertas": [],
  "resumen_ejecutivo": ""
}}

Documento a analizar (puede contener errores de OCR, interpreta el contexto):
{texto[:120000]}

Responde SOLO con el JSON. Sin markdown. Sin texto antes o después."""

    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        respuesta = model.generate_content(prompt)
        
        texto_respuesta = respuesta.text.strip()
        if texto_respuesta.startswith("```json"):
            texto_respuesta = texto_respuesta[7:]
        if texto_respuesta.startswith("```"):
            texto_respuesta = texto_respuesta[3:]
        if texto_respuesta.endswith("```"):
            texto_respuesta = texto_respuesta[:-3]
        texto_respuesta = texto_respuesta.strip()
        
        return json.loads(texto_respuesta)
    except json.JSONDecodeError as e:
        st.error(f"Error decodificando JSON: {e}")
        if 'texto_respuesta' in locals():
            st.text_area("Respuesta cruda:", texto_respuesta, height=200)
        return None
    except Exception as e:
        st.error(f"Error al llamar a Google Gemini: {e}")
        return None


def analizar_documento(texto):
    """Orquesta el análisis según el proveedor configurado."""
    if PROVEEDOR == "openai":
        return analizar_documento_openai(texto)
    else:
        return analizar_documento_google(texto)


# =============================================================================
# INTERFAZ DE USUARIO
# =============================================================================

st.set_page_config(
    page_title="Analizador Legal IA + OCR - Demo",
    page_icon="⚖️",
    layout="wide"
)

# Sidebar
with st.sidebar:
    st.markdown("# ⚖️ Analizador Legal")
    st.markdown("**con OCR inteligente**")
    st.markdown("---")
    
    st.markdown("### 📋 Instrucciones")
    st.markdown("""
    1. Arrastra cualquier PDF legal
    2. El sistema detecta si es nativo o escaneado
    3. Si es escaneado, aplica OCR automático
    4. IA analiza y estructura la información
    """)
    
    st.markdown("---")
    st.subheader("⚙️ Configuración")
    st.info(f"Proveedor IA: **{PROVEEDOR.upper()}**")
    
    # Verificar Tesseract
    tesseract_ok = os.path.exists(TESSERACT_PATH) if TESSERACT_PATH else False
    if tesseract_ok:
        st.success("✅ OCR (Tesseract) disponible")
    else:
        st.warning(f"⚠️ Tesseract no encontrado en:\n`{TESSERACT_PATH}`\n\nSolo funcionará con PDFs nativos.")
    
    st.markdown("---")
    st.caption("Demo local · No se almacenan datos")

# Contenido principal
st.title("⚖️ Analizador de Documentos Legales con IA + OCR")
st.markdown("*Soporta PDFs nativos y escaneados (fotocopias, fotos)*")

archivo_subido = st.file_uploader(
    "Arrastre su documento PDF aquí",
    type=["pdf"],
    help="Formatos aceptados: PDF nativo o escaneado (OCR automático)"
)

if archivo_subido:
    with st.spinner("⏳ Procesando PDF..."):
        texto_extraido, es_escaneado, num_paginas, stats_ocr = extraer_texto_pdf_completo(archivo_subido.read())
    
    if texto_extraido is None:
        st.error("No se pudo procesar el archivo.")
        st.stop()
    
    # Métricas
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Páginas totales", num_paginas)
    with col2:
        st.metric("Páginas OCR", stats_ocr["paginas_ocr"])
    with col3:
        st.metric("Páginas nativas", stats_ocr["paginas_nativas"])
    with col4:
        st.metric("Caracteres", f"{len(texto_extraido):,}")
    
    if es_escaneado and stats_ocr["paginas_ocr"] > 0:
        st.success(f"✅ OCR aplicado exitosamente en {stats_ocr['paginas_ocr']} páginas")
    
    # Vista previa
    with st.expander("📄 Vista previa del texto extraído", expanded=False):
        st.text_area("Contenido:", texto_extraido[:5000] + ("..." if len(texto_extraido) > 5000 else ""), 
                     height=200, disabled=True)
    
    # Análisis
    if st.button("🔍 Analizar documento con IA", type="primary", use_container_width=True):
        if len(texto_extraido) < 50:
            st.error("El texto extraído es demasiado corto. No se puede analizar.")
        else:
            with st.spinner("🧠 Analizando con IA... (10-30 segundos)"):
                inicio = datetime.now()
                resultado = analizar_documento(texto_extraido)
                tiempo_procesamiento = (datetime.now() - inicio).total_seconds()
            
            if resultado:
                st.success(f"✅ Análisis completado en {tiempo_procesamiento:.1f} segundos")
                
                # === RESULTADOS ===
                col_tipo, col_resumen = st.columns([1, 2])
                with col_tipo:
                    tipo = resultado.get("tipo_documento", "No identificado")
                    st.markdown("### 📋 Tipo de documento")
                    st.info(tipo.upper() if tipo else "No identificado")
                with col_resumen:
                    st.markdown("### 📝 Resumen Ejecutivo")
                    st.success(resultado.get("resumen_ejecutivo", "No disponible"))
                
                st.markdown("---")
                
                # Partes involucradas
                st.markdown("### 👥 Partes Involucradas")
                partes = resultado.get("partes_involucradas", [])
                if partes:
                    st.table(pd.DataFrame(partes))
                else:
                    st.caption("No se detectaron partes específicas")
                
                # Fechas y montos
                col_izq, col_der = st.columns(2)
                with col_izq:
                    st.markdown("### 📅 Fechas Clave")
                    fechas = resultado.get("fechas_clave", [])
                    if fechas:
                        for f in fechas:
                            icono = {"alta": "🔴", "media": "🟡", "baja": "🟢"}.get(f.get("importancia", ""), "⚪")
                            st.markdown(f"{icono} **{f.get('fecha', 'N/A')}** - {f.get('descripcion', '')}")
                    else:
                        st.caption("No se detectaron fechas relevantes")
                
                with col_der:
                    st.markdown("### 💰 Montos Mencionados")
                    montos = resultado.get("montos_mencionados", [])
                    if montos:
                        for m in montos:
                            st.markdown(f"• **{m.get('concepto', 'N/A')}**: {m.get('moneda', '')} {m.get('monto', 'N/A')}")
                    else:
                        st.caption("No se detectaron montos")
                
                st.markdown("---")
                
                # Obligaciones
                st.markdown("### 📌 Obligaciones Principales")
                obligaciones = resultado.get("obligaciones_principales", [])
                if obligaciones:
                    for i, ob in enumerate(obligaciones, 1):
                        st.markdown(f"{i}. {ob}")
                else:
                    st.caption("No se detectaron obligaciones específicas")
                
                st.markdown("---")
                
                # Cláusulas de riesgo
                st.markdown("### ⚠️ Cláusulas de Riesgo Detectadas")
                riesgos = resultado.get("clausulas_riesgo", [])
                if riesgos:
                    for r in riesgos:
                        with st.container():
                            st.markdown(f"**Cláusula:** {r.get('clausula', 'N/A')}")
                            col_riesgo, col_rec = st.columns(2)
                            with col_riesgo:
                                st.error(f"Riesgo: {r.get('riesgo', 'N/A')}")
                            with col_rec:
                                st.warning(f"Recomendación: {r.get('recomendacion', 'N/A')}")
                            st.markdown("---")
                else:
                    st.success("No se detectaron cláusulas de alto riesgo")
                
                # Alertas
                st.markdown("### 🚨 Alertas")
                alertas = resultado.get("alertas", [])
                if alertas:
                    for alerta in alertas:
                        st.error(f"• {alerta}")
                else:
                    st.info("Sin alertas detectadas")
                
                # JSON debug
                with st.expander("🔧 JSON completo (debug)", expanded=False):
                    st.json(resultado)
            else:
                st.error("No se pudo completar el análisis.")

else:
    st.info("👆 Arrastre un archivo PDF para comenzar")
    st.markdown("---")
    st.markdown("### ✨ Lo que obtendrá en segundos:")
    
    ejemplos = [
        "✅ Tipo de documento identificado",
        "✅ Partes involucradas con sus roles",
        "✅ Fechas clave con nivel de importancia",
        "✅ Obligaciones principales extraídas",
        "✅ Cláusulas de riesgo con recomendaciones",
        "✅ Montos mencionados",
        "✅ Alertas de plazos vencidos",
        "✅ Resumen ejecutivo",
        "🆕 OCR automático para documentos escaneados"
    ]
    cols = st.columns(2)
    for i, ejemplo in enumerate(ejemplos):
        with cols[i % 2]:
            st.markdown(ejemplo)