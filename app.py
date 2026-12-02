import os
import math
import time
import threading
import urllib.request
from collections import deque
import cv2
import numpy as np
import pandas as pd
import gradio as gr
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==============================================================================
# 1. CONSTANTES DE GENERALIZACIÓN Y CONFIGURACIÓN
# ==============================================================================
URL_MODELO = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
)
ARCHIVO_MODELO = "gesture_recognizer.task"

# Si el modelo no existe aún en la carpeta actual, lo descarga automáticamente
if not os.path.exists(ARCHIVO_MODELO):
    urllib.request.urlretrieve(URL_MODELO, ARCHIVO_MODELO)

# Parámetros ajustables (Generalización: sirven para cualquier persona y distancia)
FRAMES_CONFIRMACION = 6       # Fotogramas seguidos sosteniendo el gesto para confirmar
CONFIANZA_MINIMA = 0.55       # Confianza mínima aceptada de MediaPipe (0 a 1)
UMBRAL_TAMANO_RELATIVO = 0.08 # Tamaño mínimo relativo de la mano respecto al encuadre
COOLDOWN_SEGUNDOS = 1.5       # Pausa tras confirmar para evitar repeticiones accidentales
ANCHO_PROCESO = 320           # Resolución ligera para fluidez en servidor gratuito
ALTO_PROCESO = 240

# Puntos clave de MediaPipe (0: muñeca, 9: base del dedo corazón)
PUNTO_MUNECA = 0
PUNTO_BASE_MEDIO = 9

# Conexiones para dibujar el esqueleto de 21 puntos sobre la mano
CONEXIONES_MANO = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Íconos y etiquetas de ayuda para cada gesto soportado
INFO_GESTOS = {
    "Open_Palm": ("💧", "Mano abierta"),
    "Thumb_Up": ("✅", "Pulgar arriba"),
    "Thumb_Down": ("❌", "Pulgar abajo"),
    "Victory": ("🚪", "Victoria (V)")
}

# ==============================================================================
# 2. ESTRUCTURAS DE DATOS DEL CURSO
# ==============================================================================
# 1) DICCIONARIO: Asocia cada gesto de MediaPipe con su frase editable en el tablero
tablero_frases = {
    "Open_Palm": "Agua",
    "Thumb_Up": "Sí",
    "Thumb_Down": "No",
    "Victory": "Baño"
}

# 2) COLA DE TAMAÑO FIJO (deque): Ventana deslizante para confirmar gesto sostenido
cola_confirmacion = deque(maxlen=FRAMES_CONFIRMACION)

# 3) PILA (list): Historial LIFO de frases confirmadas (append = push, pop = deshacer)
historial_frases = []

# Lista de diccionarios para exportar métricas numéricas a DataFrame y JSON (privacidad)
metricas_sesion = []

# Variables globales de estado de sesión y candado anti-cola para evitar lag
escala_calibrada = None
ultimo_tiempo_confirmacion = 0.0
gesto_activo_visual = None
candado_frame = threading.Lock()

# Inicializamos el reconocedor de gestos una sola vez para mantener fluidez en video
base_options = python.BaseOptions(model_asset_path=ARCHIVO_MODELO)
opciones_gestos = vision.GestureRecognizerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=CONFIANZA_MINIMA,
    min_tracking_confidence=CONFIANZA_MINIMA
)
reconocedor = vision.GestureRecognizer.create_from_options(opciones_gestos)

# ==============================================================================
# 3. FUNCIONES DE APOYO, CALIBRACIÓN Y RENDERIZADO DEL TABLERO
# ==============================================================================
def imagen_inicial_visor():
    """Imagen guía que aparece en el visor antes de encender la cámara."""
    lienzo = np.zeros((ALTO_PROCESO, ANCHO_PROCESO, 3), dtype=np.uint8)
    lienzo[:] = (22, 34, 56)
    cv2.putText(lienzo, "1. Enciende la camara arriba", (28, 108),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(lienzo, "2. Aqui veras tus 21 puntos", (32, 138),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 140), 1, cv2.LINE_AA)
    return lienzo

def calcular_tamano_mano(landmarks):
    """Mide el tamaño normalizado de la palma entre la muñeca (0) y el nudillo medio (9)."""
    p0 = landmarks[PUNTO_MUNECA]
    p9 = landmarks[PUNTO_BASE_MEDIO]
    return math.hypot(p9.x - p0.x, p9.y - p0.y)

def generar_html_tablero(gesto_resaltado=None, mensaje_estado="Muestra un gesto para comenzar"):
    """Construye el tablero visual de 4 tarjetas y la barra gigante de frase confirmada."""
    ultima_frase = historial_frases[-1] if historial_frases else "Esperando selección..."
    tarjetas_html = ""

    for clave_gesto, frase in tablero_frases.items():
        icono, nombre_gesto = INFO_GESTOS[clave_gesto]
        activo = (clave_gesto == gesto_resaltado)
        borde = "3px solid #f5b041" if activo else "2px solid #2c3e50"
        fondo = "#243447" if activo else "#162238"
        sombra = "0 0 18px rgba(245, 176, 65, 0.65)" if activo else "none"

        tarjetas_html += f"""
        <div style="background:{fondo}; border:{borde}; box-shadow:{sombra};
                    border-radius:14px; padding:16px; text-align:center; color:white;">
            <div style="font-size:36px; margin-bottom:6px;">{icono}</div>
            <div style="font-size:22px; font-weight:bold;">{frase}</div>
            <div style="font-size:12px; color:#95a5a6; margin-top:4px;">Gesto: {nombre_gesto}</div>
        </div>
        """

    historial_texto = " -> ".join(historial_frases[-5:]) if historial_frases else "Sin historial aún"

    return f"""
    <div style="background:#0d1525; padding:18px; border-radius:16px; font-family:sans-serif;">
        <h3 style="color:white; text-align:center; margin-top:0;">¿Qué necesita comunicar?</h3>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:16px;">
            {tarjetas_html}
        </div>
        <div style="text-align:center; color:#bdc3c7; font-size:14px; margin-bottom:10px;">
            {mensaje_estado}
        </div>
        <div style="background:#f5b041; color:#0d1525; font-size:28px; font-weight:bold;
                    text-align:center; padding:14px; border-radius:12px;">
            {ultima_frase}
        </div>
        <div style="color:#7f8c8d; font-size:12px; text-align:center; margin-top:10px;">
            Últimas frases en pila: {historial_texto}
        </div>
    </div>
    """

def registrar_seleccion(frase, origen, gesto="Manual", confianza=1.0, tamano_mano=0.0):
    """Agrega la frase confirmada a la pila y guarda únicamente métricas numéricas."""
    historial_frases.append(frase)  # Operación PUSH en la pila
    metricas_sesion.append({
        "evento": len(metricas_sesion) + 1,
        "metodo_control": origen,
        "gesto_mediapipe": gesto,
        "frase_comunicada": frase,
        "confianza": round(float(confianza), 3),
        "tamano_relativo_mano": round(float(tamano_mano), 4),
        "escala_calibrada": escala_calibrada if escala_calibrada else 0.0,
        "tamano_pila": len(historial_frases)
    })

# ==============================================================================
# 4. FUNCIÓN PRINCIPAL DE PROCESAMIENTO DE VIDEO (FLUJO GRADIO)
# ==============================================================================
def procesar_fotograma(frame_rgb):
    """Recibe cada fotograma RGB, dibuja los 21 puntos de la mano y actualiza el tablero."""
    global escala_calibrada, ultimo_tiempo_confirmacion, gesto_activo_visual

    if frame_rgb is None:
        return imagen_inicial_visor(), generar_html_tablero(gesto_activo_visual, "Activa la cámara para iniciar")

    # Evita que se acumulen fotogramas en cola si el servidor está ocupado
    if not candado_frame.acquire(blocking=False):
        return gr.skip(), gr.skip()

    try:
        # Redimensionamos y volteamos horizontalmente (modo espejo)
        frame = cv2.resize(frame_rgb, (ANCHO_PROCESO, ALTO_PROCESO))
        frame = cv2.flip(frame, 1)
        alto, ancho, _ = frame.shape

        imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        resultado = reconocedor.recognize(imagen_mp)

        mensaje = "Muestra tu mano frente a la cámara"
        gesto_resaltado = gesto_activo_visual

        if resultado.hand_landmarks:
            mano = resultado.hand_landmarks[0]
            pixeles = [(int(p.x * ancho), int(p.y * alto)) for p in mano]

            # Dibujamos el esqueleto de 21 puntos sobre la mano en tiempo real
            for a, b in CONEXIONES_MANO:
                cv2.line(frame, pixeles[a], pixeles[b], (0, 230, 140), 2)
            for px, py in pixeles:
                cv2.circle(frame, (px, py), 3, (255, 60, 60), -1)

            tamano_mano = calcular_tamano_mano(mano)

            # Calibración automática al detectar una mano válida por primera vez
            if escala_calibrada is None and tamano_mano >= UMBRAL_TAMANO_RELATIVO:
                escala_calibrada = round(tamano_mano, 4)

            if tamano_mano < UMBRAL_TAMANO_RELATIVO:
                cola_confirmacion.clear()
                mensaje = "Acerca un poco más tu mano a la cámara"
            elif resultado.gestures:
                gesto = resultado.gestures[0][0].category_name
                confianza = resultado.gestures[0][0].score

                if gesto in tablero_frases and confianza >= CONFIANZA_MINIMA:
                    cola_confirmacion.append(gesto)
                    gesto_resaltado = gesto

                    # Contamos cuántos fotogramas seguidos coinciden al final de la cola
                    seguidos = 0
                    for g in reversed(cola_confirmacion):
                        if g == gesto:
                            seguidos += 1
                        else:
                            break

                    porcentaje = int((seguidos / FRAMES_CONFIRMACION) * 100)
                    ahora = time.time()

                    # Barra de progreso superior sobre el video
                    ancho_barra = int((ancho - 20) * (porcentaje / 100))
                    cv2.rectangle(frame, (10, 6), (ancho - 10, 18), (30, 41, 59), -1)
                    cv2.rectangle(frame, (10, 6), (10 + ancho_barra, 18), (56, 189, 248), -1)

                    if seguidos == FRAMES_CONFIRMACION and (ahora - ultimo_tiempo_confirmacion) >= COOLDOWN_SEGUNDOS:
                        frase_elegida = tablero_frases[gesto]
                        registrar_seleccion(frase_elegida, "Gesto", gesto, confianza, tamano_mano)
                        ultimo_tiempo_confirmacion = ahora
                        gesto_activo_visual = gesto
                        cola_confirmacion.clear()
                        mensaje = f"¡Confirmado!: {frase_elegida} (Calibración: {escala_calibrada})"
                    else:
                        mensaje = f"Sosteniendo '{tablero_frases[gesto]}': {porcentaje}%"
                else:
                    cola_confirmacion.clear()
                    mensaje = "Gesto no asignado. Usa: Mano abierta, Pulgar arriba/abajo o Victoria"
        else:
            cola_confirmacion.clear()

        return frame, generar_html_tablero(gesto_resaltado, mensaje)
    finally:
        candado_frame.release()

# ==============================================================================
# 5. ACCIONES DE SEGUNDA FORMA DE CONTROL, CUIDADOR Y EXPORTACIÓN
# ==============================================================================
def seleccionar_por_boton(clave_gesto):
    """Permite elegir una frase haciendo clic (segunda forma de control accesible)."""
    global gesto_activo_visual
    frase = tablero_frases[clave_gesto]
    gesto_activo_visual = clave_gesto
    registrar_seleccion(frase, "Botón táctil", clave_gesto, 1.0, 0.0)
    return generar_html_tablero(gesto_activo_visual, f"Seleccionado por botón: {frase}")

def accion_deshacer():
    """Operación POP de la pila: elimina la última frase sin castigar al usuario."""
    global gesto_activo_visual
    if historial_frases:
        borrada = historial_frases.pop()
        gesto_activo_visual = None
        return generar_html_tablero(None, f"Se deshizo '{borrada}'")
    return generar_html_tablero(None, "El historial ya está vacío")

def accion_recalibrar():
    """Reinicia la calibración para adaptar el sistema a una nueva persona o distancia."""
    global escala_calibrada
    escala_calibrada = None
    cola_confirmacion.clear()
    return generar_html_tablero(None, "Calibración reiniciada. Muestra tu mano a la cámara.")

def actualizar_frases_cuidador(f_agua, f_si, f_no, f_bano):
    """Actualiza el diccionario tablero_frases con los textos del cuidador."""
    tablero_frases["Open_Palm"] = f_agua.strip() or "Agua"
    tablero_frases["Thumb_Up"] = f_si.strip() or "Sí"
    tablero_frases["Thumb_Down"] = f_no.strip() or "No"
    tablero_frases["Victory"] = f_bano.strip() or "Baño"
    return (
        generar_html_tablero(gesto_activo_visual, "Frases del tablero actualizadas por el cuidador"),
        f"1. {tablero_frases['Open_Palm']} (Mano abierta)",
        f"2. {tablero_frases['Thumb_Up']} (Pulgar arriba)",
        f"3. {tablero_frases['Thumb_Down']} (Pulgar abajo)",
        f"4. {tablero_frases['Victory']} (Victoria)"
    )

def generar_reporte_datos():
    """Construye el DataFrame de pandas y exporta el archivo JSON sin video ni fotos."""
    if not metricas_sesion:
        df_vacio = pd.DataFrame(columns=["mensaje"])
        df_vacio.loc[0] = ["Aún no hay selecciones registradas en esta sesión"]
        return df_vacio, None

    df = pd.DataFrame(metricas_sesion)
    ruta_json = "metricas_tablero_comunicacion.json"
    df.to_json(ruta_json, orient="records", force_ascii=False, indent=4)
    return df, ruta_json

# ==============================================================================
# 6. CONSTRUCCIÓN DE LA INTERFAZ WEB CON GRADIO
# ==============================================================================
with gr.Blocks(title="Tablero de Comunicación por Gestos - UTS") as demo:
    gr.Markdown("# Tablero de Comunicación por Gestos (Proyecto 9)")
    gr.Markdown("Enciende la cámara y sostén un gesto frente a ella para confirmar la frase, o usa los botones táctiles.")

    with gr.Row():
        with gr.Column(scale=1):
            # Entrada de cámara (captura) y salida separada (video procesado con los 21 puntos)
            camara_entrada = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="1. Captura de cámara (Haz clic aquí para iniciar/detener)",
                height=170
            )
            camara_salida = gr.Image(
                value=imagen_inicial_visor(),
                label="2. Video en vivo con esqueleto MediaPipe (21 puntos)",
                format="jpeg",
                interactive=False
            )
            with gr.Row():
                btn_deshacer = gr.Button("↩️ Deshacer última (Pop)")
                btn_recalibrar = gr.Button("🎯 Recalibrar distancia")

        with gr.Column(scale=1):
            tablero_visual = gr.HTML(value=generar_html_tablero())
            gr.Markdown("### Segunda forma de control (Botones táctiles)")
            with gr.Row():
                b1 = gr.Button("1. Agua (Mano abierta)")
                b2 = gr.Button("2. Sí (Pulgar arriba)")
            with gr.Row():
                b3 = gr.Button("3. No (Pulgar abajo)")
                b4 = gr.Button("4. Baño (Victoria)")

    with gr.Accordion("⚙️ Panel del Cuidador (Editar frases del diccionario)", open=False):
        with gr.Row():
            txt_open = gr.Textbox(value="Agua", label="Gesto: Mano abierta")
            txt_up = gr.Textbox(value="Sí", label="Gesto: Pulgar arriba")
            txt_down = gr.Textbox(value="No", label="Gesto: Pulgar abajo")
            txt_vic = gr.Textbox(value="Baño", label="Gesto: Victoria")
        btn_guardar_frases = gr.Button("Guardar nuevas frases en el diccionario")

    with gr.Accordion("📊 Métricas de Sesión (DataFrame y JSON - Solo números)", open=False):
        btn_exportar = gr.Button("Actualizar tabla y generar JSON")
        tabla_df = gr.Dataframe(label="Registro numérico de selecciones")
        archivo_json = gr.File(label="Descargar archivo JSON")

    # Conexión de eventos en tiempo real: entrada -> procesamiento -> salida con 21 puntos
    camara_entrada.stream(
        fn=procesar_fotograma,
        inputs=camara_entrada,
        outputs=[camara_salida, tablero_visual],
        stream_every=0.15
    )

    # Eventos de botones táctiles (segunda forma de control)
    b1.click(fn=lambda: seleccionar_por_boton("Open_Palm"), outputs=tablero_visual)
    b2.click(fn=lambda: seleccionar_por_boton("Thumb_Up"), outputs=tablero_visual)
    b3.click(fn=lambda: seleccionar_por_boton("Thumb_Down"), outputs=tablero_visual)
    b4.click(fn=lambda: seleccionar_por_boton("Victory"), outputs=tablero_visual)

    # Eventos de pila (deshacer) y calibración
    btn_deshacer.click(fn=accion_deshacer, outputs=tablero_visual)
    btn_recalibrar.click(fn=accion_recalibrar, outputs=tablero_visual)

    # Evento del cuidador
    btn_guardar_frases.click(
        fn=actualizar_frases_cuidador,
        inputs=[txt_open, txt_up, txt_down, txt_vic],
        outputs=[tablero_visual, b1, b2, b3, b4]
    )

    # Evento de análisis de datos
    btn_exportar.click(fn=generar_reporte_datos, outputs=[tabla_df, archivo_json])

# Configuración del servidor para Render (detecta el puerto asignado automáticamente)
puerto = int(os.environ.get("PORT", 7860))
demo.launch(server_name="0.0.0.0", server_port=puerto)
