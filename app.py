import os
import json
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

# Si el modelo no existe aún en el servidor, lo descarga automáticamente
if not os.path.exists(ARCHIVO_MODELO):
    urllib.request.urlretrieve(URL_MODELO, ARCHIVO_MODELO)

# Parámetros ajustables (Generalización: sirven para cualquier persona y distancia)
FRAMES_CONFIRMACION = 6       # Fotogramas seguidos sosteniendo el gesto para confirmar
CONFIANZA_MINIMA = 0.55       # Confianza mínima aceptada de MediaPipe (0 a 1)
UMBRAL_TAMANO_RELATIVO = 0.08 # Tamaño mínimo relativo de la mano respecto al encuadre
COOLDOWN_SEGUNDOS = 1.5       # Pausa tras confirmar para evitar repeticiones accidentales
ANCHO_PROCESO = 320           # Resolución ligera para respuesta instantánea en Render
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

# Variables de estado de sesión y candado anti-cola para evitar retrasos
escala_calibrada = None
ultimo_tiempo_confirmacion = 0.0
gesto_activo_visual = None
candado_frame = threading.Lock()

# Inicialización única del reconocedor de gestos de MediaPipe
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
def calcular_tamano_mano(landmarks):
    """Mide el tamaño normalizado de la palma entre la muñeca (0) y el nudillo medio (9)."""
    p0 = landmarks[PUNTO_MUNECA]
    p9 = landmarks[PUNTO_BASE_MEDIO]
    return math.hypot(p9.x - p0.x, p9.y - p0.y)

def generar_html_tablero(gesto_cargando=None, progreso=0, gesto_resaltado=None,
                         mensaje_estado="Haz clic en la cámara para activar y muestra un gesto",
                         puntos_espejo=None):
    """
    Construye el tablero de 4 tarjetas y embebe las coordenadas normalizadas de los 21 puntos
    para que el navegador dibuje el esqueleto directamente sobre el video de la cámara.
    """
    ultima_frase = historial_frases[-1] if historial_frases else "Esperando selección..."
    tarjetas_html = ""

    for clave_gesto, frase in tablero_frases.items():
        icono, nombre_gesto = INFO_GESTOS[clave_gesto]
        cargando = (clave_gesto == gesto_cargando and progreso > 0)
        confirmado = (clave_gesto == gesto_resaltado)

        if confirmado:
            borde = "3px solid #f5b041"
            fondo = "#243447"
            sombra = "0 0 18px rgba(245, 176, 65, 0.7)"
        elif cargando:
            borde = "3px solid #38bdf8"
            fondo = "#1e334d"
            sombra = "0 0 14px rgba(56, 189, 248, 0.55)"
        else:
            borde = "2px solid #2c3e50"
            fondo = "#162238"
            sombra = "none"

        ancho_barra = progreso if cargando else (100 if confirmado else 0)
        color_barra = "#f5b041" if confirmado else "#38bdf8"

        tarjetas_html += f"""
        <div style="background:{fondo}; border:{borde}; box-shadow:{sombra};
                    border-radius:14px; padding:14px; text-align:center; color:white;">
            <div style="font-size:32px; margin-bottom:4px;">{icono}</div>
            <div style="font-size:21px; font-weight:bold;">{frase}</div>
            <div style="font-size:12px; color:#95a5a6; margin-top:3px;">Gesto: {nombre_gesto}</div>
            <div style="background:#0d1525; height:6px; border-radius:4px; margin-top:8px; overflow:hidden;">
                <div style="background:{color_barra}; width:{ancho_barra}%; height:100%;"></div>
            </div>
        </div>
        """

    historial_texto = " -> ".join(historial_frases[-5:]) if historial_frases else "Sin historial aún"
    datos_puntos_json = json.dumps(puntos_espejo if puntos_espejo else [])

    return f"""
    <div id="datos-esqueleto-mp" data-puntos='{datos_puntos_json}' style="display:none;"></div>
    <div style="background:#0d1525; padding:18px; border-radius:16px; font-family:sans-serif;">
        <h3 style="color:white; text-align:center; margin-top:0;">¿Qué necesita comunicar?</h3>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:14px;">
            {tarjetas_html}
        </div>
        <div style="text-align:center; color:#e2e8f0; font-size:14px; font-weight:bold; margin-bottom:10px;">
            {mensaje_estado}
        </div>
        <div style="background:#f5b041; color:#0d1525; font-size:28px; font-weight:bold;
                    text-align:center; padding:14px; border-radius:12px;">
            {ultima_frase}
        </div>
        <div style="color:#94a3b8; font-size:12px; text-align:center; margin-top:10px;">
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
# 4. PROCESAMIENTO EN TIEMPO REAL (SIN BLOQUEAR EL VIDEO DE LA CÁMARA)
# ==============================================================================
def procesar_fotograma(frame_rgb):
    """Procesa cada fotograma de la única cámara y devuelve el estado + los 21 puntos."""
    global escala_calibrada, ultimo_tiempo_confirmacion, gesto_activo_visual

    if frame_rgb is None:
        return generar_html_tablero(gesto_resaltado=gesto_activo_visual)

    # Candado no bloqueante: evita acumulación de fotogramas y retrasos
    if not candado_frame.acquire(blocking=False):
        return gr.skip()

    try:
        # Redimensionamos y volteamos (modo espejo) para que coincida con el video en pantalla
        frame = cv2.resize(frame_rgb, (ANCHO_PROCESO, ALTO_PROCESO))
        frame = cv2.flip(frame, 1)

        imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        resultado = reconocedor.recognize(imagen_mp)

        mensaje = "Muestra tu mano frente a la cámara"
        gesto_cargando = None
        porcentaje = 0
        puntos_espejo = []

        if resultado.hand_landmarks:
            mano = resultado.hand_landmarks[0]
            # Guardamos los 21 puntos normalizados [x, y] para dibujarlos sobre la webcam
            puntos_espejo = [[round(p.x, 4), round(p.y, 4)] for p in mano]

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
                    gesto_cargando = gesto

                    # Contamos cuántos fotogramas seguidos coinciden al final de la cola
                    seguidos = 0
                    for g in reversed(cola_confirmacion):
                        if g == gesto:
                            seguidos += 1
                        else:
                            break

                    porcentaje = int((seguidos / FRAMES_CONFIRMACION) * 100)
                    ahora = time.time()

                    if seguidos == FRAMES_CONFIRMACION and (ahora - ultimo_tiempo_confirmacion) >= COOLDOWN_SEGUNDOS:
                        frase_elegida = tablero_frases[gesto]
                        registrar_seleccion(frase_elegida, "Gesto", gesto, confianza, tamano_mano)
                        ultimo_tiempo_confirmacion = ahora
                        gesto_activo_visual = gesto
                        cola_confirmacion.clear()
                        porcentaje = 100
                        mensaje = f"¡Confirmado!: {frase_elegida} (Calibración: {escala_calibrada})"
                    else:
                        mensaje = f"Sosteniendo '{tablero_frases[gesto]}': {porcentaje}%"
                else:
                    cola_confirmacion.clear()
                    mensaje = "Gesto no asignado. Usa: Mano abierta, Pulgar arriba/abajo o Victoria"
        else:
            cola_confirmacion.clear()

        return generar_html_tablero(
            gesto_cargando=gesto_cargando,
            progreso=porcentaje,
            gesto_resaltado=gesto_activo_visual,
            mensaje_estado=mensaje,
            puntos_espejo=puntos_espejo
        )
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
    return generar_html_tablero(
        gesto_resaltado=gesto_activo_visual,
        mensaje_estado=f"Seleccionado por botón: {frase}"
    )

def accion_deshacer():
    """Operación POP de la pila: elimina la última frase sin castigar al usuario."""
    global gesto_activo_visual
    if historial_frases:
        borrada = historial_frases.pop()
        gesto_activo_visual = None
        return generar_html_tablero(mensaje_estado=f"Se deshizo '{borrada}'")
    return generar_html_tablero(mensaje_estado="El historial ya está vacío")

def accion_recalibrar():
    """Reinicia la calibración para adaptar el sistema a una nueva persona o distancia."""
    global escala_calibrada
    escala_calibrada = None
    cola_confirmacion.clear()
    return generar_html_tablero(mensaje_estado="Calibración reiniciada. Muestra tu mano a la cámara.")

def actualizar_frases_cuidador(f_agua, f_si, f_no, f_bano):
    """Actualiza el diccionario tablero_frases con los textos del cuidador."""
    tablero_frases["Open_Palm"] = f_agua.strip() or "Agua"
    tablero_frases["Thumb_Up"] = f_si.strip() or "Sí"
    tablero_frases["Thumb_Down"] = f_no.strip() or "No"
    tablero_frases["Victory"] = f_bano.strip() or "Baño"
    return (
        generar_html_tablero(gesto_resaltado=gesto_activo_visual, mensaje_estado="Frases del tablero actualizadas"),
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
# 6. SUPERPOSICIÓN DE LOS 21 PUNTOS DIRECTAMENTE SOBRE LA ÚNICA CÁMARA
# ==============================================================================
JS_SUPERPOSICION_MANO = """
() => {
    const CONEXIONES = [
        [0,1],[1,2],[2,3],[3,4],
        [0,5],[5,6],[6,7],[7,8],
        [5,9],[9,10],[10,11],[11,12],
        [9,13],[13,14],[14,15],[15,16],
        [13,17],[17,18],[18,19],[19,20],
        [0,17]
    ];

    function dibujarSobreWebcam() {
        const contenedor = document.getElementById("camara-unica-mp");
        if (!contenedor) {
            requestAnimationFrame(dibujarSobreWebcam);
            return;
        }

        const video = contenedor.querySelector("video");
        let canvas = contenedor.querySelector("#canvas-esqueleto-mp");

        if (video && video.videoWidth > 0) {
            const padre = video.parentElement;
            if (!canvas) {
                padre.style.position = "relative";
                canvas = document.createElement("canvas");
                canvas.id = "canvas-esqueleto-mp";
                canvas.style.position = "absolute";
                canvas.style.pointerEvents = "none";
                canvas.style.zIndex = "20";
                padre.appendChild(canvas);
            }

            // Ajusta el canvas transparente exactamente al tamaño y posición del video
            canvas.style.top = video.offsetTop + "px";
            canvas.style.left = video.offsetLeft + "px";
            canvas.style.width = video.clientWidth + "px";
            canvas.style.height = video.clientHeight + "px";
            if (canvas.width !== video.clientWidth || canvas.height !== video.clientHeight) {
                canvas.width = video.clientWidth;
                canvas.height = video.clientHeight;
            }

            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, canvas.width, canvas.height);

            // Detecta si Gradio aplicó espejo CSS (scaleX(-1)) al elemento <video>
            const transformacion = window.getComputedStyle(video).transform;
            const esEspejoCSS = transformacion && transformacion.includes("-1");

            const nodoDatos = document.getElementById("datos-esqueleto-mp");
            if (nodoDatos) {
                const puntos = JSON.parse(nodoDatos.getAttribute("data-puntos") || "[]");
                if (puntos.length === 21) {
                    const mapX = (nx) => (esEspejoCSS ? nx : (1 - nx)) * canvas.width;
                    const mapY = (ny) => ny * canvas.height;

                    // Líneas verdes del esqueleto
                    ctx.strokeStyle = "#00e68c";
                    ctx.lineWidth = 2.5;
                    for (const [a, b] of CONEXIONES) {
                        ctx.beginPath();
                        ctx.moveTo(mapX(puntos[a][0]), mapY(puntos[a][1]));
                        ctx.lineTo(mapX(puntos[b][0]), mapY(puntos[b][1]));
                        ctx.stroke();
                    }

                    // 21 puntos rojos en las articulaciones
                    ctx.fillStyle = "#ff3c3c";
                    for (const [px, py] of puntos) {
                        ctx.beginPath();
                        ctx.arc(mapX(px), mapY(py), 4, 0, 2 * Math.PI);
                        ctx.fill();
                    }
                }
            }
        } else if (canvas) {
            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, canvas.width, canvas.height);
        }

        requestAnimationFrame(dibujarSobreWebcam);
    }

    requestAnimationFrame(dibujarSobreWebcam);
}
"""

# ==============================================================================
# 7. CONSTRUCCIÓN DE LA INTERFAZ WEB CON GRADIO (UNA SOLA CÁMARA)
# ==============================================================================
with gr.Blocks(title="Tablero de Comunicación por Gestos - UTS") as demo:
    gr.Markdown("# Tablero de Comunicación por Gestos (Proyecto 9)")
    gr.Markdown("Haz clic en la cámara para iniciar y sostén un gesto frente a ella, o usa los botones táctiles.")

    with gr.Row():
        with gr.Column(scale=1):
            # ÚNICO cuadro de cámara: jamás se sobrescribe en outputs, por lo que nunca desaparece
            camara_entrada = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="Cámara del usuario",
                elem_id="camara-unica-mp"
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

    # Inicia el lienzo transparente que dibuja los 21 puntos sobre la única cámara
    demo.load(fn=None, js=JS_SUPERPOSICION_MANO)

    # Flujo en tiempo real: actualiza el tablero y las coordenadas de los 21 puntos sin tocar la cámara
    camara_entrada.stream(
        fn=procesar_fotograma,
        inputs=camara_entrada,
        outputs=[tablero_visual],
        stream_every=0.12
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
