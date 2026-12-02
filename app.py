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
# 1. CONSTANTES DE GENERALIZACIÓN Y RENDIMIENTO EN TIEMPO REAL
# ==============================================================================
URL_MODELO = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
)
ARCHIVO_MODELO = "gesture_recognizer.task"

if not os.path.exists(ARCHIVO_MODELO):
    urllib.request.urlretrieve(URL_MODELO, ARCHIVO_MODELO)

# Parámetros ajustables (Generalización: sirven para cualquier persona y distancia)
FRAMES_CONFIRMACION = 4         # Fotogramas seguidos (~0.9 s) sosteniendo el gesto para confirmar
FRAMES_CALIBRACION = 4          # Muestras para fijar la distancia de referencia al calibrar
CONFIANZA_MINIMA = 0.55         # Confianza mínima aceptada de MediaPipe (0 a 1)
UMBRAL_TAMANO_RELATIVO = 0.07   # Tamaño mínimo absoluto permitido para evitar detecciones lejanas
FACTOR_DISTANCIA_MIN = 0.55     # Tolerancia mínima respecto a la distancia calibrada
FACTOR_DISTANCIA_MAX = 1.75     # Tolerancia máxima respecto a la distancia calibrada
COOLDOWN_SEGUNDOS = 1.5         # Pausa tras confirmar para evitar repeticiones accidentales

# Control de fluidez (evita acumulación de fotogramas en cola)
ANCHO_PROCESO = 320
ALTO_PROCESO = 240
INTERVALO_STREAM = 0.22         # ~4.5 FPS estables en servidor web
INTERVALO_MINIMO_PROCESO = 0.16 # Descarta ráfagas de cuadros atrasados en cola

# Puntos clave de MediaPipe (0: muñeca, 9: base del dedo corazón)
PUNTO_MUNECA = 0
PUNTO_BASE_MEDIO = 9

# ------------------------------------------------------------------------------
# ESPEJO: ¿el fotograma que recibe Python ya llega volteado por Gradio?
#   False -> Python recibe la imagen real (sin voltear). Es lo que se intenta
#            configurar en la sección 7 (mirror=False).
#   True  -> Gradio no permitió desactivar el espejo; las coordenadas ya vienen
#            en "vista espejo" y el JS no debe voltearlas otra vez.
# Se ajusta automáticamente al crear la cámara; no hace falta tocarlo.
# ------------------------------------------------------------------------------
FRAME_LLEGA_ESPEJADO = False

# Íconos actualizados y etiquetas de cada gesto
INFO_GESTOS = {
    "Open_Palm": ("🖐️", "Mano abierta"),
    "Thumb_Up": ("👍", "Pulgar arriba"),
    "Thumb_Down": ("👎", "Pulgar abajo"),
    "Victory": ("✌️", "Signo de paz")
}

# ==============================================================================
# 2. ESTRUCTURAS DE DATOS DEL PROYECTO
# ==============================================================================
# 1) DICCIONARIO: Asocia cada gesto de MediaPipe con su frase editable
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

# Lista de registros numéricos para exportar a DataFrame y JSON (cero imágenes/video)
metricas_sesion = []

# Variables globales de calibración, control de cola y estado
escala_calibrada = None
modo_calibracion = True
muestras_calibracion = []
ultimo_tiempo_confirmacion = 0.0
ultimo_fin_proceso = 0.0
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


def obtener_texto_calibracion():
    """Devuelve el indicador visual del estado actual de calibración de distancia."""
    if modo_calibracion:
        return f"🎯 Calibrando distancia ({len(muestras_calibracion)}/{FRAMES_CALIBRACION})..."
    if escala_calibrada is not None:
        d_min = round(max(UMBRAL_TAMANO_RELATIVO, escala_calibrada * FACTOR_DISTANCIA_MIN), 3)
        d_max = round(escala_calibrada * FACTOR_DISTANCIA_MAX, 3)
        return f"📏 Distancia calibrada: {escala_calibrada} (rango activo: {d_min} – {d_max})"
    return "📏 Sin calibrar"


def generar_html_tablero(
    gesto_cargando=None,
    progreso=0,
    gesto_resaltado=None,
    mensaje_estado="Haz clic en la cámara para activar y muestra tu mano",
    puntos_crudos=None
):
    """Construye el tablero visual y adjunta las coordenadas normalizadas de los 21 puntos."""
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
            <div style="font-size:34px; margin-bottom:4px;">{icono}</div>
            <div style="font-size:21px; font-weight:bold;">{frase}</div>
            <div style="font-size:12px; color:#95a5a6; margin-top:3px;">Gesto: {nombre_gesto}</div>
            <div style="background:#0d1525; height:6px; border-radius:4px; margin-top:8px; overflow:hidden;">
                <div style="background:{color_barra}; width:{ancho_barra}%; height:100%;"></div>
            </div>
        </div>
        """

    historial_texto = " -> ".join(historial_frases[-5:]) if historial_frases else "Sin historial aún"
    datos_puntos_json = json.dumps(puntos_crudos if puntos_crudos else [])
    info_calibracion = obtener_texto_calibracion()
    flag_espejado = "1" if FRAME_LLEGA_ESPEJADO else "0"

    return f"""
    <div id="datos-esqueleto-mp" data-puntos='{datos_puntos_json}' data-frame-espejado="{flag_espejado}" style="display:none;"></div>
    <div style="background:#0d1525; padding:18px; border-radius:16px; font-family:sans-serif;">
        <h3 style="color:white; text-align:center; margin:0 0 6px 0;">¿Qué necesita comunicar?</h3>
        <div style="text-align:center; color:#38bdf8; font-size:12px; margin-bottom:12px;">
            {info_calibracion}
        </div>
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
    historial_frases.append(frase)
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
# 4. PROCESAMIENTO EN TIEMPO REAL (DESCARTE DE COLA Y CALIBRACIÓN ACTIVA)
# ==============================================================================
def procesar_fotograma(frame_rgb):
    """Procesa solo fotogramas frescos, calibra distancia y devuelve puntos sin bloquear el video."""
    global escala_calibrada, modo_calibracion, ultimo_tiempo_confirmacion
    global gesto_activo_visual, ultimo_fin_proceso

    if frame_rgb is None:
        return generar_html_tablero(gesto_resaltado=gesto_activo_visual)

    # 1. Candado no bloqueante: si hay un cálculo en curso, descarta el cuadro entrante
    if not candado_frame.acquire(blocking=False):
        return gr.skip()

    try:
        ahora = time.time()
        # 2. Filtro anti-ráfaga: descarta fotogramas viejos que llegaron acumulados en cola
        if (ahora - ultimo_fin_proceso) < INTERVALO_MINIMO_PROCESO:
            return gr.skip()

        # No se voltea nada en Python: el espejo se aplica una sola vez, en el navegador
        frame_ligero = cv2.resize(frame_rgb, (ANCHO_PROCESO, ALTO_PROCESO))
        frame_ligero = np.ascontiguousarray(frame_ligero)
        imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_ligero)
        resultado = reconocedor.recognize(imagen_mp)

        mensaje = "Muestra tu mano frente a la cámara"
        gesto_cargando = None
        porcentaje = 0
        puntos_crudos = []

        if resultado.hand_landmarks:
            mano = resultado.hand_landmarks[0]
            puntos_crudos = [[round(p.x, 4), round(p.y, 4)] for p in mano]
            tamano_mano = calcular_tamano_mano(mano)

            # Paso A: Si está en modo calibración, captura muestras de la distancia actual
            if modo_calibracion:
                cola_confirmacion.clear()
                if tamano_mano >= UMBRAL_TAMANO_RELATIVO:
                    muestras_calibracion.append(tamano_mano)
                    if len(muestras_calibracion) >= FRAMES_CALIBRACION:
                        escala_calibrada = round(sum(muestras_calibracion) / len(muestras_calibracion), 4)
                        muestras_calibracion.clear()
                        modo_calibracion = False
                        mensaje = f"✅ ¡Calibrado! Nueva escala de distancia: {escala_calibrada}"
                    else:
                        mensaje = f"🎯 Mantén tu mano quieta para calibrar ({len(muestras_calibracion)}/{FRAMES_CALIBRACION})..."
                else:
                    mensaje = "🎯 Acerca un poco más tu mano para calibrar la distancia"

            # Paso B: Detección normal usando el rango dinámico de la distancia calibrada
            else:
                dist_min = max(UMBRAL_TAMANO_RELATIVO, escala_calibrada * FACTOR_DISTANCIA_MIN)
                dist_max = escala_calibrada * FACTOR_DISTANCIA_MAX

                if tamano_mano < dist_min:
                    cola_confirmacion.clear()
                    mensaje = "📏 Mano muy lejos de la distancia calibrada (acércate o recalibra)"
                elif tamano_mano > dist_max:
                    cola_confirmacion.clear()
                    mensaje = "📏 Mano muy cerca de la distancia calibrada (aléjate o recalibra)"
                elif resultado.gestures:
                    gesto = resultado.gestures[0][0].category_name
                    confianza = resultado.gestures[0][0].score

                    if gesto in tablero_frases and confianza >= CONFIANZA_MINIMA:
                        cola_confirmacion.append(gesto)
                        gesto_cargando = gesto

                        seguidos = 0
                        for g in reversed(cola_confirmacion):
                            if g == gesto:
                                seguidos += 1
                            else:
                                break

                        porcentaje = int((seguidos / FRAMES_CONFIRMACION) * 100)
                        tiempo_actual = time.time()

                        if seguidos == FRAMES_CONFIRMACION and (tiempo_actual - ultimo_tiempo_confirmacion) >= COOLDOWN_SEGUNDOS:
                            frase_elegida = tablero_frases[gesto]
                            registrar_seleccion(frase_elegida, "Gesto", gesto, confianza, tamano_mano)
                            ultimo_tiempo_confirmacion = tiempo_actual
                            gesto_activo_visual = gesto
                            cola_confirmacion.clear()
                            porcentaje = 100
                            mensaje = f"✅ ¡Confirmado!: {frase_elegida}"
                        else:
                            mensaje = f"Sosteniendo '{tablero_frases[gesto]}': {porcentaje}%"
                    else:
                        cola_confirmacion.clear()
                        mensaje = "Gesto no asignado. Usa: 🖐️ Mano abierta, 👍 Pulgar arriba, 👎 Pulgar abajo o ✌️ Paz"
        else:
            cola_confirmacion.clear()
            if modo_calibracion:
                mensaje = "🎯 Modo calibración activo: muestra tu mano a la distancia deseada"

        ultimo_fin_proceso = time.time()
        return generar_html_tablero(
            gesto_cargando=gesto_cargando,
            progreso=porcentaje,
            gesto_resaltado=gesto_activo_visual,
            mensaje_estado=mensaje,
            puntos_crudos=puntos_crudos
        )
    finally:
        candado_frame.release()


# ==============================================================================
# 5. ACCIONES DE BOTONES TÁCTILES, CALIBRACIÓN, CUIDADOR Y EXPORTACIÓN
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
    """Activa el modo calibración para que el sistema vuelva a medir la distancia de la mano."""
    global escala_calibrada, modo_calibracion
    escala_calibrada = None
    modo_calibracion = True
    muestras_calibracion.clear()
    cola_confirmacion.clear()
    return generar_html_tablero(
        gesto_resaltado=gesto_activo_visual,
        mensaje_estado="🎯 Calibración reiniciada: coloca tu mano frente a la cámara a la nueva distancia"
    )


def actualizar_frases_cuidador(f_agua, f_si, f_no, f_bano):
    """Actualiza el diccionario tablero_frases con los textos del cuidador."""
    tablero_frases["Open_Palm"] = f_agua.strip() or "Agua"
    tablero_frases["Thumb_Up"] = f_si.strip() or "Sí"
    tablero_frases["Thumb_Down"] = f_no.strip() or "No"
    tablero_frases["Victory"] = f_bano.strip() or "Baño"
    return (
        generar_html_tablero(gesto_resaltado=gesto_activo_visual, mensaje_estado="Frases del tablero actualizadas"),
        f"1. {tablero_frases['Open_Palm']} (🖐️ Mano abierta)",
        f"2. {tablero_frases['Thumb_Up']} (👍 Pulgar arriba)",
        f"3. {tablero_frases['Thumb_Down']} (👎 Pulgar abajo)",
        f"4. {tablero_frases['Victory']} (✌️ Signo de paz)"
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
# 6. SUPERPOSICIÓN PRECISA DE LOS 21 PUNTOS SOBRE EL VIDEO EN VIVO
# ==============================================================================
# Regla del espejo (se aplica UNA sola vez):
#   - El <video> siempre se muestra en espejo (scaleX(-1)), como un espejo real.
#   - Si Python recibió el fotograma SIN voltear -> x_pantalla = 1 - x
#   - Si Python recibió el fotograma ya volteado -> x_pantalla = x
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

        if (video && video.videoWidth > 0 && video.videoHeight > 0) {
            const padre = video.parentElement;
            if (!canvas) {
                padre.style.position = "relative";
                canvas = document.createElement("canvas");
                canvas.id = "canvas-esqueleto-mp";
                canvas.style.position = "absolute";
                canvas.style.pointerEvents = "none";
                canvas.style.zIndex = "25";
                padre.appendChild(canvas);
            }

            // Vista tipo espejo uniforme para el <video>
            video.style.transform = "scaleX(-1)";

            const videoRect = video.getBoundingClientRect();
            const padreRect = padre.getBoundingClientRect();

            canvas.style.left = (videoRect.left - padreRect.left) + "px";
            canvas.style.top = (videoRect.top - padreRect.top) + "px";
            canvas.style.width = videoRect.width + "px";
            canvas.style.height = videoRect.height + "px";

            const w = Math.round(videoRect.width);
            const h = Math.round(videoRect.height);
            if (canvas.width !== w || canvas.height !== h) {
                canvas.width = w;
                canvas.height = h;
            }

            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, w, h);

            // Área exacta del video visible dentro de object-fit: contain (sin bordes negros)
            const videoRatio = video.videoWidth / video.videoHeight;
            const elemRatio = w / h;
            let renderW = w, renderH = h, offsetX = 0, offsetY = 0;

            if (elemRatio > videoRatio) {
                renderH = h;
                renderW = h * videoRatio;
                offsetX = (w - renderW) / 2;
            } else {
                renderW = w;
                renderH = w / videoRatio;
                offsetY = (h - renderH) / 2;
            }

            const nodoDatos = document.getElementById("datos-esqueleto-mp");
            if (nodoDatos) {
                let puntos = [];
                try {
                    puntos = JSON.parse(nodoDatos.getAttribute("data-puntos") || "[]");
                } catch (e) {
                    puntos = [];
                }
                const frameEspejado = nodoDatos.getAttribute("data-frame-espejado") === "1";

                if (puntos.length === 21) {
                    // Si el frame llegó sin voltear, hay que espejar X para coincidir con el video
                    const mapX = (nx) => offsetX + (frameEspejado ? nx : (1 - nx)) * renderW;
                    const mapY = (ny) => offsetY + ny * renderH;

                    // Líneas verdes del esqueleto
                    ctx.strokeStyle = "#00ff88";
                    ctx.lineWidth = 3;
                    ctx.lineCap = "round";
                    for (const [a, b] of CONEXIONES) {
                        ctx.beginPath();
                        ctx.moveTo(mapX(puntos[a][0]), mapY(puntos[a][1]));
                        ctx.lineTo(mapX(puntos[b][0]), mapY(puntos[b][1]));
                        ctx.stroke();
                    }

                    // 21 puntos rojos con borde blanco en las articulaciones
                    for (const [px, py] of puntos) {
                        const cx = mapX(px);
                        const cy = mapY(py);
                        ctx.beginPath();
                        ctx.arc(cx, cy, 4.5, 0, 2 * Math.PI);
                        ctx.fillStyle = "#ff3b3b";
                        ctx.fill();
                        ctx.lineWidth = 1.5;
                        ctx.strokeStyle = "#ffffff";
                        ctx.stroke();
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
# 7. CONSTRUCCIÓN DE LA INTERFAZ WEB CON GRADIO (DESPLIEGUE EN RENDER)
# ==============================================================================
def crear_camara():
    """Crea la cámara intentando desactivar el espejo nativo de Gradio.

    Prueba varias formas porque el parámetro cambia según la versión de Gradio.
    Si ninguna permite desactivar el espejo, marca FRAME_LLEGA_ESPEJADO = True
    para que el JS no vuelva a voltear las coordenadas.
    """
    global FRAME_LLEGA_ESPEJADO
    base = dict(
        sources=["webcam"],
        streaming=True,
        label="Cámara del usuario",
        elem_id="camara-unica-mp",
    )
    constraints = {"video": {"width": {"ideal": 320}, "height": {"ideal": 240}}}

    intentos = [
        # Gradio 6: WebcamOptions(mirror=False)
        ("webcam_options", lambda: gr.Image(
            **base,
            webcam_options=gr.WebcamOptions(mirror=False, constraints=constraints))),
        # Gradio 5: mirror_webcam=False
        ("mirror_webcam", lambda: gr.Image(**base, mirror_webcam=False)),
    ]

    for nombre, fabrica in intentos:
        try:
            cam = fabrica()
            FRAME_LLEGA_ESPEJADO = False
            print(f"[Cámara] Espejo nativo desactivado con: {nombre}")
            return cam
        except Exception as e:
            print(f"[Cámara] '{nombre}' no disponible: {e}")

    # Último recurso: la cámara conserva el espejo por defecto de Gradio
    FRAME_LLEGA_ESPEJADO = True
    print("[Cámara] No se pudo desactivar el espejo; se compensa en el JS.")
    return gr.Image(**base)


with gr.Blocks(title="Tablero de Comunicación por Gestos - UTS") as demo:
    gr.Markdown("# Tablero de Comunicación por Gestos")
    gr.Markdown("Haz clic en la cámara para iniciar y sostén un gesto frente a ella, o usa los botones táctiles.")

    with gr.Row():
        with gr.Column(scale=1):
            camara_entrada = crear_camara()

            with gr.Row():
                btn_deshacer = gr.Button("↩️ Deshacer última (Pop)")
                btn_recalibrar = gr.Button("🎯 Calibrar distancia")

        with gr.Column(scale=1):
            tablero_visual = gr.HTML(value=generar_html_tablero())
            gr.Markdown("### Segunda forma de control (Botones táctiles)")
            with gr.Row():
                b1 = gr.Button("1. Agua (🖐️ Mano abierta)")
                b2 = gr.Button("2. Sí (👍 Pulgar arriba)")
            with gr.Row():
                b3 = gr.Button("3. No (👎 Pulgar abajo)")
                b4 = gr.Button("4. Baño (✌️ Signo de paz)")

    with gr.Accordion("⚙️ Panel del Cuidador (Editar frases del diccionario)", open=False):
        with gr.Row():
            txt_open = gr.Textbox(value="Agua", label="Gesto: 🖐️ Mano abierta")
            txt_up = gr.Textbox(value="Sí", label="Gesto: 👍 Pulgar arriba")
            txt_down = gr.Textbox(value="No", label="Gesto: 👎 Pulgar abajo")
            txt_vic = gr.Textbox(value="Baño", label="Gesto: ✌️ Signo de paz")
        btn_guardar_frases = gr.Button("Guardar nuevas frases en el diccionario")

    with gr.Accordion("📊 Métricas de Sesión (DataFrame y JSON - Solo números)", open=False):
        btn_exportar = gr.Button("Actualizar tabla y generar JSON")
        tabla_df = gr.Dataframe(label="Registro numérico de selecciones")
        archivo_json = gr.File(label="Descargar archivo JSON")

    # Inicia la superposición de los 21 puntos sobre la única cámara
    demo.load(fn=None, js=JS_SUPERPOSICION_MANO)

    # Flujo en tiempo real con frecuencia controlada para evitar cola de fotogramas
    camara_entrada.stream(
        fn=procesar_fotograma,
        inputs=camara_entrada,
        outputs=[tablero_visual],
        stream_every=INTERVALO_STREAM
    )

    # Eventos de botones táctiles
    b1.click(fn=lambda: seleccionar_por_boton("Open_Palm"), outputs=tablero_visual)
    b2.click(fn=lambda: seleccionar_por_boton("Thumb_Up"), outputs=tablero_visual)
    b3.click(fn=lambda: seleccionar_por_boton("Thumb_Down"), outputs=tablero_visual)
    b4.click(fn=lambda: seleccionar_por_boton("Victory"), outputs=tablero_visual)

    # Eventos de pila (deshacer) y calibración de distancia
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
