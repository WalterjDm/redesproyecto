"""Cliente de captura — estación del usuario sordo.

Abre la cámara, extrae los puntos clave de cada cuadro con MediaPipe y los envía
al servidor por WebSocket (sobre TCP). La imagen nunca sale de esta computadora:
solo viajan los 258 números de cada cuadro.

El envío corre en un hilo aparte para que la cámara no se congele si la red se
pone lenta. Si se pierde la conexión, el hilo reintenta cada 2 segundos. Otro hilo
recibe lo que manda el servidor: los ack (para el RTT), la seña reconocida y la
oración, que se muestran como subtítulo abajo de la imagen y en la consola.

También llega lo que dice en voz alta la persona oyente (mensaje "voz", transcrito
por el servidor): se muestra en otra franja, en amarillo y con la etiqueta «Oyente».

Uso:
    python captura.py --servidor 192.168.1.10
    python captura.py --servidor 127.0.0.1 --fps 15
    python captura.py --servidor 127.0.0.1 --simular   # sin cámara (prueba de red)

Teclas en la ventana de la cámara: Esc para salir.
"""

import argparse
import json
import queue
import threading
import time

import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

DECIMALES = 4  # 0.5123 → reduce el JSON sin perder precisión útil
ACK_CADA = 30  # debe coincidir con servidor.py


class Emisor(threading.Thread):
    """Hilo que mantiene la conexión WebSocket y envía los cuadros de la cola."""

    def __init__(self, url: str, nombre: str):
        super().__init__(daemon=True)
        self.url = url
        self.nombre = nombre
        self.cola: queue.Queue = queue.Queue(maxsize=60)
        self.activo = True
        self.conectado = False
        self.rtt_ms: float | None = None
        self.descartados = 0
        # Momento de envío de los cuadros que piden ack, para calcular el RTT al llegar.
        self._envios_ack: dict[int, float] = {}
        # Lo último que mandó el servidor, para mostrarlo como subtítulo.
        self.ultima_sena: tuple[str, float, float] | None = None   # (seña, confianza, t)
        self.ultima_oracion: tuple[str, float] | None = None       # (texto, t)
        self.ultima_voz: tuple[str, float] | None = None           # (texto, t) del oyente

    def encolar(self, mensaje: dict) -> None:
        try:
            self.cola.put_nowait(mensaje)
        except queue.Full:
            # Si la red no da abasto se descarta el cuadro más viejo, no se bloquea la cámara.
            try:
                self.cola.get_nowait()
            except queue.Empty:
                pass
            self.descartados += 1
            self.cola.put_nowait(mensaje)

    def run(self) -> None:
        while self.activo:
            try:
                with connect(self.url, open_timeout=5) as ws:
                    ws.send(json.dumps({"tipo": "registro", "rol": "sordo", "nombre": self.nombre}))
                    print(f"Conectado a {self.url}: {ws.recv(timeout=5)}")
                    # Los cuadros acumulados mientras no había conexión ya son viejos:
                    # una seña de hace 2 s no sirve en tiempo real, así que se descartan.
                    while not self.cola.empty():
                        self.cola.get_nowait()
                    self._envios_ack.clear()
                    self.conectado = True
                    # Un hilo lee todo lo que manda el servidor (acks, señas, oraciones)
                    # mientras este hilo envía. Antes solo se leía el ack de cada 30
                    # cuadros y cualquier otro mensaje se perdía.
                    receptor = threading.Thread(target=self._recibir, args=(ws,), daemon=True)
                    receptor.start()
                    self._enviar(ws)
            except (OSError, TimeoutError, WebSocketException) as error:
                if self.conectado:
                    print(f"Se perdió la conexión ({error}). Reintentando...")
                else:
                    print(f"No se pudo conectar a {self.url} ({error}). Reintentando en 2 s...")
            self.conectado = False
            if self.activo:
                time.sleep(2)

    def _enviar(self, ws) -> None:
        while self.activo:
            try:
                mensaje = self.cola.get(timeout=0.5)
            except queue.Empty:
                continue
            if mensaje["seq"] % ACK_CADA == 0:
                # Se anota el momento justo antes de enviar; el hilo receptor calcula el
                # RTT al llegar el ack. perf_counter: en Windows time.monotonic() solo
                # avanza cada ~15.6 ms.
                self._envios_ack[mensaje["seq"]] = time.perf_counter()
            ws.send(json.dumps(mensaje, separators=(",", ":")))

    def _recibir(self, ws) -> None:
        try:
            for texto in ws:
                ahora = time.perf_counter()
                respuesta = json.loads(texto)
                tipo = respuesta.get("tipo")
                if tipo == "ack":
                    enviado = self._envios_ack.pop(respuesta.get("seq"), None)
                    if enviado is not None:
                        self.rtt_ms = (ahora - enviado) * 1000
                elif tipo == "traduccion":
                    self.ultima_sena = (respuesta["sena"], respuesta.get("confianza", 0.0), ahora)
                    print(f"Seña: {respuesta['sena']} ({respuesta.get('confianza', 0):.0%})")
                elif tipo == "oracion":
                    self.ultima_oracion = (respuesta["texto"], ahora)
                    print(f"Oración: {respuesta['texto']}")
                elif tipo == "voz":
                    self.ultima_voz = (respuesta["texto"], ahora)
                    print(f"Oyente: {respuesta['texto']}")
        except (WebSocketException, OSError, json.JSONDecodeError, KeyError):
            # Al cerrarse la conexión, el hilo emisor se entera por su lado y reconecta.
            pass

    def detener(self) -> None:
        self.activo = False


def armar_mensaje(seq: int, vector: np.ndarray) -> dict:
    """Mensaje de la sección 7.2 del documento. Mismo orden que extractor.vectorizar:
    postura (132) | mano izquierda (63) | mano derecha (63)."""
    # Pasar a float64 ANTES de redondear: un float32 redondeado sigue siendo inexacto
    # y al convertirlo a JSON sale como 0.12340000271797180 (17 cifras en vez de 6).
    # Ese error multiplicaba por 2.5 el tamaño de cada mensaje.
    v = np.round(vector.astype(np.float64), DECIMALES)
    return {
        "tipo": "landmarks",
        "seq": seq,
        "t": time.time(),
        "pose": v[:132].tolist(),
        "mano_izq": v[132:195].tolist(),
        "mano_der": v[195:].tolist(),
    }


def bucle_simulado(emisor: Emisor, fps: float, duracion: float | None) -> None:
    """Envía vectores aleatorios con el mismo tamaño que los reales. Sirve para
    probar la red y medir el tráfico sin cámara."""
    rng = np.random.default_rng()
    inicio = time.monotonic()
    seq = 0
    print("Modo simulado: enviando vectores aleatorios de 258 valores. Ctrl+C para salir.")
    try:
        while duracion is None or time.monotonic() - inicio < duracion:
            emisor.encolar(armar_mensaje(seq, rng.random(258, dtype=np.float32)))
            seq += 1
            if seq % int(fps * 2) == 0:
                rtt = f"{emisor.rtt_ms:.1f} ms" if emisor.rtt_ms is not None else "—"
                print(f"Enviados {seq} cuadros | RTT {rtt} | descartados {emisor.descartados}")
            time.sleep(1 / fps)
    except KeyboardInterrupt:
        pass


SUBTITULO_ORACION_S = 6.0  # cuánto se ve la oración en pantalla
SUBTITULO_SENA_S = 3.0     # cuánto se ve la última seña si no hay oración nueva
SUBTITULO_VOZ_S = 8.0      # cuánto se ve lo que dijo el oyente (hay que leerlo entero)
BLANCO = (255, 255, 255)
AMARILLO = (0, 220, 255)   # BGR: la voz del oyente se distingue de la oración propia


def texto_subtitulo(emisor: Emisor, ahora: float) -> tuple[str, str] | None:
    """Qué mostrar abajo de la imagen: (etiqueta, texto), o None si no hay nada reciente.
    La oración tiene prioridad sobre la seña suelta."""
    if emisor.ultima_oracion and ahora - emisor.ultima_oracion[1] < SUBTITULO_ORACION_S:
        return "Oración", emisor.ultima_oracion[0]
    if emisor.ultima_sena and ahora - emisor.ultima_sena[2] < SUBTITULO_SENA_S:
        sena, confianza, _ = emisor.ultima_sena
        return "Seña", f"{sena.replace('_', ' ')} ({confianza:.0%})"
    return None


def texto_oyente(emisor: Emisor, ahora: float) -> str | None:
    """Lo último que dijo el oyente, mientras siga vigente en pantalla."""
    if emisor.ultima_voz and ahora - emisor.ultima_voz[1] < SUBTITULO_VOZ_S:
        return emisor.ultima_voz[0]
    return None


def dibujar_subtitulo(cuadro, etiqueta: str, texto: str, color=BLANCO, abajo: int = 0) -> int:
    """Franja oscura semitransparente con el texto (como un subtítulo). `abajo` es cuánto
    espacio dejar libre al pie de la imagen, para apilar dos franjas; devuelve dónde
    empieza la franja dibujada. OpenCV 5 trae una fuente Unicode integrada: dibuja
    tildes, eñes y signos de apertura."""
    import cv2

    alto, ancho = cuadro.shape[:2]
    escala, grosor = 0.8, 2
    lineas: list[str] = []
    for palabra in f"{etiqueta}: {texto}".split():
        prueba = f"{lineas[-1]} {palabra}" if lineas else palabra
        (w, _), _ = cv2.getTextSize(prueba, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor)
        if lineas and w <= ancho - 30:
            lineas[-1] = prueba
        else:
            lineas.append(palabra)
    alto_linea = 32
    pie = alto - abajo
    y0 = pie - 20 - alto_linea * len(lineas)
    franja = cuadro.copy()
    cv2.rectangle(franja, (0, y0 - 12), (ancho, pie), (0, 0, 0), -1)
    cv2.addWeighted(franja, 0.6, cuadro, 0.4, 0, dst=cuadro)
    for i, linea in enumerate(lineas):
        cv2.putText(cuadro, linea, (15, y0 + alto_linea * i + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    escala, color, grosor, cv2.LINE_AA)
    return y0 - 12


def bucle_camara(emisor: Emisor, fps: float, indice: int,
                 sin_dibujar: bool = False,
                 normalizar_iluminacion: bool = False) -> None:
    # extractor va antes que cv2: define la variable que acelera la cámara en Windows.
    from extractor import Extractor, abrir_camara, dibujar, leer_cuadro

    import cv2

    cap = abrir_camara(indice)

    extractor = Extractor(
        ancho_procesamiento=480,
        normalizar_iluminacion=normalizar_iluminacion,
    )
    periodo = 1 / fps
    seq = 0
    proximo = time.perf_counter()
    try:
        while True:
            cuadro = leer_cuadro(cap)
            cuadro = cv2.flip(cuadro, 1)  # espejo: MediaPipe asume cámara frontal

            vector, res_manos, res_postura = extractor.procesar(cuadro)

            # Limitar la tasa de envío a --fps con un horario fijo (proximo += periodo).
            # Antes se hacía proximo = ahora + periodo: como cada cuadro de la cámara llega
            # un pelo antes de los 33.3 ms, se descartaba uno de cada dos y se enviaban 15
            # cuadros/s en vez de 30. perf_counter porque monotonic() en Windows salta ~15.6 ms.
            ahora = time.perf_counter()
            if ahora >= proximo - periodo / 4:  # tolera cuadros que llegan un poco antes
                emisor.encolar(armar_mensaje(seq, vector))
                seq += 1
                proximo = max(proximo + periodo, ahora - periodo / 4)

            # Se dibuja en todos los cuadros o en ninguno: dibujar uno sí y otro no hace
            # que los puntos parpadeen, porque cada cuadro se muestra en la ventana.
            if not sin_dibujar:
                dibujar(cuadro, res_manos, res_postura)
            estado = "CONECTADO" if emisor.conectado else "SIN CONEXION"
            rtt = f"{emisor.rtt_ms:.0f} ms" if emisor.rtt_ms is not None else "-"
            manos = len(res_manos.hand_landmarks)
            cv2.putText(cuadro, f"{estado} | seq {seq} | RTT {rtt} | manos {manos}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 200, 0) if emisor.conectado else (0, 0, 255), 2)
            ahora = time.perf_counter()
            alto = cuadro.shape[0]
            subtitulo = texto_subtitulo(emisor, ahora)
            inicio_franja = dibujar_subtitulo(cuadro, *subtitulo) if subtitulo else alto
            oyente = texto_oyente(emisor, ahora)
            if oyente:
                # Encima de la oración propia, en amarillo, para no confundirlas.
                dibujar_subtitulo(cuadro, "Oyente", oyente, AMARILLO, abajo=alto - inicio_franja)
            cv2.imshow("Captura - interprete de senas", cuadro)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        extractor.cerrar()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Cliente de captura del intérprete")
    parser.add_argument("--servidor", required=True, help="IP del servidor, p. ej. 192.168.1.10")
    parser.add_argument("--puerto", type=int, default=8000)
    parser.add_argument("--fps", type=float, default=30, help="Cuadros por segundo a enviar")
    parser.add_argument("--camara", type=int, default=0, help="Índice de la cámara")
    parser.add_argument("--nombre", default="Estación A")
    parser.add_argument("--sin-dibujar", action="store_true",
                        help="No dibujar los landmarks sobre la imagen")
    parser.add_argument("--normalizar-iluminacion", action="store_true",
                        help="Mejorar contraste local antes de detectar manos y postura")
    parser.add_argument("--simular", action="store_true", help="No usar cámara: datos aleatorios")
    parser.add_argument("--duracion", type=float, help="Segundos de envío en modo simulado")
    args = parser.parse_args()

    emisor = Emisor(f"ws://{args.servidor}:{args.puerto}/ws", args.nombre)
    emisor.start()
    try:
        if args.simular:
            bucle_simulado(emisor, args.fps, args.duracion)
        else:
            bucle_camara(
                emisor, args.fps, args.camara, args.sin_dibujar,
                args.normalizar_iluminacion,
            )
    finally:
        emisor.detener()
        emisor.join(timeout=3)


if __name__ == "__main__":
    main()
