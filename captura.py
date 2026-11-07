"""Cliente de captura — estación del usuario sordo (Avance #1).

Abre la cámara, extrae los puntos clave de cada cuadro con MediaPipe y los envía
al servidor por WebSocket (sobre TCP). La imagen nunca sale de esta computadora:
solo viajan los 258 números de cada cuadro.

El envío corre en un hilo aparte para que la cámara no se congele si la red se
pone lenta. Si se pierde la conexión, el hilo reintenta cada 2 segundos.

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
                    self.conectado = True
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
            ws.send(json.dumps(mensaje, separators=(",", ":")))
            if mensaje["seq"] % ACK_CADA == 0:
                # El servidor responde un ack a este cuadro: se espera aquí mismo para
                # que el RTT no incluya el tiempo hasta el siguiente cuadro (~33 ms).
                # perf_counter: en Windows time.monotonic() solo avanza cada ~15.6 ms.
                inicio = time.perf_counter()
                limite = inicio + 1.0
                while time.perf_counter() < limite:
                    try:
                        respuesta = json.loads(ws.recv(timeout=limite - time.perf_counter()))
                    except TimeoutError:
                        break
                    if respuesta.get("tipo") == "ack" and respuesta.get("seq") == mensaje["seq"]:
                        self.rtt_ms = (time.perf_counter() - inicio) * 1000
                        break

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


def bucle_camara(emisor: Emisor, fps: float, indice: int) -> None:
    # extractor va antes que cv2: define la variable que acelera la cámara en Windows.
    from extractor import Extractor, abrir_camara, dibujar, leer_cuadro

    import cv2

    cap = abrir_camara(indice)

    extractor = Extractor()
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

            dibujar(cuadro, res_manos, res_postura)
            estado = "CONECTADO" if emisor.conectado else "SIN CONEXION"
            rtt = f"{emisor.rtt_ms:.0f} ms" if emisor.rtt_ms is not None else "-"
            manos = len(res_manos.hand_landmarks)
            cv2.putText(cuadro, f"{estado} | seq {seq} | RTT {rtt} | manos {manos}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 200, 0) if emisor.conectado else (0, 0, 255), 2)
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
    parser.add_argument("--simular", action="store_true", help="No usar cámara: datos aleatorios")
    parser.add_argument("--duracion", type=float, help="Segundos de envío en modo simulado")
    args = parser.parse_args()

    emisor = Emisor(f"ws://{args.servidor}:{args.puerto}/ws", args.nombre)
    emisor.start()
    try:
        if args.simular:
            bucle_simulado(emisor, args.fps, args.duracion)
        else:
            bucle_camara(emisor, args.fps, args.camara)
    finally:
        emisor.detener()
        emisor.join(timeout=3)


if __name__ == "__main__":
    main()
