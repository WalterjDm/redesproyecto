"""Servidor de inferencia — reconocimiento de señas por WebSocket.

Escucha HTTP y WebSocket en el mismo puerto TCP. Recibe puntos clave, mide la comunicación y clasifica ventanas de 30 cuadros
con el modelo guardado en modelos/.

Cada seña reconocida se envía a todos los clientes conectados:
    {"tipo": "traduccion", "sena": "HOLA", "confianza": 0.97}
y cuando el usuario baja las manos (~1 s) se arma la oración con oraciones.py:
    {"tipo": "oracion", "texto": "Hola, quiero ayuda.", "senas": ["HOLA", "QUERER", "AYUDAR"]}

Por cada cliente lleva:
  - cuadros recibidos y cuadros por segundo,
  - bytes recibidos y tasa en kbps (solo la carga útil JSON, sin cabeceras),
  - cuadros perdidos o desordenados según el número de secuencia `seq`.

Cada 30 cuadros responde un "ack" con el `seq` y la marca `t` del cliente, para que
el cliente calcule el tiempo de ida y vuelta (RTT) con su propio reloj. Así no hace
falta que los relojes de las dos laptops estén sincronizados.

Uso:
    python servidor.py                 # escucha en 0.0.0.0:8000
    python servidor.py --puerto 9000
    python servidor.py --sin-modelo    # solo la parte de red, sin TensorFlow

El modelo se carga al arrancar, antes de aceptar conexiones (en frío tarda ~30 s).
Si falta TensorFlow o la carpeta modelos/, el servidor avisa y sigue funcionando
sin reconocimiento: la comunicación y las métricas de red no dependen del modelo.

Página de estado:  http://<IP-del-servidor>:8000/
Página del oyente: http://<IP-del-servidor>:8000/oyente  (para el celular: muestra
las señas y la oración, y la lee en voz alta con la voz del navegador)
"""

import argparse
import asyncio
import html
import json
import socket
import time
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from oraciones import Acumulador
from reconocimiento import Reconocedor, VentanaSena

ACK_CADA = 30          # cuadros entre cada ack
INTERVALO_REPORTE = 2  # segundos entre cada línea de estadísticas en consola

app = FastAPI(title="Intérprete de señas — servidor")
clientes: dict[str, dict] = {}
reconocedor: Reconocedor | None = None
estado_modelo = "desactivado"  # texto para la consola y la página de estado

CARPETA_MODELOS = Path(__file__).resolve().parent / "modelos"
PAGINA_OYENTE = Path(__file__).resolve().parent / "oyente.html"


def cargar_reconocedor(desactivado: bool) -> None:
    """Carga el modelo una sola vez, ANTES de aceptar conexiones.

    Antes se cargaba al registrarse el primer cliente: eso congelaba el servidor
    (26.6 s en frío) y el cliente se rendía esperando la bienvenida, que tiene un
    límite de 5 s. Si la carga falla, el servidor sigue sin reconocimiento en vez de
    rechazar a todos los clientes.
    """
    global reconocedor, estado_modelo
    if desactivado:
        estado_modelo = "desactivado (--sin-modelo)"
        print("Reconocimiento de señas: desactivado (--sin-modelo).")
        return
    print("Cargando el modelo de señas (la primera vez puede tardar ~30 s)...", flush=True)
    inicio = time.perf_counter()
    try:
        reconocedor = Reconocedor(CARPETA_MODELOS)
    except Exception as error:  # TensorFlow ausente, archivos faltantes o incompatibles
        reconocedor = None
        estado_modelo = f"no disponible: {error}"
        print(f"AVISO: reconocimiento de señas no disponible.\n  {error}\n"
              "  El servidor sigue funcionando: recibe y mide los cuadros, pero no reconoce señas.")
        return
    estado_modelo = f"activo ({len(reconocedor.etiquetas)} señas: {', '.join(reconocedor.etiquetas)})"
    print(f"Modelo cargado en {time.perf_counter() - inicio:.1f} s — "
          f"{len(reconocedor.etiquetas)} señas: {', '.join(reconocedor.etiquetas)}")


def ip_salida() -> str | None:
    """IP de la interfaz por la que el equipo sale a internet (ruta por defecto)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # No envía nada: solo pide al sistema qué interfaz usaría para esa ruta.
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return None  # sin ruta a internet (p. ej. solo cable directo entre dos PC)
    finally:
        s.close()


def ips_locales() -> list[str]:
    """Todas las IPv4 del equipo. Hace falta listarlas todas: con un cable directo entre
    dos PC o con el punto de acceso de un celular, la IP útil puede no ser la que sale
    a internet."""
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        infos = []
    ips = sorted({info[4][0] for info in infos} - {"127.0.0.1"})
    salida = ip_salida()
    if salida and salida not in ips:
        ips.append(salida)
    return ips


def describir_ip(ip: str, salida: str | None) -> str:
    notas = []
    if ip == salida:
        notas.append("sale a internet")
    if ip.startswith("192.168.56."):
        notas.append("probablemente VirtualBox: no sirve para otra PC")
    elif ip.startswith("169.254."):
        notas.append("autoasignada: el adaptador no recibió IP (¿falta IP fija o DHCP?)")
    elif ip.startswith("192.168.137."):
        notas.append("zona Wi-Fi de Windows")
    return f"  {ip}" + (f"   ({'; '.join(notas)})" if notas else "")


def nuevas_estadisticas(rol: str, nombre: str, origen: str) -> dict:
    ahora = time.monotonic()
    return {
        "rol": rol,
        "nombre": nombre,
        "origen": origen,
        "conectado_desde": time.strftime("%H:%M:%S"),
        "cuadros": 0,
        "bytes": 0,
        "perdidos": 0,
        "desordenados": 0,
        "ultimo_seq": None,
        "ventana_inicio": ahora,
        "ventana_cuadros": 0,
        "ventana_bytes": 0,
        "fps": 0.0,
        "kbps": 0.0,
        "ventana": None,
    }


def registrar_cuadro(est: dict, seq: int, tam: int) -> None:
    est["cuadros"] += 1
    est["bytes"] += tam
    est["ventana_cuadros"] += 1
    est["ventana_bytes"] += tam

    anterior = est["ultimo_seq"]
    if anterior is not None:
        if seq > anterior + 1:
            est["perdidos"] += seq - anterior - 1
        elif seq <= anterior:
            est["desordenados"] += 1
    est["ultimo_seq"] = seq if anterior is None else max(seq, anterior)

    transcurrido = time.monotonic() - est["ventana_inicio"]
    if transcurrido >= INTERVALO_REPORTE:
        est["fps"] = est["ventana_cuadros"] / transcurrido
        est["kbps"] = est["ventana_bytes"] * 8 / transcurrido / 1000
        print(
            f"[{est['nombre']} {est['origen']}] {est['fps']:5.1f} cuadros/s | "
            f"{est['kbps']:7.1f} kbps | total {est['cuadros']} cuadros, "
            f"{est['bytes'] / 1024:.0f} KiB | perdidos {est['perdidos']} | "
            f"desordenados {est['desordenados']}"
        )
        est["ventana_inicio"] = time.monotonic()
        est["ventana_cuadros"] = 0
        est["ventana_bytes"] = 0


async def enviar(est: dict, mensaje: dict) -> None:
    """Envía un mensaje JSON a un cliente. El candado evita que dos envíos al mismo
    cliente se mezclen: el ack lo manda su propia conexión, pero las traducciones
    pueden salir de la conexión de otro cliente."""
    async with est["envio_lock"]:
        await est["ws"].send_text(json.dumps(mensaje, ensure_ascii=False))


async def difundir(mensaje: dict) -> None:
    """Envía el mensaje a todos los clientes conectados (captura y, después, oyente).
    Si un cliente se desconectó a medias, se lo salta: su propia conexión lo limpia."""
    for est in list(clientes.values()):
        try:
            await enviar(est, mensaje)
        except Exception as error:  # cliente que se fue mientras se le enviaba
            print(f"No se pudo enviar a {est['nombre']}: {error}")


@app.websocket("/ws")
async def conexion(ws: WebSocket):
    await ws.accept()
    origen = f"{ws.client.host}:{ws.client.port}"
    clave = origen
    print(f"Conexión WebSocket abierta desde {origen}")

    try:
        # El primer mensaje debe ser el registro del cliente.
        registro = json.loads(await ws.receive_text())
        if registro.get("tipo") != "registro":
            await ws.close(code=1002, reason="Se esperaba un mensaje de registro")
            return
        est = nuevas_estadisticas(
            registro.get("rol", "?"), registro.get("nombre", "sin nombre"), origen
        )
        # El modelo ya está cargado desde el arranque; si no hay modelo, solo se mide la red.
        est["ventana"] = VentanaSena(reconocedor) if reconocedor is not None else None
        est["inferencia_lock"] = asyncio.Lock()
        est["ws"] = ws
        est["envio_lock"] = asyncio.Lock()
        est["acumulador"] = Acumulador()
        clientes[clave] = est
        print(f"Registrado: {est['nombre']} (rol {est['rol']}) desde {origen}")
        await enviar(est, {"tipo": "bienvenida", "servidor": socket.gethostname()})

        while True:
            texto = await ws.receive_text()
            mensaje = json.loads(texto)
            if mensaje.get("tipo") != "landmarks":
                continue
            seq = int(mensaje["seq"])
            registrar_cuadro(est, seq, len(texto.encode("utf-8")))
            if est["ventana"] is not None:
                vector = np.asarray(
                    mensaje["pose"] + mensaje["mano_izq"] + mensaje["mano_der"],
                    dtype=np.float32,
                )
                # TensorFlow bloquea mientras predice; fuera del event loop evita que
                # la inferencia reduzca la recepción de cuadros del WebSocket.
                async with est["inferencia_lock"]:
                    resultado = await asyncio.to_thread(est["ventana"].agregar, vector)
                ahora = time.monotonic()
                if resultado is not None:
                    sena, confianza = resultado
                    print(f"Seña detectada: {sena} | confianza: {confianza:.1%}")
                    est["acumulador"].agregar_sena(sena, ahora)
                    await difundir({"tipo": "traduccion", "sena": sena,
                                    "confianza": round(confianza, 3)})
                # Las columnas 132 en adelante son las dos manos: todo en cero = no se ven.
                cierre = est["acumulador"].actualizar(bool(vector[132:].any()), ahora)
                if cierre is not None:
                    oracion, senas = cierre
                    print(f"Oración: {oracion}  ({' + '.join(senas)})")
                    await difundir({"tipo": "oracion", "texto": oracion, "senas": senas})
            if seq % ACK_CADA == 0:
                await enviar(est, {"tipo": "ack", "seq": seq, "t": mensaje["t"]})
    except WebSocketDisconnect:
        pass
    except (json.JSONDecodeError, KeyError, ValueError, RuntimeError) as error:
        print(f"Mensaje inválido desde {origen}: {error}")
        await ws.close(code=1003, reason="Mensaje inválido")
    finally:
        est = clientes.pop(clave, None)
        if est:
            print(
                f"Desconectado {est['nombre']} ({origen}): {est['cuadros']} cuadros, "
                f"{est['bytes'] / 1024:.0f} KiB, perdidos {est['perdidos']}"
            )


@app.get("/estado")
async def estado():
    publicos = ("rol", "nombre", "origen", "conectado_desde", "cuadros", "bytes",
                "perdidos", "desordenados", "fps", "kbps")
    return JSONResponse([{k: c[k] for k in publicos} for c in clientes.values()])


PAGINA = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Servidor del intérprete</title>
<style>
 body{font-family:system-ui,sans-serif;margin:16px;background:#f6f7f9;color:#1d2330}
 table{border-collapse:collapse;width:100%;background:#fff}
 th,td{border:1px solid #d5d9e0;padding:6px 8px;text-align:right}
 th:first-child,td:first-child{text-align:left}
 .vacio{color:#6b7280}
</style></head><body>
<h1>Servidor del intérprete de señas</h1>
<p><strong>Reconocimiento:</strong> __ESTADO_MODELO__</p>
<p><a href="/oyente">Página del oyente</a> — abrirla en el celular para ver y escuchar las oraciones.</p>
<p>Clientes conectados (se actualiza cada segundo):</p>
<table><thead><tr><th>Cliente</th><th>Origen</th><th>Cuadros</th><th>Cuadros/s</th>
<th>kbps</th><th>Perdidos</th></tr></thead><tbody id="filas"></tbody></table>
<script>
async function refrescar(){
  try{
    const datos = await (await fetch('/estado')).json();
    const filas = document.getElementById('filas');
    filas.innerHTML = datos.length ? datos.map(c =>
      `<tr><td>${c.nombre} (${c.rol})</td><td>${c.origen}</td><td>${c.cuadros}</td>
       <td>${c.fps.toFixed(1)}</td><td>${c.kbps.toFixed(1)}</td><td>${c.perdidos}</td></tr>`
    ).join('') : '<tr><td class="vacio" colspan="6">Ningún cliente conectado</td></tr>';
  }catch(e){}
}
refrescar(); setInterval(refrescar, 1000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
async def inicio():
    return PAGINA.replace("__ESTADO_MODELO__", html.escape(estado_modelo))


@app.get("/oyente", response_class=HTMLResponse)
async def oyente():
    """Página para el celular del oyente. Se lee en cada pedido: si se edita
    oyente.html, basta con recargar la página, sin reiniciar el servidor."""
    try:
        return PAGINA_OYENTE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return HTMLResponse("<h1>Falta oyente.html junto a servidor.py</h1>", status_code=404)


def main():
    parser = argparse.ArgumentParser(description="Servidor del intérprete de señas")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Interfaz donde escuchar (0.0.0.0 = todas)")
    parser.add_argument("--puerto", type=int, default=8000)
    parser.add_argument("--sin-modelo", action="store_true",
                        help="No cargar TensorFlow: solo comunicación y métricas de red")
    args = parser.parse_args()

    cargar_reconocedor(args.sin_modelo)
    print(f"Servidor escuchando en {args.host}:{args.puerto} (TCP)")
    salida = ip_salida()
    ips = ips_locales()
    if ips:
        print("IPv4 de este equipo (usar la de la red donde está la otra PC):")
        for ip in ips:
            print(describir_ip(ip, salida))
        sugerida = salida or ips[0]
        print(f"Cliente:  python captura.py --servidor {sugerida} --puerto {args.puerto}")
        print(f"Estado:   http://{sugerida}:{args.puerto}/")
        print(f"Oyente:   http://{sugerida}:{args.puerto}/oyente   (abrir en el celular)")
    else:
        print("No se encontró ninguna IPv4: revisa que el equipo esté conectado a una red.")
    uvicorn.run(app, host=args.host, port=args.puerto, log_level="warning")


if __name__ == "__main__":
    main()
