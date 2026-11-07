# Intérprete bidireccional de señas en red local

Proyecto de Fundamentos de Redes (TEL102), UNITEC Q4 2026. La propuesta completa
está en [`interprete_redes.md`](interprete_redes.md).

Arquitectura cliente–servidor en una LAN: la laptop de captura extrae los puntos
clave del cuerpo y las manos con MediaPipe y los envía por **WebSocket sobre TCP**
a un servidor de inferencia en otra laptop. La imagen nunca sale de la laptop de
captura; solo viajan 258 números por cuadro.

> **Para instalar todo desde cero y presentar la demo, seguir
> [`GUIA_DEMO.md`](GUIA_DEMO.md).** Este README es la referencia de los programas.

## Archivos

| Archivo | Qué hace |
|---|---|
| `extractor.py` | Detecta postura y manos con MediaPipe y arma el vector de 258 valores (postura 132, mano izquierda 63, mano derecha 63). |
| `captura.py` | Cliente de captura: cámara → puntos clave → servidor. Reconecta solo si se cae la red. Tiene modo `--simular` (sin cámara). |
| `servidor.py` | Servidor HTTP + WebSocket (FastAPI). Mide cuadros/s, kbps y cuadros perdidos; página de estado en `/`. |
| `grabar_dataset.py` | Graba secuencias de 30 cuadros por seña en `dataset/<SEÑA>/NNN.npy` para entrenar el modelo. |
| `revisar_dataset.py` | Cuenta las secuencias útiles por seña y señala las que conviene volver a grabar. |
| `hand_detection.py` | Primera prueba de detección de manos (solo dibuja; la reemplaza `captura.py`). |
| `hand_landmarker.task`, `pose_landmarker_lite.task` | Modelos de MediaPipe. Si faltan, se descargan solos la primera vez. |

## Instalación

El entorno `.venv` no se comparte entre computadoras: cada quien crea el suyo.
MediaPipe **no instala en Python 3.14**; usar 3.12 o 3.13.

### Windows

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

### CachyOS/Arch Linux

Primero instala `pip` y los entornos virtuales con el gestor del sistema (pide la
contraseña de tu usuario):

```bash
sudo pacman -S --needed python-pip python-virtualenv
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Si MediaPipe muestra `No matching distribution found` porque tu Python es 3.14,
instala y usa Python 3.13:

```bash
sudo pacman -S --needed python313
/usr/bin/python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

En CachyOS/Wayland el programa selecciona automáticamente el backend Qt `xcb` para
mostrar la ventana. Si tu sesión no tiene XWayland, instala `xorg-xwayland` o
ejecuta con `env QT_QPA_PLATFORM=xcb`. En `fish`, el entorno se activa con
`source .venv/bin/activate.fish`.

> En los comandos de abajo, `python` es el del entorno: `.venv\Scripts\python` en
> Windows o `.venv/bin/python` en Linux.

## Prueba en una sola computadora

```bash
python servidor.py
python captura.py --servidor 127.0.0.1            # con cámara
python captura.py --servidor 127.0.0.1 --simular  # sin cámara
```

En la ventana de la cámara, `Esc` cierra el programa.

## Prueba en la red local (dos laptops)

1. Poner las dos laptops en la misma red. Tres formas:
   - **Wi-Fi de una casa:** las dos al **mismo SSID**. Con `ipconfig`, los tres
     primeros números de la IP deben coincidir (p. ej. `192.168.0.x`).
   - **Punto de acceso del celular:** las dos laptops conectadas a la zona Wi-Fi
     del teléfono, que hace de router y DHCP. El tráfico entre ellas no gasta datos.
     Es la opción para la clase: la red Wi-Fi de UNITEC puede bloquear el tráfico
     entre equipos (aislamiento de clientes).
   - **Cable UTP directo entre las dos PC** (Auto-MDIX: sirve un cable directo
     T568B). Sin router no hay DHCP: poner IP fija en el adaptador Ethernet de cada
     una, p. ej. `192.168.10.1` y `192.168.10.2`, máscara `255.255.255.0`, sin
     puerta de enlace.
2. En la laptop **servidor**:
   ```bash
   python servidor.py
   ```
   Al arrancar lista **todas** las IPv4 del equipo, marca la que sale a internet y
   avisa si alguna es de VirtualBox (`192.168.56.x`) o autoasignada (`169.254.x.x`).
   Usar la IP de la red donde está la otra PC: con cable directo es la del adaptador
   Ethernet, no la del Wi-Fi.
3. **Firewall de Windows** (si el servidor es Windows): la primera vez aparece
   "¿Permitir acceso?" para Python. Hay que permitirlo en **redes privadas**, y la
   red Wi-Fi debe estar marcada como **privada** (Configuración → Red e Internet →
   propiedades de la red). Si la red está como pública, la conexión se bloquea.
4. Verificar conectividad desde la laptop de captura: `ping 192.168.1.10`.
5. En la laptop de **captura**:
   ```bash
   python captura.py --servidor 192.168.1.10
   ```
6. La página `http://192.168.1.10:8000/` (desde cualquier equipo de la red,
   incluso un celular) muestra los clientes conectados, cuadros/s y kbps.

### Si la cámara da problemas

- **"La cámara no entrega imágenes"**: otro programa la tiene abierta (Zoom, Teams, la
  app Cámara u otra ejecución de `captura.py` que quedó viva). Cerrarlo y volver a correr.
- **Tarda ~30 s en abrir (Windows)**: no debería pasar; `extractor.py` define
  `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0`, que solo funciona si `extractor` se
  importa **antes** que `cv2`. No cambiar ese orden de importación.
- **Varias cámaras**: probar `--camara 1`.

### Opciones de `captura.py`

| Opción | Por defecto | Para qué |
|---|---|---|
| `--servidor` | (obligatoria) | IP del servidor |
| `--puerto` | 8000 | Puerto TCP del servidor |
| `--fps` | 30 | Cuadros por segundo que se envían |
| `--camara` | 0 | Índice de la cámara si hay varias |
| `--simular` | — | Datos aleatorios del mismo tamaño, sin cámara |
| `--duracion` | — | Segundos de envío en modo simulado |

## Captura con Wireshark

En la laptop servidor, capturar en la interfaz Wi-Fi o Ethernet con el filtro:

```
tcp.port == 8000
```

Qué buscar:
- El *handshake* TCP (SYN, SYN-ACK, ACK) al conectar el cliente.
- La petición HTTP `GET /ws` con `Upgrade: websocket` y la respuesta
  `101 Switching Protocols`.
- Los mensajes WebSocket con el JSON de puntos clave (`websocket` como filtro).
- **Estadísticas → Conversaciones → TCP** para ver bytes y tasa de la conexión.

## Grabar el dataset

```bash
python grabar_dataset.py --sena HOLA
python grabar_dataset.py --sena GRACIAS --secuencias 30 --pausa 2
```

Cada secuencia son 30 cuadros (~1 s). Antes de cada una hay una cuenta regresiva.
Los archivos se guardan en `dataset/<SEÑA>/000.npy`, `001.npy`, … con forma
`(30, 258)`. Si se vuelve a correr la misma seña, sigue numerando donde quedó.

El nombre se normaliza (`baño` → `BANO`, `por favor` → `POR_FAVOR`) para que la carpeta
no tenga tildes, eñes ni espacios.

Para revisar lo grabado (cuántas secuencias útiles hay por seña y cuáles repetir):

```bash
python revisar_dataset.py
```

El procedimiento completo, con consejos y cómo compartir el dataset por Git, está en
[`GUIA_DEMO.md`](GUIA_DEMO.md), sección 9.

## Mensaje de red

El cliente envía un JSON por cuadro (sección 7.2 de la propuesta):

```json
{"tipo":"landmarks","seq":1532,"t":1762390000.512,
 "pose":[132 valores],"mano_izq":[63 valores],"mano_der":[63 valores]}
```

Medido en la prueba local: **≈1.9 kB por cuadro**, unos **445–465 kbps a 30
cuadros/s** (≈230 kbps a 15). Cada 30 cuadros el servidor responde un `ack` para
que el cliente mida el tiempo de ida y vuelta (RTT).
