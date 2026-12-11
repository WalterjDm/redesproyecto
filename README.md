# Intérprete bidireccional de señas en red local

Proyecto de Fundamentos de Redes (TEL102), UNITEC Q4 2026. La propuesta completa
está en [`interprete_redes.md`](interprete_redes.md).

Arquitectura cliente–servidor en una LAN: la laptop de captura extrae los puntos
clave del cuerpo y las manos con MediaPipe y los envía por **WebSocket sobre TCP**
a un servidor de inferencia en otra laptop. La imagen nunca sale de la laptop de
captura; solo viajan 258 números por cuadro.

> **Para instalar todo desde cero y presentar la demo, seguir
> [`GUIA_DEMO.md`](GUIA_DEMO.md).** Este README es la referencia de los programas.
>
> El procedimiento detallado para modificar el dataset y reentrenar está en
> [`CAMBIOS_Y_DATASET.md`](CAMBIOS_Y_DATASET.md).

## Archivos

| Archivo | Qué hace |
|---|---|
| `extractor.py` | Detecta postura y manos con MediaPipe y arma el vector de 258 valores (postura 132, mano izquierda 63, mano derecha 63). |
| `captura.py` | Cliente de captura: cámara → puntos clave → servidor. Reconecta solo si se cae la red. Muestra como subtítulo la seña y la oración que manda el servidor y, en amarillo con la etiqueta «Oyente», lo que dijo en voz alta la persona oyente. Tiene modo `--simular` (sin cámara). |
| `oraciones.py` | Reglas que convierten la secuencia de señas en una oración (`HOLA + QUERER + AYUDAR` → "Hola, quiero ayudarte.") y detectan el fin de la oración (manos abajo ~1 s). |
| `servidor.py` | Servidor HTTP + WebSocket (FastAPI). Mide tráfico y reconoce ventanas de 30 cuadros con el modelo LSTM, que carga al arrancar. Sin TensorFlow o sin `modelos/` sigue funcionando sin reconocimiento; `--sin-modelo` lo omite a propósito. Transcribe la voz del oyente con Whisper (`faster-whisper`, CPU) y, con `--https`, sirve también por HTTPS con un certificado autofirmado. |
| `oyente.html` | Página del oyente para el celular (`http://<IP>:8000/oyente`): muestra la oración en grande, las señas de la oración en curso y las anteriores, y lee la oración en voz alta con la voz del navegador. Por HTTPS (`https://<IP>:8443/oyente`) tiene además el botón **Tocar para hablar**, que graba la voz y la manda al servidor. |
| `grabar_dataset.py` | Graba señas durante una duración configurable y las remuestrea a 30 cuadros en `dataset/<SEÑA>/NNN.npy` para entrenar el modelo. |
| `importar_videos.py` | Convierte videos externos, una seña por video, a secuencias de landmarks para el dataset. |
| `entrenar.py` | Entrena el clasificador LSTM: valida con sesiones que el modelo no vio, agrega copias en espejo (la seña con la otra mano) y copias variadas de cada seña (`--aumento`) e informa la precisión por seña. Guarda modelo, etiquetas y normalización. |
| `caracteristicas.py` | Pasa los puntos de coordenadas de la imagen a valores relativos al cuerpo (hombros y muñecas), para que la seña se reconozca igual en cualquier parte del encuadre. Lo usan `entrenar.py` y `reconocimiento.py`. |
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

Con el modelo entrenado, el servidor imprime cada seña aceptada y, cuando el usuario
baja las manos ~1 s, la oración armada:

```text
Seña detectada: HOLA | confianza: 97.7%
Seña detectada: QUERER | confianza: 85.8%
Seña detectada: AYUDAR | confianza: 92.0%
Oración: Hola, quiero ayudarte.  (HOLA + QUERER + AYUDAR)
```

Las dos cosas se envían a **todos los clientes conectados**. La ventana de la cámara las
muestra como subtítulo abajo de la imagen y `captura.py` también las imprime en su consola.

**Página del oyente:** abrir `http://127.0.0.1:8000/oyente` en el navegador y tocar
**Activar voz**. Cada seña aparece abajo mientras se arma la oración; cuando la oración
se cierra, sale en grande y el navegador la lee en voz alta. Por la red solo viaja el
texto: la voz la genera el propio navegador (Web Speech API). Si se cae la conexión,
la página reintenta cada 2 s.

El modo `--simular` solo prueba la comunicación: genera vectores aleatorios y,
por tanto, no debe producir una seña reconocida.

## Voz del oyente a texto (Whisper) y HTTPS

La otra dirección de la comunicación: la persona oyente habla en su celular y lo que
dice aparece como subtítulo en la ventana de la cámara de la persona sorda.

1. En la página del oyente, **Tocar para hablar**, hablar y volver a tocar. El navegador
   graba con `MediaRecorder` (webm/opus en Android, mp4/aac en iPhone; máximo 30 s).
2. La página manda el audio en un **POST a `/voz`**. Se eligió un POST y no el
   WebSocket porque la respuesta del mismo pedido le devuelve el texto al celular, y el
   bucle del WebSocket, que recibe 30 cuadros/s de la cámara, no cambia.
3. El servidor lo transcribe con **faster-whisper** (modelo `base`, CPU, int8, español),
   cargado una sola vez al arrancar, y manda el texto **solo a los clientes con rol
   `sordo`**: `{"tipo": "voz", "texto": "..."}`. En consola registra la latencia:
   ```text
   Voz desde 192.168.0.7:51234: «Buenos días. En que le puedo ayudar?» | audio 6.6 s, 51 KiB (audio/webm;codecs=opus) | transcripción 0.58 s | enviada a 1 cámara(s)
   ```
4. `captura.py` lo muestra encima de su propio subtítulo, en amarillo y con la etiqueta
   **Oyente**, durante 8 segundos.

**HTTPS.** El navegador del celular solo da el micrófono a una página en un *contexto
seguro*: HTTPS, o `localhost` en la misma máquina. Por eso:

```bash
python servidor.py --https
```

Además del HTTP de siempre en el puerto 8000 (por donde siguen entrando `captura.py`
con `ws://` y la página de estado), escucha **HTTPS en el puerto 8443**. La primera vez
crea un certificado autofirmado en `certificado/` (no se sube al repositorio) con las IP
del equipo en el SAN; si otro día la laptop tiene otra IP, lo vuelve a crear. En el
celular hay que abrir `https://<IP>:8443/oyente` y **aceptar la advertencia del
certificado una vez** (Chrome: *Configuración avanzada → Acceder a <IP> (sitio no
seguro)*; Safari: *Mostrar detalles → visitar este sitio web*), y después permitir el
micrófono. Por HTTP la página sigue funcionando para ver y escuchar las oraciones, pero
el botón del micrófono queda desactivado con un aviso.

**Primera vez, con internet:** faster-whisper descarga el modelo (`base`, ~145 MB) a la
caché de Hugging Face del usuario. Después funciona sin internet. Para dejarlo descargado
basta con arrancar `servidor.py` una vez con internet.

Si falta `faster-whisper` o el modelo, el servidor avisa y sigue funcionando sin la
voz, igual que sin TensorFlow; si falta `cryptography`, sigue solo por HTTP.

| Opción de `servidor.py` | Por defecto | Para qué |
|---|---|---|
| `--puerto` | 8000 | Puerto HTTP y `ws://` |
| `--https` | no | Servir además por HTTPS (certificado autofirmado) |
| `--puerto-https` | 8443 | Puerto HTTPS y `wss://` |
| `--modelo-voz` | base | Modelo de Whisper: `base` (rápido) o `small` (más preciso, más lento) |
| `--sin-voz` | — | No cargar Whisper |
| `--sin-modelo` | — | No cargar TensorFlow |

## Optimización conservadora de la cámara

Para reducir trabado sin cambiar el modelo:

- OpenCV usa un buffer de un cuadro en Linux.
- MediaPipe procesa la cámara en vivo a 480 px de ancho.
- La imagen visible y el envío mantienen su resolución normal.
- El modelo sigue recibiendo los mismos vectores de 258 valores.
- No se agregaron controles interactivos ni cambios al formato de las ventanas.

## Prueba en la red local (dos laptops)

Topología de la demo (punto de acceso del celular, las dos laptops y el celular del
oyente), con IP, puerto y flujos: [`diagrama/Topologia demo LESHO.png`](diagrama/Topologia%20demo%20LESHO.png).
El archivo de Packet Tracer está en la misma carpeta.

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
7. En el **celular del oyente**, conectado a la misma red, abrir
   `http://192.168.1.10:8000/oyente` y tocar **Activar voz**. El servidor imprime esta
   dirección al arrancar.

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
| `--sin-dibujar` | no | Oculta los landmarks para reducir carga visual |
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

Con `--https`, la conexión del celular va cifrada por el puerto 8443:

```
tcp.port == 8443
```

- El *handshake* TCP y después el de **TLS**: `Client Hello` (el celular propone
  versiones y cifrados) y `Server Hello` (el servidor elige TLS 1.3). En TLS 1.3 el
  certificado ya viaja cifrado.
- Después solo **`Application Data`**: el GET de la página, el WebSocket (`wss://`) y
  el POST con el audio están ahí dentro, pero no se pueden leer. Comparar con el
  puerto 8000, donde el JSON se ve en claro.
- El POST de la voz se nota como una ráfaga de unos 50–100 KB del celular al servidor.

## Grabar el dataset

También se pueden importar videos que contengan una sola seña. El importador no
modifica los videos originales y convierte cada ventana de 30 cuadros a los 258
landmarks usados por el proyecto:

```bash
python importar_videos.py --origen /home/walter/LESHO --salida dataset
python revisar_dataset.py
```

Para entrenar el modelo:

```bash
python entrenar.py --epochs 40 --salida modelos
```

Si dos señas son demasiado parecidas, se puede excluir una sin borrar su carpeta.
Por ejemplo, para la demo se excluye `SALUDO` y se conserva `HOLA`:

```bash
python entrenar.py --epochs 40 --salida modelos --excluir SALUDO
```

La validación usa sesiones completas que el modelo no ve al entrenar, así que su
precisión se acerca más a la de una grabación nueva. Al final, `entrenar.py` lista la
precisión de cada seña y marca las que necesitan más grabaciones.

Por defecto usa ventanas separadas por 15 cuadros, guarda como máximo seis por
video y descarta ventanas donde las manos no aparecen en al menos 70% de los
cuadros. No se deben importar videos de diálogos u oraciones completas en esta etapa:
el modelo actual aprende señas aisladas. Revisa las etiquetas generadas antes de
entrenar y conserva algunos videos completos para validación, sin mezclar ventanas
del mismo video entre entrenamiento y validación.

Para comenzar con un vocabulario controlado, se puede usar `--solo`:

```bash
python importar_videos.py --origen /home/walter/LESHO --salida dataset \
  --solo HOLA AYUDAR QUERER ENFERMO CAMINAR
```

Para importar videos de ZIPs de WhatsApp, el nombre de la carpeta contenedora
se usa como etiqueta. `--solo` es obligatorio con `--incluir-zips` para evitar
importar por accidente archivos de frases completas:

```bash
python importar_videos.py --origen /home/walter/LESHO --salida dataset \
  --incluir-zips \
  --solo ADIOS BIEN BUENAS_TARDES BUENO ENTENDER GRACIAS NECESITAR NO PODER POR_FAVOR SI YO
```

Los ZIPs grandes de colecciones completas no se leen salvo que su carpeta coincida
con una etiqueta incluida en `--solo`.

Para las nuevas señas aisladas compartidas en `/home/walter/LESHO/nuevo`:

```bash
python importar_videos.py --origen /home/walter/LESHO/nuevo --salida dataset \
  --incluir-zips --solo AGUA BEBER CASA COMER DONDE IR PREGUNTA QUE TENER
python revisar_dataset.py
python entrenar.py --epochs 40 --salida modelos
```

`PREGUNTA` se interpreta como una marca que convierte la traducción en una pregunta;
no se muestra como palabra. Las palabras de una frase se separan con espacios,
pero las traducciones completas requieren acordar el orden de señas de LESHO con
una persona competente; no se infiere automáticamente desde el orden del español.
Ya se confirmaron dos reglas: `YO + BIEN` → "Estoy bien" (sin agregar una seña
ESTAR) y `TU + TENER + AGUA + PREGUNTA` → "¿Tienes agua?". `TU` aún no forma parte
del modelo; habrá que grabar esa seña e incorporarla al dataset antes de poder
reconocer esta última frase desde la cámara.

La detección de manos y postura puede probarse con mejora de contraste local, apagada
por defecto y aplicada solo al cuadro usado por MediaPipe:

```bash
python captura.py --servidor 127.0.0.1 --normalizar-iluminacion
```

Para volver al procesamiento normal, ejecuta `captura.py` sin esa opción. Al grabar
o importar datos también se puede activar `--normalizar-iluminacion`; conviene usar
la misma configuración durante las pruebas y grabaciones que se comparen.

```bash
python grabar_dataset.py --sena HOLA
python grabar_dataset.py --sena GRACIAS --secuencias 30 --pausa 2
python grabar_dataset.py --sena BUENOS_DIAS --secuencias 24 --pausa 4 --duracion 2
```

Cada archivo se guarda con 30 cuadros y forma `(30, 258)`. Por defecto la captura
dura aproximadamente un segundo; para una seña más lenta usa `--duracion 2` o
`--duracion 3`. El programa remuestrea la captura larga a 30 cuadros, por lo que
no es necesario cambiar la arquitectura de la red. Antes de cada una hay una
cuenta regresiva. Los archivos se guardan en `dataset/<SEÑA>/000.npy`, `001.npy`,
… y la numeración continúa donde quedó.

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

El servidor envía a todos los clientes cada seña reconocida y cada oración:

```json
{"tipo": "traduccion", "sena": "HOLA", "confianza": 0.977}
{"tipo": "oracion", "texto": "Hola, quiero ayudarte.", "senas": ["HOLA", "QUERER", "AYUDAR"]}
```

Y solo a los clientes con rol `sordo`, lo que dijo el oyente (llega por `POST /voz`;
la respuesta al celular es `{"texto": "...", "segundos": 0.58, "camaras": 1}`):

```json
{"tipo": "voz", "texto": "Buenos días. ¿En qué le puedo ayudar?"}
```

Reglas de las oraciones (`oraciones.py`): saludos como `HOLA`, `BUENOS_DIAS` y
`BUENAS_TARDES`; `ADIOS` → "Adiós"; `YO` + `PODER` + verbo → "Yo puedo caminar";
`YO` + `NECESITAR` + `AYUDAR` → "Yo necesito ayuda"; `NO` + `ENTENDER` → "No entiendo";
`SI` + `ENTENDER` → "Sí, entiendo"; `QUERER` + `AYUDAR` → "quiero ayudarte";
`YO` + `PODER` + `AYUDAR` → "Yo puedo ayudar"; `AYUDAR` sola → "necesito ayuda";
`QUERER`, `NECESITAR` y `PODER` se conjugan aunque el modelo pierda `YO`
(`NECESITAR` + `AYUDAR` → "Necesito ayuda"), y `NO` delante del verbo lo niega
(`YO` + `NO` + `PODER` + `CAMINAR` → "Yo no puedo caminar"); `YO` + `BIEN` → "Estoy bien";
los verbos llevan el sujeto conjugado (`YO` + `IR` + `CASA` → "Yo voy a casa",
`YO` + `TENER` + `AGUA` → "Yo tengo agua"); `DONDE` + `CASA` → "dónde está la casa";
`PREGUNTA` vuelve pregunta la oración sin tocar el saludo del principio
(`HOLA` + `DONDE` + `CASA` + `PREGUNTA` → "Hola, ¿dónde está la casa?"); `TU` usa la
segunda persona (`TU` + `TENER` + `AGUA` + `PREGUNTA` → "¿Tienes agua?",
`TU` + `PODER` + `AYUDAR` + `PREGUNTA` → "¿Me puedes ayudar?"), aunque `TU` todavía no
es una seña del modelo; `ENFERMO_ENFERMA` → "me siento mal" (la seña no indica el
género). Las repeticiones seguidas se cuentan una vez.
