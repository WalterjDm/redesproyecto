# Guía de instalación y demostración

Todo lo necesario para presentar la demo **partiendo de dos laptops sin nada instalado**.
Está escrita para Windows 10/11; al final hay notas para Linux.

> **Estado de la demo (3 dic 2026):** muestra la captura de puntos clave con la cámara,
> su envío por la red local cliente–servidor, el análisis del tráfico con Wireshark y el
> **reconocimiento de 30 señas** con el modelo LSTM (ADIOS, AGUA, AYUDAR, BEBER, BIEN,
> BUENAS_TARDES, BUENO, BUENOS_DIAS, CAMINAR, CASA, COMER, CORRER, DONDE, ENFERMO_ENFERMA,
> ENTENDER, GRACIAS, HABLAR, HOLA, IR, NECESITAR, NO, PODER, POR_FAVOR, PREGUNTA, QUE,
> QUERER, SALUDO, SI, TENER y YO), más la clase `SIN_SENA` para los movimientos que no son
> una seña. PREGUNTA no se lee: convierte la oración en pregunta. El servidor arma **oraciones** con esas señas
> y las envía a los clientes: se ven como **subtítulo en la ventana de la cámara** y en la
> **página del oyente** en el celular (`/oyente`), que lee la oración en voz alta. En la
> otra dirección, **la voz del oyente se convierte en subtítulos** (Whisper) en la ventana
> de la cámara: para eso la página se abre por HTTPS ([sección 6.1](#61-la-voz-del-oyente-https)). Cómo grabar el dataset de
> señas para el modelo está en la [sección 9](#9-grabar-el-dataset-de-señas).

---

## 0. Qué hace falta

| Equipo | Rol | Requisitos |
|---|---|---|
| **Laptop A** | Cliente de captura (usuario sordo) | Cámara web, Python 3.12 |
| **Laptop B** | Servidor + Wireshark | Python 3.12, Wireshark |
| **Celular** | Punto de acceso Wi-Fi (hace de router) y, opcional, ver la página de estado | Zona Wi-Fi activable |
| Cable UTP (opcional) | Variante sin router: cable directo entre A y B | Cable T568B, las dos laptops con puerto Ethernet |

**Tiempo estimado:** unos 40–60 minutos por laptop la primera vez, casi todo descargas.
Con TensorFlow, el entorno de Python ocupa **unos 1.9 GB** por laptop: revisar que haya
espacio en disco.

**Todo lo de las secciones 1 a 4 se hace con internet, en casa, antes del día de la
demo.** El día de la presentación no hace falta internet: solo la red local. Eso incluye
el modelo de voz de Whisper (~145 MB), que se descarga la primera vez que arranca
`servidor.py` (prueba 4.1).

---

## 1. Instalar los programas (en las dos laptops)

Abrir **PowerShell** (no hace falta como administrador) y ejecutar:

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
```

Solo en la **Laptop B**, instalar Wireshark **con el instalador interactivo**:

```powershell
winget install -e --id WiresharkFoundation.Wireshark --interactive
```

En el instalador, **dejar marcada la opción "Install Npcap"** y aceptar su instalación.
Sin Npcap, Wireshark abre pero no puede capturar. (Con la instalación silenciosa de
winget, Npcap no se instala.) También se puede bajar de https://www.wireshark.org/download.html.

**Cerrar PowerShell y abrir uno nuevo** para que reconozca los programas recién
instalados. Verificar:

```powershell
py -3.12 --version     # Python 3.12.x
git --version
```

> **No usar Python 3.14:** MediaPipe todavía no se puede instalar ahí. Si `py -3.12` dice
> que no encuentra esa versión, la instalación de Python falló o no se cerró la terminal.

Si `winget` no existe (Windows muy viejo), instalar a mano desde
https://www.python.org/downloads/ (Python 3.12, marcar **"Add python.exe to PATH"**) y
https://git-scm.com/download/win.

---

## 2. Descargar el proyecto (en las dos laptops)

El repositorio es **privado**: la cuenta de GitHub que se use tiene que estar invitada
como colaboradora en `WalterjDm/redesproyecto`.

```powershell
cd $HOME\Documents
git clone https://github.com/WalterjDm/redesproyecto.git
cd redesproyecto
```

La primera vez, Git abre el navegador para iniciar sesión en GitHub.

**Alternativa sin Git:** en GitHub, con la sesión iniciada, botón **Code → Download ZIP**,
y descomprimir. (Si se copia la carpeta de otra laptop, **no copiar `.venv`**: el entorno
de Python no funciona en otra computadora.)

---

## 3. Crear el entorno de Python (en las dos laptops)

Desde la carpeta `redesproyecto`:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

Todos los comandos de esta guía llaman a `.venv\Scripts\python` directamente, así que
**no hace falta "activar" el entorno**. (En muchos Windows, `Activate.ps1` está bloqueado
por la política de scripts; así se evita ese problema.)

---

## 4. Prueba en cada laptop por separado (con internet)

### 4.1 Prueba sin cámara (las dos laptops)

Los dos modelos de MediaPipe (`hand_landmarker.task` y `pose_landmarker_lite.task`)
vienen en el repositorio. Si faltara alguno, el programa lo descarga la primera vez que
corre, y eso sí necesita internet.

En una terminal:

```powershell
.venv\Scripts\python servidor.py
```

En **otra** terminal, en la misma carpeta:

```powershell
.venv\Scripts\python captura.py --servidor 127.0.0.1 --simular --duracion 10
```

El servidor primero carga el modelo de señas. **La primera vez tarda hasta ~30 s**; las
siguientes, unos 3 s. Hay que esperar a que diga `Servidor escuchando`:

```
Cargando el modelo de señas (la primera vez puede tardar ~30 s)...
Modelo cargado en 8.3 s — 31 señas: ADIOS, AGUA, AYUDAR, BEBER, ...
Cargando Whisper 'base' para la voz a texto...
Whisper 'base' cargado en 10.9 s
Servidor escuchando en 0.0.0.0:8000 (TCP, HTTP)
```

La primera vez, Whisper descarga su modelo (por eso esta prueba va con internet); las
siguientes carga en ~1 s.

Si en su lugar aparece `AVISO: reconocimiento de señas no disponible`, falta TensorFlow o
la carpeta `modelos/` (ver la sección 7); el resto de la prueba funciona igual.

Al conectar el cliente debe verse algo como:

```
Registrado: Estación A (rol sordo) desde 127.0.0.1:62211
[Estación A 127.0.0.1:62211]  29.8 cuadros/s |   444.0 kbps | ... | perdidos 0
```

Si Windows muestra **"Firewall de Windows Defender bloqueó algunas características"**,
marcar **Redes privadas** y pulsar **Permitir acceso**. Ver la sección 7 si se
cerró esa ventana por error.

Cerrar el servidor con `Ctrl+C`.

Para verificar que estén los dos modelos:

```powershell
.venv\Scripts\python -c "import extractor as e; e.asegurar_modelo('hand_landmarker.task'); e.asegurar_modelo('pose_landmarker_lite.task'); print('modelos OK')"
```

### 4.2 Prueba con cámara (solo Laptop A)

Revisar antes en **Configuración → Privacidad y seguridad → Cámara** que estén activadas
"Acceso a la cámara" y **"Permitir que las aplicaciones de escritorio accedan a la
cámara"**.

Con el servidor corriendo en otra terminal:

```powershell
.venv\Scripts\python captura.py --servidor 127.0.0.1
```

Se abre una ventana con la imagen en espejo y los puntos de cuerpo y manos dibujados. Arriba
debe decir `CONECTADO`. **`Esc` cierra la ventana.** El servidor debe mostrar ~30 cuadros/s.

---

## 5. Armar la red local (el día de la demo)

### Opción recomendada: punto de acceso del celular

La red Wi-Fi de UNITEC puede **bloquear el tráfico entre equipos** (aislamiento de
clientes), así que en clase se usa el celular como router:

1. Activar la **zona Wi-Fi / punto de acceso** del celular.
2. Conectar **las dos laptops** a esa red. El tráfico entre ellas no consume datos
   móviles.
3. La red tiene que quedar como **privada**. Windows 11 suele marcar las redes nuevas
   como **públicas** (Windows 10 pregunta si debe ser detectable: responder **Sí**).
   Para comprobarlo, en PowerShell:
   ```powershell
   Get-NetConnectionProfile
   ```
   La columna `NetworkCategory` debe decir `Private`. Si dice `Public`, ir a
   **Configuración → Red e Internet → Wi-Fi → (nombre de la red) → Tipo de perfil de red
   → Privada**.

### Alternativa: cable UTP directo (sin router)

Las tarjetas de red actuales tienen **Auto-MDIX**, así que sirve un cable directo
T568B–T568B. Sin router no hay DHCP: hay que poner **IP fija** en el adaptador Ethernet
de cada laptop.

**Configuración → Red e Internet → Ethernet → Asignación de IP → Editar → Manual → IPv4:**

| | Laptop A | Laptop B |
|---|---|---|
| Dirección IP | `192.168.10.2` | `192.168.10.1` |
| Máscara (longitud de prefijo) | `255.255.255.0` (24) | `255.255.255.0` (24) |
| Puerta de enlace | (vacía) | (vacía) |

Esta red también tiene que quedar como **privada** (mismo paso de arriba, en la sección
Ethernet). Con cable directo, la IP del servidor es la del adaptador Ethernet
(`192.168.10.1`), **no** la del Wi-Fi.

### Verificar que las laptops se ven

En las dos laptops:

```powershell
ipconfig
```

Las direcciones IPv4 del adaptador que se está usando deben compartir los tres primeros
números (por ejemplo `192.168.43.15` y `192.168.43.87`).

Desde la Laptop A:

```powershell
ping <IP de la Laptop B>
```

> **Si `ping` falla, la aplicación puede funcionar igual.** Windows bloquea por defecto
> las respuestas de ping (ICMP) que llegan de otras computadoras, aunque permita el
> puerto TCP del servidor. Para que el ping responda en la demo, en la **Laptop B**, en
> PowerShell **como administrador**:
> ```powershell
> netsh advfirewall firewall add rule name="Ping entrante (demo)" dir=in action=allow protocol=icmpv4:8,any profile=private
> ```

---

## 6. Guion de la demostración

**Laptop B (servidor):**

1. Abrir **Wireshark**, elegir la interfaz de la red de la demo (Wi-Fi o Ethernet) e
   iniciar la captura. En la barra de filtro escribir:
   ```
   tcp.port == 8000
   ```
2. En PowerShell, desde la carpeta del proyecto:
   ```powershell
   .venv\Scripts\python servidor.py
   ```
   Esperar a que cargue el modelo y diga `Servidor escuchando` (hasta ~30 s la primera
   vez). El servidor lista sus direcciones IPv4 y sugiere el comando para el cliente. **Usar la
   IP de la red de la demo**; ignorar las marcadas como VirtualBox (`192.168.56.x`) o
   autoasignadas (`169.254.x.x`).
   Para mostrar también la **voz del oyente** hay que arrancarlo con
   `servidor.py --https` desde el principio (sección 6.1); la demo de señas funciona igual.

**Celular del oyente** (conectado a la misma red):

- Abrir en el navegador `http://<IP de la Laptop B>:8000/oyente` (el servidor imprime
  esta dirección en la línea `Oyente:`). Arriba debe decir **Conectado a** y el nombre
  de la Laptop B.
- Tocar **Activar voz**: el celular dice "Voz activada". Subir el volumen y quitar el
  modo silencio.
- Dejar la pantalla encendida: si se bloquea, la página pierde la conexión (al
  desbloquear se reconecta sola).

**Laptop A (captura):**

3. Mostrar `ipconfig` y el `ping` a la Laptop B.
4. Iniciar el cliente:
   ```powershell
   .venv\Scripts\python captura.py --servidor <IP de la Laptop B>
   ```
5. Hacer señas frente a la cámara: se ven los puntos dibujados y el estado `CONECTADO`,
   con el número de secuencia y el RTT. Hacer una oración, por ejemplo **HOLA, QUERER,
   AYUDAR**, con las manos abajo un momento entre seña y seña, y al final **bajar las
   manos ~1 segundo**:
   - abajo de la imagen aparece cada seña como subtítulo y luego la oración,
     *"Hola, quiero ayudarte."*;
   - en el **celular** aparece cada seña abajo y luego la oración en grande, y se
     escucha en voz alta;
   - la consola del servidor muestra `Seña detectada: ...` y `Oración: ...`.

   El modelo solo conoce sus 30 señas: un gesto fuera del vocabulario puede salir como
   alguna de ellas.

**Mostrar en la Laptop B:**

6. **Wireshark:**
   - El *handshake* TCP: `SYN`, `SYN, ACK`, `ACK` hacia el puerto 8000.
   - La petición `GET /ws` con `Upgrade: websocket` y la respuesta
     **`101 Switching Protocols`**.
   - Los mensajes WebSocket con el JSON de puntos clave (filtro `websocket`; clic en un
     paquete → panel inferior), y en sentido contrario, del servidor al cliente, los
     mensajes `traduccion` y `oracion`.
   - **Estadísticas → Conversaciones → TCP:** bytes y tasa de la conexión, para comparar
     con lo que reporta el servidor (~400–450 kbps a 30 cuadros/s). Aparecen **dos
     conexiones** al puerto 8000: la de la Laptop A, que envía los puntos clave, y la del
     celular, que solo recibe el texto de las señas y oraciones (unos pocos bytes por
     mensaje).
7. **Página de estado:** en el navegador de la Laptop B o del celular, abrir
   `http://<IP de la Laptop B>:8000/` (se actualiza cada segundo).
8. **Falla de red:** desconectar el Wi-Fi de la Laptop A unos segundos. La ventana muestra
   `SIN CONEXION`; al reconectar, el cliente restablece la conexión solo y el servidor
   vuelve a registrar a la Estación A.

Para cerrar: `Esc` en la ventana de la cámara y `Ctrl+C` en el servidor.

### 6.1 La voz del oyente (HTTPS)

El celular solo deja usar el micrófono a una página servida por **HTTPS**. Por eso, para
esta parte, el servidor se arranca con `--https`:

```powershell
.venv\Scripts\python servidor.py --https
```

Sigue escuchando HTTP en el puerto 8000 (la Laptop A se conecta igual que antes) y
además **HTTPS en el 8443**. La primera vez crea un certificado autofirmado en la carpeta
`certificado/` y lo anuncia en la línea `Oyente con micrófono:`.

**En el celular:**

1. Abrir `https://<IP de la Laptop B>:8443/oyente` (con **https** y el puerto **8443**).
2. Aparece la advertencia *"La conexión no es privada"*: es normal, el certificado lo
   firmó la propia laptop y no una autoridad conocida. Aceptarla **una vez**:
   - Chrome (Android): **Configuración avanzada → Acceder a <IP> (sitio no seguro)**.
   - Safari (iPhone): **Mostrar detalles → visitar este sitio web → Visitar sitio web**.
   Si la Laptop B cambia de IP, el servidor crea otro certificado y hay que aceptarlo de nuevo.
3. Tocar **Activar voz** como antes.
4. Tocar **Tocar para hablar** y permitir el micrófono cuando el navegador lo pida.
   Hablar y volver a tocar el botón (se corta solo a los 30 s).
5. En la página aparece lo que se dijo y *"Enviado a la cámara"*; en la **ventana de la
   cámara de la Laptop A** aparece en amarillo, como `Oyente: ...`, encima del subtítulo
   propio, durante 8 segundos. La consola del servidor muestra la transcripción y cuánto
   tardó (`transcripción 0.58 s`).

**Wireshark** (filtro `tcp.port == 8443`): la conexión del celular empieza con el
*handshake* TCP y después el de **TLS** (`Client Hello`, `Server Hello`, TLS 1.3); de ahí
en adelante todo es **`Application Data`**: la página, el WebSocket y el audio de la voz
viajan cifrados y no se pueden leer, a diferencia del JSON del puerto 8000. El audio se
nota como una ráfaga de unos 50–100 KB del celular a la Laptop B. Para verlo junto con lo
anterior: `tcp.port == 8000 || tcp.port == 8443`.

---

## 7. Problemas frecuentes

| Síntoma | Causa probable | Solución |
|---|---|---|
| `No se pudo conectar a ws://...` (el cliente reintenta cada 2 s) | IP equivocada, servidor apagado o firewall | Revisar la IP con `ipconfig` en la Laptop B; que el servidor esté corriendo; ver las dos filas siguientes |
| Funciona con `127.0.0.1` pero no desde la otra laptop | La red está como **pública** | Cambiarla a **privada** (sección 5) |
| Sigue sin conectar con la red privada | Se pulsó **Cancelar** en la ventana del firewall: Windows creó una regla que **bloquea** Python | **Panel de control → Firewall de Windows Defender → Permitir una aplicación a través del Firewall → Cambiar la configuración**: marcar **Privada** en todas las entradas `python.exe`. O, como administrador: `netsh advfirewall firewall add rule name="Interprete de senas (TCP 8000)" dir=in action=allow protocol=TCP localport=8000 profile=private` (no anula una regla de bloqueo: si existe, hay que quitarla primero) |
| `ping` falla pero la app conecta | Windows bloquea ICMP entrante | Normal; ver la nota de la sección 5 |
| Las IP de las laptops no comparten los tres primeros números | Están en redes distintas (otro SSID, o un router repetidor que hace NAT) | Conectar las dos a la misma red |
| `169.254.x.x` en el adaptador | No recibió IP (sin DHCP) | Con cable directo, poner IP fija (sección 5) |
| `La cámara no entrega imágenes. ¿La está usando otro programa?` | Zoom, Teams, la app Cámara u **otro `captura.py` que quedó abierto** | Cerrar ese programa. En el Administrador de tareas, terminar los `python.exe` que sobren |
| `No se pudo abrir la cámara` | Permisos de cámara o índice incorrecto | Revisar la privacidad de la cámara (sección 4.2) o probar `--camara 1` |
| La cámara tarda ~30 s en abrir | Se cambió el orden de importación en el código | `extractor` debe importarse **antes** que `cv2` (ver comentario en `extractor.py`) |
| `AVISO: reconocimiento de señas no disponible` | Falta TensorFlow o la carpeta `modelos/` | Reinstalar `requirements.txt` (sección 3) y actualizar el repositorio (`git pull`). Mientras tanto la parte de red funciona; para no cargar el modelo: `servidor.py --sin-modelo` |
| El servidor tarda ~30 s en decir `Servidor escuchando` | Primera carga de TensorFlow después de instalar o reiniciar | Normal; esperar. Las siguientes veces tarda unos 3 s |
| `No matching distribution found for mediapipe` | Python 3.14 o un Python de 32 bits | Usar `py -3.12` (sección 1) y rehacer el entorno (sección 3) |
| `No se pudo descargar ... .task` | Falta un modelo en la carpeta y no hay internet | Actualizar el repositorio (`git pull`) o correr la prueba 4.1 con internet |
| Wireshark no muestra interfaces | Falta Npcap | Reinstalar Wireshark marcando "Install Npcap" (sección 1) |
| El celular no abre `/oyente` | Está en otra red, o el firewall bloquea Python | Conectarlo al mismo punto de acceso que las laptops; misma solución de firewall que arriba |
| La página del oyente dice `Sin conexión — reintentando…` | Servidor apagado, o la pantalla del celular se bloqueó | Revisar el servidor; al desbloquear, la página se reconecta sola en ~2 s |
| No se escucha la voz en el celular | No se tocó **Activar voz**, volumen bajo o modo silencio | Tocar **Activar voz** (los navegadores no dejan hablar a una página hasta que el usuario la toca), subir el volumen y quitar el modo silencio |
| El botón del micrófono dice *"El micrófono solo funciona por HTTPS"* | La página se abrió por `http://...:8000` | Arrancar el servidor con `--https` y abrir `https://<IP>:8443/oyente` (sección 6.1) |
| El celular no abre `https://...:8443` | Servidor sin `--https`, o el firewall no permite el puerto 8443 | Revisar que el servidor muestre la línea `Oyente con micrófono:`; permitir Python en redes privadas (la regla de `python.exe` cubre los dos puertos) |
| *"No se pudo usar el micrófono: Permission denied"* | Se negó el permiso del micrófono | En el candado/ícono junto a la dirección, permitir el micrófono para el sitio y recargar |
| *"La voz a texto no está activa en el servidor"* o `AVISO: voz a texto no disponible` | Falta `faster-whisper`, o no se descargó el modelo de Whisper | Reinstalar `requirements.txt` (sección 3) y arrancar el servidor una vez **con internet** |
| `AVISO: no se puede activar HTTPS: falta la librería cryptography` | Entorno instalado antes de este cambio | Reinstalar `requirements.txt` (sección 3) |
| *"Transcrito ..., pero no hay ninguna cámara conectada"* | `captura.py` no está corriendo o no está conectado | Iniciar o revisar la Laptop A |
| El servidor reporta menos de 30 cuadros/s | Posiblemente poca luz (muchas cámaras alargan la exposición y bajan su tasa) o una laptop lenta | Mejorar la iluminación; si no basta, enviar a 15 con `--fps 15` |

---

## 8. Lista de control

**Días antes (con internet), en cada laptop:**

- [ ] Python 3.12 y Git instalados (`py -3.12 --version`, `git --version`)
- [ ] Repositorio clonado y **actualizado** (`git pull`)
- [ ] `.venv` creado y `requirements.txt` instalado
- [ ] Prueba 4.1 sin cámara: ~30 cuadros/s y `modelos OK`
- [ ] Firewall: Python permitido en redes privadas
- [ ] Laptop A: prueba 4.2 con cámara
- [ ] Laptop B: Wireshark con Npcap, ve las interfaces

**Una vez, entre las dos laptops:**

- [ ] Prueba completa por el punto de acceso del celular (secciones 5 y 6), con la
      página del oyente abierta en el celular y la voz funcionando
- [ ] Voz del oyente (sección 6.1): certificado aceptado en el celular, micrófono
      permitido y el subtítulo `Oyente:` visible en la Laptop A

**15 minutos antes de presentar:**

- [ ] Celular con la zona Wi-Fi activa y batería
- [ ] Las dos laptops conectadas a esa red, como **privada**
- [ ] `ipconfig` en la Laptop B: anotar su IP
- [ ] Cerrar Zoom, Teams, Cámara y cualquier `captura.py` viejo
- [ ] Wireshark abierto con el filtro listo
- [ ] Celular del oyente: `https://<IP>:8443/oyente` abierto, **Activar voz** tocado y volumen arriba

---

## 9. Grabar el dataset de señas

No es parte de la demo: es el trabajo para la siguiente etapa. El modelo LSTM aprende de
estas grabaciones, así que **su calidad decide qué tan bien se reconocerán las señas**.
Se hace en cualquier laptop con cámara que tenga el proyecto instalado (secciones 1 a 4).

### 9.1 Antes de grabar: ponerse de acuerdo

- **El vocabulario.** La propuesta está en `interprete_redes.md` (sección 7.6). Confirmar
  cada seña en un diccionario de LESHO antes de grabarla.
- **Los nombres.** Todos los integrantes tienen que usar el mismo nombre para la misma
  seña, o el modelo las tomará como señas distintas. El programa los normaliza solo:
  `baño` se guarda como `BANO` y `por favor` como `POR_FAVOR`.
- **La duración.** Cada secuencia son **30 cuadros, alrededor de 1 segundo**. Si una seña
  no cabe en un segundo, avisar al equipo **antes** de grabar todo: hay que cambiar
  `CUADROS_POR_SECUENCIA` en `grabar_dataset.py` (y la ventana que usará el modelo en el
  servidor), y lo grabado con otra duración ya no sirve.

### 9.2 Grabar

```powershell
.venv\Scripts\python grabar_dataset.py --sena HOLA
```

Qué pasa:

1. Se abre la ventana de la cámara con los puntos dibujados.
2. Texto **naranja** con cuenta regresiva (2 s): acomodarse en la posición inicial.
3. Texto **rojo** `GRABANDO HOLA #n`: hacer la seña completa. Dura ~1 s.
4. Se guarda `dataset\HOLA\000.npy` y vuelve a empezar la cuenta regresiva. Así hasta
   completar las secuencias pedidas (30 por defecto, unos 2 minutos).

`Esc` detiene la grabación; lo ya guardado se conserva. Si se vuelve a correr la misma
seña, sigue numerando donde quedó.

| Opción | Por defecto | Para qué |
|---|---|---|
| `--sena` | (obligatoria) | Nombre de la seña |
| `--secuencias` | 30 | Cuántas grabar en esta tanda |
| `--pausa` | 2 | Segundos de cuenta regresiva entre secuencias |
| `--camara` | 0 | Índice de la cámara |

Si en la consola aparece `(ojo: N cuadros sin manos)`, esa secuencia salió mal: anotarla
para borrarla después.

**Para que el modelo aprenda bien:**

- **Buena luz** y fondo sin mucho movimiento. Con poca luz, la cámara puede bajar a
  15 cuadros/s y la secuencia dura 2 s en vez de 1, distinta de lo que se envía en vivo.
- **El torso y las dos manos dentro del cuadro** todo el tiempo.
- **Empezar y terminar cada secuencia en la misma posición** (por ejemplo, manos abajo).
- **Variar un poco** la distancia a la cámara, la posición y la velocidad entre
  secuencias. Mejor aún: que **varias personas** graben la misma seña, para que el modelo
  no aprenda solo las manos de una persona.
- Si se graba en varias tandas, cuidar que las condiciones sean parecidas.

### 9.3 Revisar lo grabado

```powershell
.venv\Scripts\python revisar_dataset.py
```

Muestra cuántas secuencias útiles tiene cada seña y cuáles conviene repetir:

```
Seña           Secuencias  Útiles  Sin manos (prom.)
GRACIAS                13      10                18%   ← faltan 20
HOLA                   30      30                10%

Conviene borrar y volver a grabar estas 3:
  GRACIAS/004.npy: sin manos en 67% de los cuadros
  GRACIAS/007.npy: sin manos en 67% de los cuadros
  GRACIAS/012.npy: forma (25, 258), se esperaba (30, 258)
```

Borrar esos archivos y volver a correr `grabar_dataset.py` con la misma seña para
reponerlos. La meta es **unas 30 secuencias útiles por seña**.

### 9.4 Compartir el dataset con el equipo

El dataset viaja por el repositorio: cada secuencia ocupa ~31 KB, así que 15 señas × 30
secuencias son unos 14 MB.

```powershell
git pull
git add dataset
git commit -m "Dataset: HOLA y GRACIAS (30 secuencias cada una)"
git push
```

Hacer `git pull` **antes** de grabar y antes de subir. Si dos personas graban la misma seña
sin haber traído antes lo del otro, las dos crean `000.npy`, `001.npy`, … y Git marca un
conflicto al unir. Lo más simple es **repartirse las señas**; si dos personas graban la
misma, que la segunda haga `git pull` primero, y así su numeración sigue donde quedó la
otra.

---

## 10. Notas para Linux (CachyOS/Arch)

No probado en esta guía: lo que sigue sale de la experiencia de Walter con el primer
programa.

```bash
sudo pacman -S --needed python313 git
git clone https://github.com/WalterjDm/redesproyecto.git && cd redesproyecto
/usr/bin/python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python servidor.py
```

- En Wayland, el programa usa automáticamente el modo `xcb` de Qt; si la ventana no abre,
  instalar `xorg-xwayland`.
- Si el firewall está activo (`sudo ufw status`), abrir el puerto:
  `sudo ufw allow 8000/tcp`.
- Wireshark: `sudo pacman -S wireshark-qt`, agregar el usuario al grupo
  (`sudo usermod -aG wireshark $USER`) y cerrar sesión para que tome efecto.
