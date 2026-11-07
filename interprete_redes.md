# Propuesta de Proyecto: Intérprete Bidireccional de Lenguaje de Señas en Red Local (Cliente–Servidor)

## 1. Información General y Ficha Técnica

* **Nombre del Proyecto:** Intérprete bidireccional de Lengua de Señas Hondureña (LESHO) a texto y voz, con procesamiento distribuido en una red local.
* **Área de Aplicación:** Redes de área local (LAN), arquitectura cliente–servidor, protocolos TCP/IP, accesibilidad.
* **Plataforma de Hardware:** Dos laptops (estación de captura y servidor de inferencia), cámara web, micrófono, teléfono inteligente y router Wi-Fi propio.
* **Pila de Protocolos Principal:** IEEE 802.3 (Ethernet) / IEEE 802.11 (Wi-Fi), IPv4, TCP, HTTP y WebSocket.
* **Herramientas de Software:** Python (MediaPipe, TensorFlow/Keras, FastAPI, faster-whisper, pyttsx3), HTML/JavaScript para el cliente web, Wireshark y Cisco Packet Tracer.
* **Integrantes:** [pendiente — nombres y números de cuenta del equipo]

---

## 2. Planteamiento del Problema

### 2.1. La Barrera de Comunicación
Las personas sordas o con discapacidad del habla se comunican en lengua de señas, pero la mayoría de las personas oyentes no la conocen. En situaciones cotidianas (una consulta médica, una ventanilla de atención, una reunión de trabajo) esto genera dos problemas:
* **El oyente no entiende las señas:** la persona sorda depende de escribir, de gesticular o de un tercero que interprete.
* **La persona sorda no recibe lo que se dice:** sin subtítulos ni intérprete, la conversación hablada le queda inaccesible.

### 2.2. Limitaciones de las Soluciones Actuales
Los intérpretes humanos de LESHO son pocos y no están disponibles en interacciones cortas o improvisadas. Las herramientas automáticas existentes suelen trabajar con la lengua de señas americana (ASL), no con la hondureña, y procesan el video en servicios en la nube, lo que exige enviar la imagen del usuario por internet.

---

## 3. Justificación y Fundamentación de Redes

### 3.1. Arquitectura Cliente–Servidor en la LAN
Reconocer señas y transcribir voz exige cómputo (una red neuronal y un modelo de reconocimiento de voz). En lugar de cargar todo en el equipo del usuario, el proyecto separa las funciones en tres nodos de una misma red local:
* **Cliente de captura (estación del usuario sordo):** solo toma la cámara, extrae los puntos clave del cuerpo y las manos, y los envía por la red.
* **Servidor de inferencia:** recibe los datos, ejecuta los modelos y reparte los resultados a los clientes conectados.
* **Cliente del oyente:** un teléfono que abre una página web servida por el propio servidor; muestra la traducción, reproduce la voz y capta lo que el oyente responde.

Así, el procesamiento pesado queda centralizado en un solo equipo y cualquier dispositivo con navegador puede unirse a la conversación sin instalar nada.

### 3.2. Se Envían Puntos Clave, No Video
La estación de captura **no transmite el video**. Cada cuadro se reduce a 258 valores numéricos: 33 puntos de la postura (x, y, z, visibilidad) y 21 puntos por cada mano (x, y, z).

| Qué se transmite | Tamaño por cuadro | Tasa a 30 cuadros/s | Tasa a 15 cuadros/s |
|---|---|---|---|
| Video sin comprimir 640×480 | 921.6 kB | ≈ 221 Mbps | ≈ 111 Mbps |
| Video comprimido (H.264, cámara web típica) | variable | ≈ 1 – 2 Mbps | ≈ 0.5 – 1 Mbps |
| Puntos clave en JSON, 4 decimales (**medido**) | ≈ 1.9 kB | ≈ 445 – 465 kbps | ≈ 230 kbps |
| Puntos clave en binario (float32, calculado) | 1 032 B | ≈ 248 kbps | ≈ 124 kbps |

El tamaño del JSON se midió en el servidor durante la primera prueba (5 nov 2026, cliente y servidor en la misma computadora): solo la carga útil, sin las cabeceras de TCP/IP ni de Wi-Fi. El valor del video comprimido es una **estimación**: parte del proyecto es **medir ambos en la LAN con Wireshark** y comparar. Además del ancho de banda, enviar puntos clave tiene una ventaja de privacidad: la imagen del usuario nunca sale de su computadora.

### 3.3. WebSocket sobre TCP
* **Conexión persistente y bidireccional:** con HTTP tradicional el cliente tendría que preguntar al servidor cada cierto tiempo si hay una traducción nueva (*polling*). WebSocket abre una sola conexión TCP (iniciada con un *handshake* HTTP `101 Switching Protocols`) por la que ambos lados envían mensajes cuando los tienen.
* **Entrega ordenada y confiable:** el modelo reconoce una seña a partir de una **secuencia de 30 cuadros consecutivos**. TCP garantiza que los cuadros lleguen completos y en orden; si se perdieran o desordenaran, la secuencia se corrompería.
* **Compromiso con la latencia:** los sistemas de video en tiempo real suelen preferir UDP porque toleran pérdidas. Aquí la carga es pequeña y la red es local, así que la latencia extra de TCP es aceptable a cambio de la confiabilidad. La latencia de extremo a extremo se medirá como parte de las pruebas.

### 3.4. Conceptos del Curso que se Aplican
* **Direccionamiento IPv4 privado:** los tres nodos reciben direcciones de la red del router (p. ej. 192.168.1.0/24); el servidor necesita una dirección fija (reserva DHCP o IP estática) para que los clientes sepan a dónde conectarse.
* **Puertos y sockets:** el servidor escucha en un puerto TCP (p. ej. 8000) tanto la página web como la conexión WebSocket.
* **Medios físicos:** el servidor se conecta al router con cable UTP categoría 6 (T568B); los clientes, por Wi-Fi.
* **Resolución de direcciones y conmutación:** ARP entre los nodos de la LAN y la tabla MAC del router/switch, verificables con `arp -a` y en las capturas.
* **Verificación de conectividad:** `ipconfig`, `ping` y captura de tráfico con Wireshark.
* **Topología documentada en Packet Tracer.**

---

## 4. Objetivos del Proyecto

1. **Objetivo de Visión e IA:** Reconocer en tiempo real un vocabulario de **10 a 15 señas de LESHO** a partir de los puntos clave extraídos con MediaPipe y una red neuronal recurrente (LSTM) entrenada con secuencias grabadas por el equipo.
2. **Objetivo de Red:** Diseñar e implementar la comunicación cliente–servidor en la LAN mediante WebSocket sobre TCP, con un formato de mensajes propio, reconexión automática de los clientes y medición de ancho de banda y latencia con Wireshark.
3. **Objetivo de Voz:** Convertir las oraciones reconocidas a voz (síntesis TTS) para el oyente, y transcribir lo que dice el oyente (reconocimiento STT) para mostrarlo como subtítulos al usuario sordo.
4. **Objetivo de Lenguaje:** Transformar la secuencia de señas reconocidas (p. ej. `YO – QUERER – AGUA`) en una oración en español natural (*"Yo quiero agua"*) mediante reglas y plantillas definidas para el vocabulario del proyecto.

---

## 5. Arquitectura del Sistema

```text
                         [ ROUTER Wi-Fi propio ]
                          192.168.1.1 (DHCP)
                       /          |           \
              Wi-Fi 802.11   UTP Cat 6     Wi-Fi 802.11
                     /            |              \
  +-------------------------+     |     +---------------------------+
  |  CLIENTE DE CAPTURA     |     |     |  CLIENTE DEL OYENTE       |
  |  (Laptop A, sordo)      |     |     |  (Teléfono, navegador)    |
  |  Cámara -> MediaPipe    |     |     |  Muestra la traducción    |
  |  Envía puntos clave     |     |     |  Reproduce la voz         |
  |  Muestra subtítulos     |     |     |  Capta la voz del oyente  |
  +-------------------------+     |     +---------------------------+
          |   WebSocket / TCP     |       WebSocket / TCP   |
          |   puerto 8000         |       puerto 8000       |
          v                       v                         v
        +---------------------------------------------------+
        |           SERVIDOR DE INFERENCIA (Laptop B)       |
        |           IP fija, p. ej. 192.168.1.10            |
        |                                                   |
        |  Ventana de 30 cuadros -> LSTM -> señas           |
        |  Señas -> reglas -> oración -> TTS (audio)        |
        |  Audio del oyente -> Whisper -> subtítulo         |
        |  Reparte cada resultado al cliente que lo espera  |
        +---------------------------------------------------+
```

### Tabla de Protocolos
| Capa OSI | Protocolo Utilizado |
|---|---|
| **7. Aplicación** | HTTP (sirve la página del oyente) / WebSocket (mensajes JSON y audio) |
| **4. Transporte** | TCP (entrega ordenada y confiable de las secuencias) |
| **3. Red** | IPv4 (direccionamiento privado de la LAN) |
| **2. Enlace** | IEEE 802.11 (clientes) / IEEE 802.3 Ethernet (servidor) |
| **1. Física** | Radio 2.4/5 GHz y cable UTP Cat 6 |

---

## 6. Lista de Materiales y Requisitos

### Hardware
* 2x Laptop: una como estación de captura (con cámara web) y otra como servidor de inferencia.
* 1x Teléfono inteligente con navegador web (cliente del oyente).
* 1x Router Wi-Fi propio (o punto de acceso móvil) para no depender de la red de la universidad.
* 1x Cable UTP Cat 6 con conectores RJ-45 (servidor ↔ router).
* Micrófono y parlante (los del teléfono o de las laptops).

### Software
* **Python 3.11** en ambas laptops.
* **MediaPipe** y **OpenCV**: extracción de puntos clave desde la cámara.
* **TensorFlow / Keras**: entrenamiento y ejecución del modelo LSTM (pesos en un archivo local `.h5` o `.keras`).
* **FastAPI + Uvicorn**: servidor HTTP y WebSocket en un solo puerto.
* **faster-whisper** (modelo *tiny* o *base*): reconocimiento de voz local, sin internet.
* **pyttsx3**: síntesis de voz local.
* **HTML / JavaScript**: página del cliente del oyente.
* **Wireshark**: captura y análisis del tráfico.
* **Cisco Packet Tracer**: diagrama de la topología.

### Lenguajes de Programación
* **Python:** cliente de captura, servidor, modelo de IA.
* **JavaScript (con HTML/CSS):** cliente web del oyente.

---

## 7. Diseño del Mensaje de Red (Payload)

Todos los mensajes viajan por la conexión WebSocket. Los de control y datos van en JSON; el audio, en mensajes binarios.

### 7.1. Registro del Cliente
Al conectarse, cada cliente anuncia su rol para que el servidor sepa qué enviarle:

```json
{ "tipo": "registro", "rol": "sordo", "nombre": "Estación A" }
```

### 7.2. Puntos Clave (Cliente de Captura → Servidor)
Un mensaje por cuadro, a 15 o 30 cuadros por segundo:

```json
{
  "tipo": "landmarks",
  "seq": 1532,
  "t": 1762390000.512,
  "pose": [0.51, 0.32, -0.80, 0.99, "... 132 valores"],
  "mano_izq": [0.44, 0.61, -0.02, "... 63 valores"],
  "mano_der": [0.58, 0.60, -0.03, "... 63 valores"]
}
```

El campo `seq` (número de secuencia) permite al servidor detectar cuadros faltantes y medir la tasa real de recepción; `t` permite calcular la latencia.

### 7.3. Traducción (Servidor → Ambos Clientes)
```json
{
  "tipo": "traduccion",
  "senas": ["YO", "QUERER", "AGUA"],
  "oracion": "Yo quiero agua",
  "confianza": 0.91
}
```
Al cliente del oyente se le envía, a continuación, el audio sintetizado de la oración como mensaje binario.

### 7.4. Subtítulo (Servidor → Cliente de Captura)
El teléfono envía la voz del oyente en fragmentos binarios; el servidor la transcribe y responde:

```json
{ "tipo": "subtitulo", "hablante": "Oyente", "texto": "Hola Carlos, ¿cómo te sientes hoy?" }
```

### 7.5. Flujo de Procesamiento en el Servidor
1. Guarda los últimos 30 cuadros recibidos (ventana deslizante).
2. Cuando el usuario baja las manos o la confianza supera un umbral (p. ej. 0.8), el LSTM clasifica la ventana como una seña.
3. Acumula las señas hasta detectar una pausa y aplica las reglas de oración (p. ej. `YO + QUERER + X` → *"Yo quiero X"*).
4. Genera el audio con pyttsx3 y envía la traducción y el audio.

### 7.6. Vocabulario Propuesto (a validar con un diccionario de LESHO)
`HOLA`, `GRACIAS`, `POR FAVOR`, `SÍ`, `NO`, `YO`, `TÚ`, `QUERER`, `AGUA`, `COMER`, `BAÑO`, `AYUDA`, `DOLOR`, `BIEN`, `MAL`.

### 7.7. Almacenamiento
* **Modelo y pesos:** archivos locales en el servidor; la traducción funciona sin internet.
* **Dataset:** las secuencias grabadas por el equipo (unas 30 por seña), guardadas como arreglos `.npy`.
* **Historial de frases (opcional):** archivo SQLite o JSON en el servidor.

---

## 8. Alcance y Fases

### 8.1. Dentro del Alcance
* Reconocimiento de **10 a 15 señas aisladas** de LESHO, grabadas por el equipo.
* Conversión a oración mediante **reglas y plantillas** para ese vocabulario.
* Comunicación **cliente–servidor en LAN** con WebSocket sobre TCP, entre **dos laptops y un teléfono**.
* Voz a texto (Whisper) y texto a voz (pyttsx3), ambos locales.
* Medición de **ancho de banda y latencia** con Wireshark, y diagrama de la topología en Packet Tracer.

### 8.2. Fuera del Alcance
* Traducción de LESHO continua o con gramática general.
* Deletreo con alfabeto dactilológico.
* Funcionamiento a través de internet (fuera de la LAN).

### 8.3. Extras (si el tiempo lo permite)
* **Integración con Zoom/Meet:** emitir el video con subtítulos a una cámara virtual (`pyvirtualcam` + OBS Virtual Camera) y la voz a un cable de audio virtual.
* **Módulo "Añadir seña":** grabar una seña nueva desde la aplicación y reentrenar el modelo.
* **Mensajes en binario** en lugar de JSON, para comparar el ancho de banda.

### 8.4. Fases y Entregas
| Fase | Entrega | Qué debe estar listo |
|---|---|---|
| **25 %** | Avance #1 — dom 8 nov 2026 | Este documento; MediaPipe extrayendo puntos clave en la Laptop A; servidor WebSocket recibiendo esos puntos desde la otra laptop por la LAN; captura de Wireshark del *handshake* y de los mensajes; vocabulario definido y grabación del dataset iniciada. |
| **75 %** | Avance #2 — video de 3 min | Modelo LSTM entrenado con el vocabulario; traducción en tiempo real Laptop A → servidor → teléfono con texto y voz; vía de voz a subtítulos funcionando; primeras mediciones de ancho de banda y latencia. |
| **100 %** | Proyecto final | Pruebas de precisión (matriz de confusión por seña), latencia de extremo a extremo, reconexión automática, documentación de la investigación, presentación y video. |

### 8.5. Riesgos Identificados
| Riesgo | Mitigación |
|---|---|
| La red Wi-Fi de la universidad aísla a los clientes entre sí y bloquea la conexión entre laptops. | Llevar un router propio (o usar el punto de acceso del teléfono) para la demostración. |
| El navegador del teléfono solo permite usar el micrófono en páginas HTTPS o en `localhost`. | Servir la página con un certificado autofirmado (HTTPS/WSS) o, como respaldo, captar la voz con el micrófono de una laptop. |
| Baja precisión del modelo por pocos datos o mala iluminación. | Vocabulario acotado, señas visualmente distintas, más secuencias por seña y grabar en condiciones variadas. |
| Whisper es lento en CPU. | Usar el modelo *tiny* o *base* de faster-whisper. |

---

## 9. Plan de Demostración en Clase

La demostración pondrá en evidencia la comunicación cliente–servidor, el direccionamiento en la LAN y el análisis de tráfico.

1. **Configuración del Entorno:** Las dos laptops y el teléfono se conectan al router propio. Se muestra `ipconfig` en cada laptop, un `ping` entre ellas y el diagrama de la topología en Packet Tracer.
2. **Captura de Tráfico:** En el servidor se abre **Wireshark** con el filtro `tcp.port == 8000`. Al conectarse los clientes se ve el *handshake* TCP y el `101 Switching Protocols` de WebSocket.
3. **Vía Señas → Voz:** El usuario hace frente a la cámara la secuencia `[YO] + [QUERER] + [AGUA]`. La clase ve en Wireshark los mensajes de puntos clave, y el teléfono muestra y pronuncia *"Yo quiero agua"*.
4. **Vía Voz → Subtítulos:** El oyente habla al teléfono: *"Hola Carlos, ¿cómo te sientes hoy?"*. La frase aparece como subtítulo en la pantalla de la Laptop A.
5. **Medición:** Se muestran las estadísticas de Wireshark (bytes por segundo de la conexión) y se comparan con la tabla de la sección 3.2.
6. **Falla de Red:** Se desconecta el Wi-Fi de la Laptop A; al reconectar, el cliente restablece la conexión WebSocket y la conversación continúa.
