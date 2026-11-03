# Propuesta de Proyecto: Intérprete Bidireccional de Lenguaje de Señas (Vía Cámara Web)

## 1. Descripción General y Objetivo
Este proyecto consiste en el desarrollo de una herramienta de software accesible, diseñada específicamente para personas sordas o con discapacidades del habla. A través de una cámara web convencional, el sistema traducirá en tiempo real el lenguaje de señas a texto y voz, y a su vez, escuchará la voz de los interlocutores para transcribirla a texto en la pantalla del usuario. 

El enfoque inicial será a pequeña escala (vocabulario básico, saludos, necesidades médicas o cotidianas), ideal para interacciones cortas o videoconferencias.

---

## 2. Características Principales (Arquitectura Bidireccional)

### A. Vía 1: Sordo/Mudo -> Oyente (Cámara a Texto y Voz)
1.  **Captura y Visión Artificial:** Se utilizará la cámara web del dispositivo. Mediante la librería **MediaPipe** (de Google), se extraerán los "puntos clave" (landmarks) de las manos, el rostro y la postura corporal sin consumir demasiados recursos.
2.  **Red Neuronal (Aprendizaje):** Los datos extraídos por MediaPipe alimentarán una red neuronal recurrente (LSTM o GRU) construida en **TensorFlow/Keras**. 
    *   *¿Cómo aprende?* La red se entrenará grabando previamente secuencias de video (ej. 30 frames por seña). Los pesos del modelo (el "cerebro" ya entrenado) se guardarán localmente en un archivo ligero (ej. `modelo_senas.h5`). Se puede crear un módulo de "Añadir Seña", donde el usuario grabe una nueva seña frente a la cámara para que el modelo reentrene y personalice su vocabulario.
3.  **Procesamiento de Lenguaje Natural (NLP) y Conjugación:** El lenguaje de señas tiene su propia gramática (ej. "Yo - querer - agua - ahora"). Para que suene natural, las palabras detectadas pasarán por una librería de NLP (como **spaCy** o una API ligera de IA) que las estructurará y conjugará correctamente: *"Yo quiero agua ahora"*.
4.  **Síntesis de Voz (TTS):** Una vez generada la oración correcta, librerías como `pyttsx3` (para uso local sin internet) o `gTTS` (Google Text-to-Speech) leerán la oración en voz alta a través de los altavoces o el micrófono virtual.

### B. Vía 2: Oyente -> Sordo/Mudo (Voz a Texto - STT)
*   **Reconocimiento de Voz:** Mientras el usuario está en la llamada o frente a otra persona, el micrófono captará lo que los demás dicen.
*   **Transcripción:** Utilizando modelos como **Whisper** (de OpenAI, en su versión local más ligera) o la API de *SpeechRecognition*, el audio se convertirá en texto.
*   **Visualización:** Este texto aparecerá como subtítulos dinámicos en la pantalla del usuario, permitiéndole leer lo que le están diciendo en tiempo real.

---

## 3. Integración con Zoom y Google Meet

Para que esto funcione fluidamente en aplicaciones de videoconferencia sin que el usuario tenga que programar nada adicional, se utilizará una **Cámara Virtual y un Cable de Audio Virtual**.

*   **¿Cómo se implementa?**
    1. El script de Python procesa el video de la cámara web real.
    2. Dibuja los subtítulos (tanto lo que el usuario está expresando en señas, como lo que los otros dicen) directamente sobre el video.
    3. Usando la librería `pyvirtualcam`, Python emite este video editado hacia una "Cámara Virtual" (como OBS Virtual Camera).
    4. El audio generado por la voz robótica se enruta a un "Cable Virtual de Audio" (Virtual Audio Cable).
*   **¿Cómo se usa en Meet/Zoom?**
    *   El usuario abre Google Meet.
    *   En "Configuración de Video", elige *OBS Virtual Camera* (o el nombre que se le dé) en lugar de su webcam física. Sus compañeros verán su rostro con los subtítulos integrados.
    *   En "Configuración de Micrófono", elige el *Cable Virtual*. Sus compañeros escucharán la voz sintetizada directamente en la llamada.

---

## 4. Almacenamiento y Base de Datos

*   **Modelos de IA y Pesos:** Se guardarán localmente en la computadora del usuario (archivos `.h5` o `.tflite`) para garantizar que la traducción principal funcione rápido y sin depender de conexión a internet constante.
*   **Base de Datos Local (SQLite / JSON):** Se usará para guardar configuraciones del usuario:
    *   Nombre de usuario.
    *   Preferencia de voz (masculina/femenina, velocidad).
    *   Historial de frases frecuentes.
*   **Nube (Opcional):** Si el usuario desea respaldar sus nuevas señas aprendidas, se puede integrar una pequeña base de datos en **Firebase** para sincronizar su vocabulario personalizado en distintos dispositivos.

---

## 5. Resumen del Flujo de Trabajo en una Reunión (Ejemplo)

1.  **El usuario entra a Meet**, enciende el programa.
2.  **El Jefe habla:** *"Hola Carlos, ¿cómo te sientes hoy?"*
3.  El programa escucha, transcribe y muestra: `[Jefe]: Hola Carlos, ¿cómo te sientes hoy?` en la pantalla de Carlos.
4.  **Carlos hace señas:** [Yo] + [Sentir] + [Bien] + [Gracias].
5.  El modelo de IA reconoce la secuencia. El NLP la conjuga a: *"Me siento bien, gracias"*.
6.  La frase se muestra como subtítulo en el video de Carlos en Meet.
7.  El sintetizador de voz lee *"Me siento bien, gracias"* a través del micrófono virtual para que todos en la reunión lo escuchen.

---

## 6. Primera etapa: detección de manos con la cámara

El archivo `hand_detection.py` implementa la primera parte del flujo: abre la cámara,
procesa cada fotograma con la API Tasks de MediaPipe y dibuja los landmarks y las
conexiones de cada mano detectada. La primera ejecución descarga automáticamente el
modelo `hand_landmarker.task`. Esta etapa todavía no traduce señas a palabras; sus
landmarks serán la entrada para el modelo de aprendizaje posterior.

### Instalación después de clonar el proyecto

El entorno `.venv` no se comparte entre computadoras. En la nueva PC debes crear
uno propio. El archivo `requirements.txt` contiene las dependencias del programa y
`hand_landmarker.task` ya está incluido en el proyecto, por lo que no necesitas
descargarlo manualmente.

### CachyOS/Arch Linux

Primero instala `pip` y los entornos virtuales con el gestor del sistema. Este paso
requiere introducir la contraseña de tu usuario cuando `sudo` la solicite:

```bash
sudo pacman -S --needed python-pip python-virtualenv
```

Después, desde la carpeta del proyecto, crea y activa un entorno virtual:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Si MediaPipe muestra `No matching distribution found` porque tu Python es 3.14,
instala y utiliza Python 3.13:

```bash
sudo pacman -S --needed python313
/usr/bin/python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

### Ejecución

```bash
.venv/bin/python hand_detection.py
```

Si prefieres activar el entorno en `fish`, usa
`source .venv/bin/activate.fish` y luego ejecuta `python hand_detection.py`.

Se debe conceder permiso para usar la cámara cuando el sistema lo solicite. Para
cerrar la ventana de detección, presiona `Esc`. Si no se abre la cámara, revisa sus
permisos o cambia el índice `0` de `cv2.VideoCapture(0)` por el de otra cámara.
En CachyOS/Wayland el programa selecciona automáticamente el backend Qt `xcb` para
mostrar la ventana. Si tu sesión no tiene XWayland instalado, instala
`xorg-xwayland` o ejecuta:

```fish
env QT_QPA_PLATFORM=xcb .venv/bin/python hand_detection.py
```