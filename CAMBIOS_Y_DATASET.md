# Cambios, dataset y entrenamiento

Este documento explica el estado actual del intérprete y el procedimiento para
agregar nuevas señas, grabar secuencias propias y volver a entrenar el modelo.

## 1. Flujo actual

```text
Cámara
  ↓
MediaPipe detecta postura y manos
  ↓
258 valores por cuadro
  ↓ WebSocket/TCP
Servidor
  ↓
Ventana de 30 cuadros
  ↓
Modelo LSTM
  ↓
Seña detectada en la terminal
```

Cada secuencia de entrenamiento tiene forma `(30, 258)`:

- 30 cuadros consecutivos.
- 132 valores de postura.
- 63 valores de la mano izquierda.
- 63 valores de la mano derecha.

## 2. Cambios realizados

### Extracción e importación

- `extractor.py` genera los 258 landmarks.
- `importar_videos.py` convierte videos externos en archivos `.npy`.
- Los videos originales en `/home/walter/LESHO/` no se modifican.
- Se descartan ventanas donde las manos no aparecen en suficientes cuadros.

### Entrenamiento

`entrenar.py`:

- Lee `dataset/<SEÑA>/*.npy`.
- Divide los datos en entrenamiento y validación.
- Calcula la normalización usando el conjunto de entrenamiento.
- Entrena una red LSTM.
- Guarda el modelo y sus metadatos en `modelos/`.
- Usa `EarlyStopping` para detenerse cuando la validación deja de mejorar.

### Reconocimiento en tiempo real

`reconocimiento.py`:

- Carga el modelo, las etiquetas y la normalización.
- Mantiene una ventana deslizante de 30 cuadros.
- Exige manos visibles.
- Confirma una seña con predicciones repetidas.
- Reinicia la ventana después de reconocer o cuando desaparecen las manos.

`servidor.py`:

- Recibe landmarks por WebSocket.
- Ejecuta la inferencia fuera del ciclo principal para no bloquear la red.
- Imprime, por ejemplo:

```text
Seña detectada: HOLA | confianza: 85.4%
```

## 3. Estructura del dataset

```text
dataset/
├── AYUDAR/
│   ├── 000.npy
│   ├── 001.npy
│   └── ...
├── HOLA/
├── QUERER/
└── OTRA_SENA/
```

El nombre de la carpeta es la etiqueta que aprenderá el modelo. Usa nombres
normalizados, sin tildes ni espacios, por ejemplo `BUENOS_DIAS`.

## 4. Agregar señas desde videos existentes

Si cada video contiene una sola seña, se puede importar así:

```bash
.venv/bin/python importar_videos.py \
  --origen /home/walter/LESHO \
  --salida dataset \
  --solo HOLA AYUDAR QUERER CAMINAR
```

El importador:

- extrae los landmarks de cada cuadro;
- crea ventanas de 30 cuadros;
- guarda como máximo seis ventanas por video;
- usa ventanas separadas por 15 cuadros;
- descarta ventanas con pocas manos visibles.

No importes en esta etapa videos de diálogos, oraciones completas o abecedario,
porque el modelo actual reconoce señas aisladas.

Para una nueva seña, por ejemplo `GRACIAS`:

```bash
.venv/bin/python importar_videos.py \
  --origen /home/walter/LESHO \
  --salida dataset \
  --solo GRACIAS
```

## 5. Agregar secuencias manualmente

La grabación manual es importante porque adapta el modelo a la persona y cámara
que se usarán en la demostración.

### Paso 1: grabar una seña

Ejemplo para `HOLA`:

```bash
.venv/bin/python grabar_dataset.py \
  --sena HOLA \
  --secuencias 20 \
  --pausa 2
```

Ejemplo para `QUERER`:

```bash
.venv/bin/python grabar_dataset.py \
  --sena QUERER \
  --secuencias 20 \
  --pausa 2
```

Durante cada secuencia:

1. Espera la cuenta regresiva.
2. Colócate frente a la cámara.
3. Haz la seña de forma natural durante el tiempo indicado.
4. Mantén las manos dentro del encuadre.
5. Pulsa `Esc` solamente si quieres detener la grabación.

Por defecto captura aproximadamente un segundo. Para señas más lentas, como
`BUENOS_DIAS`, usa una duración mayor:

```bash
.venv/bin/python grabar_dataset.py \
  --sena BUENOS_DIAS \
  --secuencias 24 \
  --pausa 4 \
  --duracion 2
```

El programa puede capturar más de 30 cuadros durante ese tiempo, pero remuestrea
la secuencia a 30 cuadros antes de guardarla. Así se conserva la duración
completa de la seña sin cambiar el formato que espera la red LSTM. No hace falta
usar `--duracion 2` para las señas que ya caben naturalmente en un segundo.

Cada secuencia se guarda automáticamente como:

```text
dataset/HOLA/032.npy
dataset/HOLA/033.npy
```

El programa continúa la numeración y no sobrescribe las grabaciones anteriores.

### Paso 2: revisar la calidad

```bash
.venv/bin/python revisar_dataset.py
```

Una secuencia marcada como `sin manos` debe repetirse. Por ejemplo:

```text
HOLA/012.npy: sin manos en 100% de los cuadros
```

Para eliminar archivos defectuosos concretos:

```bash
rm dataset/HOLA/012.npy
```

En Windows PowerShell:

```powershell
Remove-Item dataset/HOLA/012.npy
```

Después vuelve a ejecutar `revisar_dataset.py`.

## 6. Reentrenar el modelo

Después de agregar o eliminar secuencias:

```bash
.venv/bin/python entrenar.py \
  --epochs 40 \
  --batch-size 8 \
  --salida modelos \
  --excluir SALUDO
```

`--epochs` indica el máximo de pasadas completas por el dataset. No significa que
siempre se ejecuten todas: `EarlyStopping` puede detener el entrenamiento antes.

Valores recomendados:

```text
20 épocas: prueba rápida
40 épocas: entrenamiento normal
60 épocas: solo si la validación todavía mejora
```

`--batch-size 8` procesa ocho secuencias por grupo. En este dataset pequeño es un
valor adecuado.

`--excluir SALUDO` deja la carpeta intacta, pero no incluye esa etiqueta en el
modelo. Es útil si dos señas son visualmente muy parecidas, como `HOLA` y `SALUDO`.

El entrenamiento genera:

```text
modelos/
├── mejor_modelo.keras
├── modelo_final.keras
├── etiquetas.json
├── normalizacion.npz
└── historial.npy
```

## 7. Probar el reconocimiento

Terminal 1:

```bash
.venv/bin/python servidor.py
```

Terminal 2:

```bash
.venv/bin/python captura.py --servidor 127.0.0.1
```

Mantén la seña visible entre uno y dos segundos. Después de una detección, baja
las manos antes de hacer otra seña para reiniciar el estado.

El modo simulado solo comprueba la conexión:

```bash
.venv/bin/python captura.py \
  --servidor 127.0.0.1 \
  --simular \
  --duracion 10
```

No sirve para comprobar reconocimiento porque genera valores aleatorios.

## 8. Recomendaciones para mejorar precisión

1. Tener al menos 20–30 secuencias propias por seña.
2. Grabar con la misma cámara, posición e iluminación de la demostración.
3. Mantener el cuerpo y las manos completos dentro del encuadre.
4. Variar ligeramente distancia, velocidad y posición.
5. No mezclar dos señas visualmente iguales si el vocabulario no permite
   distinguirlas.
6. No duplicar muchas veces el mismo video: eso aumenta artificialmente la
   precisión de validación.
7. Reservar algunas grabaciones completas para probar, en lugar de usarlas todas
   para entrenar.
8. Revisar que no existan ventanas con manos ausentes antes de entrenar.

`SIN_SENA` es la excepción: manos abajo, manos ausentes y movimientos casuales son
datos válidos para esa clase. El servidor reconoce internamente `SIN_SENA`, pero no
la envía como traducción ni la agrega a una oración.

La precisión de validación puede ser alta aunque el modelo falle con una persona
distinta. La prueba importante es hacer señas nuevas frente a la cámara y medir
cuántas reconoce correctamente.

## 9. Diagnóstico de retraso

El modelo necesita 30 cuadros. A 30 FPS, la primera predicción requiere
aproximadamente un segundo de información. Además, se esperan predicciones
repetidas para evitar falsos positivos.

Si la terminal muestra entre 28 y 30 cuadros/s y `perdidos 0`, la red está bien.
El retraso restante pertenece a la ventana y a la confirmación del modelo.

Si los cuadros bajan constantemente, revisa:

- iluminación y visibilidad de las manos;
- carga del CPU;
- resolución de la cámara;
- cantidad de predicciones simultáneas;
- que no haya otro programa usando la cámara.

## 10. Estado actual del dataset y del modelo

Después de las últimas grabaciones, el dataset contiene aproximadamente:

```text
AYUDAR             29 secuencias útiles
BUENOS_DIAS        45
CAMINAR            12
CORRER             34
ENFERMO_ENFERMA    12
HABLAR             29
HOLA               51
QUERER             30
SALUDO             29
SIN_SENA           30
Total              301 secuencias útiles
```

`SALUDO/030.npy` todavía debe volver a grabarse porque tiene demasiados cuadros
sin manos:

```bash
rm dataset/SALUDO/030.npy
.venv/bin/python grabar_dataset.py \
  --sena SALUDO \
  --secuencias 1 \
  --pausa 4 \
  --duracion 1.5
```

`HOLA` y `SALUDO` son clases independientes. Para que el modelo las diferencie,
cada una debe representar un movimiento distinto y grabarse de forma consistente.
Si ambas señas se hacen exactamente igual, la red no puede distinguirlas solo por
la etiqueta.

El modelo actual contiene estas diez etiquetas:

```text
AYUDAR, BUENOS_DIAS, CAMINAR, CORRER, ENFERMO_ENFERMA,
HABLAR, HOLA, QUERER, SALUDO, SIN_SENA
```

La última validación registró aproximadamente 96.7%. Es una métrica orientativa:
el entrenamiento actual separa archivos individuales, no videos completos, por lo
que todavía falta una prueba independiente con grabaciones no usadas durante el
entrenamiento.

Después de reemplazar `SALUDO/030.npy`, revisa y vuelve a entrenar:

```bash
.venv/bin/python revisar_dataset.py
.venv/bin/python entrenar.py \
  --epochs 40 \
  --batch-size 8 \
  --salida modelos
```

Los cambios recientes también incluyen:

- duración configurable en `grabar_dataset.py` mediante `--duracion`;
- remuestreo de capturas largas a `(30, 258)`;
- validación de `SIN_SENA` como clase válida sin manos;
- reconocimiento interno de `SIN_SENA` sin enviarla como traducción;
- nuevas grabaciones separadas para `HOLA` y `SALUDO`.

## 11. Próximos pasos

Después de estabilizar las señas aisladas:

1. Mostrar la seña detectada en una página web.
2. Convertir varias señas en una oración mediante reglas.
3. Agregar texto a voz.
4. Agregar subtítulos para la respuesta hablada.
5. Integrar opcionalmente la salida de audio virtual para Zoom o Discord.
