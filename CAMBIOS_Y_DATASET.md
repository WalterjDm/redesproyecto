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
- Separa para validación sesiones completas (ventanas del mismo video o de la misma
  grabación quedan todas del mismo lado), para no inflar el porcentaje.
- Agrega una copia en espejo de cada secuencia (izquierda y derecha intercambiadas),
  para reconocer la seña hecha con cualquiera de las dos manos y con cámaras que
  entregan la imagen ya volteada. `--sin-espejo` la desactiva.
- Agrega dos copias de cada secuencia de entrenamiento con otra posición, tamaño,
  giro y velocidad (`--aumento 2`).
- Pasa los puntos a valores relativos al cuerpo con `caracteristicas.py`: la postura
  centrada en los hombros y dividida entre el ancho de hombros, y cada mano como
  forma respecto de su muñeca más la posición de la muñeca. Sin esto, el modelo
  aprendía en qué parte de la imagen estaba la persona en cada grabación.
- Calcula la normalización usando el conjunto de entrenamiento.
- Entrena una red LSTM.
- Guarda el modelo y sus metadatos en `modelos/`.
- Usa `EarlyStopping` para detenerse cuando la validación deja de mejorar.
- Muestra la precisión de cada seña y marca las que están por debajo de 70 %.

### Reconocimiento en tiempo real

`reconocimiento.py`:

- Carga el modelo, las etiquetas y la normalización.
- Aplica la misma transformación relativa al cuerpo que el entrenamiento (un modelo
  viejo, sin el dato `formato` en `normalizacion.npz`, sigue usando los valores crudos).
- Mantiene una ventana deslizante de 30 cuadros.
- Exige manos visibles.
- Confirma una seña con el promedio de las 3 últimas predicciones.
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

Para los ZIPs de WhatsApp se usa el nombre de la carpeta contenedora como
etiqueta. Debe activarse `--incluir-zips` y limitarse con `--solo`; así los ZIPs
de `frases breves/` no se agregan por accidente como clases aisladas. Cada ZIP
seleccionado aporta hasta cuatro videos por seña, además de cualquier video suelto
que coincida con la etiqueta. La meta sigue siendo reunir 20–30 secuencias
diversas por clase, incluyendo grabaciones propias.

No importes en esta etapa videos de diálogos, oraciones completas o abecedario,
porque el modelo actual reconoce señas aisladas.

Vocabulario del lote anterior:

```text
ADIOS, BIEN, BUENAS_TARDES, BUENO, ENTENDER, GRACIAS,
NECESITAR, NO, PODER, POR_FAVOR, SI, YO
```

`AYUDAR` y `QUERER` se omiten de este lote porque ya existen en el dataset.
Las frases completas se reservan para una futura arquitectura de reconocimiento
secuencial.

Cada clase nueva del lote anterior quedó con 17–30 secuencias útiles. Las frases
completas se reservaron para una futura arquitectura de reconocimiento secuencial.

### Vocabulario y ajustes del 7 de diciembre de 2026

Se añadieron desde ZIPs de señas aisladas las etiquetas
`AGUA`, `BEBER`, `CASA`, `COMER`, `DONDE`, `IR`, `PREGUNTA`, `QUE` y `TENER`.
Los siete ZIPs de frases dentro de `frases nuevas/` no se importaron como clases.
El modelo tiene 31 etiquetas. Al 8 de diciembre, el dataset contiene 2347
secuencias útiles; el conteo actual por clase está en la sección 10. Se han
agregado grabaciones nuevas a varias clases, incluidas `SI` y `NO`.

`PREGUNTA` se trata como marcador de puntuación: se omite de las palabras y hace
que la frase reconocida quede entre `¿` y `?`. Se confirmaron dos traducciones:
`YO` + `BIEN` → "Estoy bien" (sin seña `ESTAR`) y `TU` + `TENER` + `AGUA` +
`PREGUNTA` → "¿Tienes agua?". `TU` aún no está en el modelo; necesita muestras
propias antes de reconocer esa frase desde la cámara. Las demás combinaciones
quedan pendientes de confirmar con una persona competente en LESHO; no se debe
asumir que siguen el orden del español.

El modelo se reentrenó con las 2347 secuencias y obtuvo 89.2% de precisión de
validación (pérdida 0.3831). Es una referencia: el entrenamiento divide ventanas,
no grabaciones completas, así que ventanas de un mismo video pueden aparecer a
ambos lados de la división.

Como mejora futura, conviene guardar un identificador de sesión al grabar y
separar entrenamiento/validación por sesiones completas. Así se medirá mejor la
generalización a grabaciones nuevas, sin mezclar tomas de una misma sesión entre
ambos conjuntos. Esta separación todavía no está implementada.

La opción reversible `--normalizar-iluminacion` aplica CLAHE a la luminancia del
cuadro que recibe MediaPipe. Está apagada por defecto y mejora el contraste local,
pero no puede recuperar detalles quemados por sol directo ni garantiza detección
estable. Se puede probar en `captura.py`, `grabar_dataset.py` e
`importar_videos.py`; comparar con y sin la opción en las condiciones reales.

Para una nueva seña, por ejemplo `GRACIAS`:

```bash
.venv/bin/python importar_videos.py \
  --origen /home/walter/LESHO \
  --salida dataset \
  --incluir-zips \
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

Una captura larga se comprime temporalmente a 30 cuadros. El reconocimiento en
vivo también usa ventanas de 30 cuadros recibidas a una velocidad similar a
30 FPS. Por eso `BUENOS_DIAS` debe probarse con cámara real después de grabarse
con `--duracion 2`; si no se reconoce despacio, volver a grabarla a una duración
natural de un segundo o ampliar las ventanas del servidor al mismo ritmo temporal.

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
  --aumento 2 \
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

`--aumento 2` agrega dos copias variadas de cada secuencia de entrenamiento; con
`--aumento 0` se entrena solo con las originales. `--batch-size` (32 por defecto)
procesa esa cantidad de secuencias por grupo.

Subir las épocas no reemplaza la necesidad de más datos. Las épocas hacen que
la red vuelva a ver las mismas secuencias; con 40 ya debería alcanzar convergencia
en la mayoría de los entrenamientos de este proyecto. Usa más épocas solamente
si `val_accuracy` sigue mejorando y no hay señales claras de overfitting.

Si las señas reales se confunden, primero:

1. revisar la calidad con `revisar_dataset.py`;
2. comprobar que la seña tenga 20–30 ejemplos propios;
3. grabar más variación real con la misma cámara;
4. usar una duración uniforme;
5. probar con personas o posiciones independientes;
6. aumentar épocas solo después de mejorar el dataset.

La confirmación en tiempo real promedia las 3 últimas predicciones antes de
enviar una seña. Esto reduce falsas positivas, pero no corrige datos deficientes
ni señas que realmente se parezcan en sus landmarks.

### Filtro de estabilidad en vivo

Para reducir palabras distintas confundidas durante la cámara:

- la confianza mínima pasó de 55% a 70%;
- además de la confianza, la clase ganadora debe superar a la segunda por al menos 8%;
- se decide con el promedio de las 3 últimas predicciones (antes se exigían 3
  predicciones idénticas seguidas y una sola duda borraba todo, por lo que muchas
  señas bien hechas no se anunciaban);
- se requieren manos visibles en al menos 70% de la ventana;
- una misma seña no vuelve a anunciarse antes de 3.5 segundos;
- las pruebas con archivos `.npy` no deben servir como única medida: deben probarse
  también con movimiento real frente a la cámara.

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
4. Variar ligeramente distancia, velocidad y posición. Mantén una duración
   uniforme dentro de cada seña. Mezclar grabaciones de 1 segundo con
   grabaciones comprimidas de 2 segundos puede confundir la temporalidad de
   clases como `CORRER` y `BUENOS_DIAS`.
5. No mezclar dos señas visualmente iguales si el vocabulario no permite
   distinguirlas.
6. No duplicar muchas veces el mismo video: eso aumenta artificialmente la
   precisión de validación.
7. Reservar algunas grabaciones completas para probar, en lugar de usarlas todas
   para entrenar.
8. Revisar que no existan ventanas con manos ausentes antes de entrenar.

`SIN_SENA` representa movimientos casuales, no manos completamente ausentes.
Sus ejemplos deben incluir las manos visibles mientras se está quieto, se
cruzan los brazos, se acomoda la persona o se hacen movimientos normales.
`VentanaSena` descarta cualquier ventana sin manos y consume internamente
`SIN_SENA`: no se envía al servidor ni se agrega a una oración.

### Optimización conservadora de cámara

Se mantuvo una versión sencilla sin paneles ni controles adicionales:

- Linux limita el buffer de OpenCV a un cuadro para evitar retraso acumulado.
- MediaPipe procesa la captura en vivo a un ancho interno de 480 píxeles.
- La cámara, el dibujo y la interfaz conservan el flujo original.
- Los landmarks se dibujan en todos los cuadros: dibujarlos uno sí y otro no los hacía
  parpadear, porque cada cuadro se muestra en la ventana.
- `captura.py --sin-dibujar` permite desactivar completamente el dibujo de landmarks.
- Los vectores siguen siendo `(258,)` y las ventanas siguen teniendo 30 cuadros.
- Esta optimización no altera el modelo ni los archivos `.npy`.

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

Estado actual después de las grabaciones recientes: 31 clases y 2347 secuencias
útiles.

```text
ADIOS 60, AGUA 77, AYUDAR 83, BEBER 119, BIEN 110,
BUENAS_TARDES 100, BUENO 88, BUENOS_DIAS 95, CAMINAR 60,
CASA 93, COMER 54, CORRER 98, DONDE 109, ENFERMO_ENFERMA 30,
ENTENDER 60, GRACIAS 56, HABLAR 89, HOLA 60, IR 45,
NECESITAR 95, NO 85, PODER 60, POR_FAVOR 60, PREGUNTA 74,
QUE 109, QUERER 90, SALUDO 30, SI 102, SIN_SENA 30,
TENER 83, YO 43
```

`revisar_dataset.py` reportó todas estas secuencias como útiles en la última
revisión. El modelo actual fue reentrenado con estos datos y obtuvo 89.2% de
precisión en la validación aleatoria.

`HOLA` y `SALUDO` son clases independientes. Para que el modelo las diferencie,
cada una debe representar un movimiento distinto y grabarse de forma consistente.
Si ambas señas se hacen exactamente igual, la red no puede distinguirlas solo por
la etiqueta.

El modelo actual contiene estas 31 etiquetas:

```text
ADIOS, AGUA, AYUDAR, BEBER, BIEN, BUENAS_TARDES, BUENO,
BUENOS_DIAS, CAMINAR, CASA, COMER, CORRER, DONDE,
ENFERMO_ENFERMA, ENTENDER, GRACIAS, HABLAR, HOLA, IR,
NECESITAR, NO, PODER, POR_FAVOR, PREGUNTA, QUE, QUERER,
SALUDO, SI, SIN_SENA, TENER, YO
```

### Corrección de HOLA y BUENOS_DIAS

Los archivos de referencia entregados son:

```text
/home/walter/LESHO/correcciones/Hola.mp4
/home/walter/LESHO/correcciones/buen día.mp4
/home/walter/LESHO/correcciones/SALUDOS EN LESHO.pdf
```

Estos sirven como referencia visual. No deben usarse directamente como
grabaciones propias sin verificar primero el movimiento completo:

- `HOLA` debe hacerse según la señal corregida del video/PDF.
- `BUENOS_DIAS` puede durar más de un segundo y debe realizarse con toda la
  secuencia, no solo con el gesto final.
- Ambos deben volver a grabarse con la cámara y la posición de la demostración.

Antes de reentrenar conviene reemplazar las muestras antiguas de estas clases:

```bash
find dataset/HOLA -maxdepth 1 -type f -name '*.npy' -delete
find dataset/BUENOS_DIAS -maxdepth 1 -type f -name '*.npy' -delete

.venv/bin/python grabar_dataset.py \
  --sena HOLA \
  --secuencias 30 \
  --pausa 4 \
  --duracion 1

.venv/bin/python grabar_dataset.py \
  --sena BUENOS_DIAS \
  --secuencias 30 \
  --pausa 4 \
  --duracion 2
```

La captura de `BUENOS_DIAS` se comprime internamente a 30 cuadros. Si al probar
con cámara real se corta o no se reconoce al hacerlo despacio, vuelve a grabarla
con `--duracion 1` y mantiene la ejecución completa dentro de ese tiempo.

Si se importa el video `buen día.mp4`, el nombre normalizado sería
`BUEN_DIA`, no `BUENOS_DIAS`. Por eso se debe conservar el nombre explícito
`BUENOS_DIAS` al grabar manualmente.

La última validación registrada antes de las nuevas grabaciones quedó entre
91.7% y 95.8%. Es una métrica orientativa:
el entrenamiento actual separa archivos individuales, no videos completos, por lo
que todavía falta una prueba independiente con grabaciones no usadas durante el
entrenamiento.

Después de revisar el dataset y hacer las últimas grabaciones, reentrena:

```bash
.venv/bin/python revisar_dataset.py
.venv/bin/python entrenar.py \
  --epochs 40 \
  --salida modelos
```

Los cambios recientes también incluyen:

- duración configurable en `grabar_dataset.py` mediante `--duracion`;
- remuestreo de capturas largas a `(30, 258)`;
- validación de `SIN_SENA` con manos visibles y movimientos casuales;
- reconocimiento interno de `SIN_SENA` sin enviarla como traducción;
- nuevas grabaciones separadas para `HOLA` y `SALUDO`;
- más muestras propias de `CORRER` y `QUERER`;
- confirmación con el promedio de las 3 últimas predicciones;
- datos relativos al cuerpo, aumento de datos y validación por sesión;
- buffer de cámara limitado y MediaPipe procesado a 480 píxeles internamente.

## 11. Próximos pasos

Después de estabilizar las señas aisladas:

1. Mostrar la seña detectada en una página web.
2. Convertir varias señas en una oración mediante reglas.
3. Agregar texto a voz.
4. Agregar subtítulos para la respuesta hablada.
5. Integrar opcionalmente la salida de audio virtual para Zoom o Discord.
