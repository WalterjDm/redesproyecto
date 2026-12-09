"""Convierte la secuencia de señas reconocidas en una oración en español.

Dos piezas:

- armar_oracion(senas): reglas y plantillas para el vocabulario del proyecto.
  HOLA + QUERER + AYUDAR → "Hola, quiero ayudarte."
- Acumulador: junta las señas que llegan del modelo y decide cuándo terminó la
  oración. La oración se cierra cuando las manos dejan de verse durante
  PAUSA_MANOS_S segundos (el usuario bajó las manos) o, como respaldo, cuando pasan
  ESPERA_MAXIMA_S segundos sin una seña nueva.

No depende de TensorFlow ni de la red: se puede probar solo.

Decisiones del equipo (17 nov 2026):
- ENFERMO_ENFERMA se lee "me siento mal": la seña no indica el género de quien la hace.
- AYUDAR sola se lee "necesito ayuda".

Decisiones del equipo (dic 2026, con el vocabulario de 22 señas):
- QUERER + AYUDAR se lee "quiero ayudarte".
- QUERER, NECESITAR y PODER se conjugan en primera persona aunque falte YO, y YO y
  NO delante del verbo forman una sola frase: YO + NO + PODER + CAMINAR → "Yo no puedo
  caminar". YO + PODER + AYUDAR se lee literal: "Yo puedo ayudar".

Vocabulario de 31 señas (dic 2026, con lo de la rama Pruebas_LESHO):
- PREGUNTA no se lee: vuelve pregunta la oración, dejando fuera los saludos del
  principio ("Hola, ¿dónde está la casa?").
- YO + BIEN se lee "estoy bien". Los verbos llevan sujeto conjugado: YO + IR + CASA →
  "Yo voy a casa"; TU usa la segunda persona sin decir "tú": TU + TENER + AGUA +
  PREGUNTA → "¿Tienes agua?" y TU + PODER + AYUDAR + PREGUNTA → "¿Me puedes ayudar?".
  (TU todavía no es una seña del modelo.)
- Las palabras se unen con espacios; saludos, despedidas, GRACIAS, POR_FAVOR, BUENO, SI
  y NO sueltos se separan con coma.
"""

PAUSA_MANOS_S = 1.0     # manos abajo durante este tiempo → fin de la oración
ESPERA_MAXIMA_S = 4.0   # sin señas nuevas durante este tiempo → fin de la oración

# Señas que funcionan como saludo al principio de la oración.
SALUDOS = {
    "HOLA": "hola",
    "SALUDO": "hola",
    "BUENOS_DIAS": "buenos días",
    "BUENAS_TARDES": "buenas tardes",
}

DESPEDIDAS = {
    "ADIOS": "adiós",
}

# Palabras sueltas que se separan del resto con coma: "Yo puedo ayudar, gracias."
INTERJECCIONES = {
    "GRACIAS": "gracias",
    "POR_FAVOR": "por favor",
    "BUENO": "bueno",
}

# Verbos en infinitivo, para cuando van después de QUERER, PODER o NECESITAR.
VERBOS = {
    "BEBER": "beber",
    "CAMINAR": "caminar",
    "COMER": "comer",
    "CORRER": "correr",
    "ENTENDER": "entender",
    "HABLAR": "hablar",
    "IR": "ir",
    "TENER": "tener",
}

# Conjugación en presente: (yo, tú). Se usa cuando el verbo lleva sujeto o negación
# delante ("yo tengo", "no entiendo") y siempre para QUERER, NECESITAR y PODER.
CONJUGACION = {
    "BEBER": ("bebo", "bebes"),
    "CAMINAR": ("camino", "caminas"),
    "COMER": ("como", "comes"),
    "CORRER": ("corro", "corres"),
    "ENTENDER": ("entiendo", "entiendes"),
    "HABLAR": ("hablo", "hablas"),
    "IR": ("voy", "vas"),
    "NECESITAR": ("necesito", "necesitas"),
    "PODER": ("puedo", "puedes"),
    "QUERER": ("quiero", "quieres"),
    "TENER": ("tengo", "tienes"),
}

# Señas que forman una frase completa por sí solas.
FRASES = {
    "AYUDAR": "necesito ayuda",
    "ENFERMO_ENFERMA": "me siento mal",
}

# Lo que va después de cada verbo modal cuando no es un verbo de la tabla VERBOS.
DESPUES_DE_QUERER = {
    "AYUDAR": "ayudarte",
}
DESPUES_DE_NECESITAR = {
    "AYUDAR": "ayuda",
}
DESPUES_DE_PODER = {
    "AYUDAR": "ayudar",
}
MODALES = {
    "QUERER": DESPUES_DE_QUERER,
    "NECESITAR": DESPUES_DE_NECESITAR,
    "PODER": DESPUES_DE_PODER,
}

# IR + lugar → "voy a casa".
LUGARES = {
    "CASA": "casa",
}

# DONDE + sustantivo → "dónde está la casa".
SUSTANTIVOS = {
    "AGUA": "el agua",
    "CASA": "la casa",
}

# Palabras sueltas cuyo texto no sale de pasar el nombre a minúsculas.
PALABRAS = {
    "DONDE": "dónde",
    "QUE": "qué",
    "SI": "sí",
    "TU": "tú",
}

# Marca que convierte la oración en pregunta; no se lee como palabra.
PREGUNTA = "PREGUNTA"

IGNORADAS = {"SIN_SENA"}  # nunca deberían llegar, pero si llegan no se leen


def _texto_sena(sena: str) -> str:
    """Texto de una seña que no tiene regla: el nombre en minúsculas."""
    if sena in PALABRAS:
        return PALABRAS[sena]
    return sena.replace("_", " ").lower()


def _verbo(limpias: list[str], j: int, persona: int) -> tuple[str, int]:
    """Conjuga el verbo de la posición j (persona 0 = yo, 1 = tú) con lo que le sigue.
    Devuelve el texto y cuántas señas usó."""
    verbo = limpias[j]
    conjugado = CONJUGACION[verbo][persona]
    siguiente = limpias[j + 1] if j + 1 < len(limpias) else None
    despues = limpias[j + 2] if j + 2 < len(limpias) else None
    if verbo in MODALES:
        if verbo == "PODER" and persona == 1 and siguiente == "AYUDAR":
            return "me puedes ayudar", 2
        if siguiente == "IR" and despues in LUGARES:
            return f"{conjugado} ir a {LUGARES[despues]}", 3
        if siguiente in VERBOS:
            return f"{conjugado} {VERBOS[siguiente]}", 2
        if siguiente in MODALES[verbo]:
            return f"{conjugado} {MODALES[verbo][siguiente]}", 2
        return conjugado, 1
    if verbo == "IR" and siguiente in LUGARES:
        return f"{conjugado} a {LUGARES[siguiente]}", 2
    return conjugado, 1


def armar_oracion(senas: list[str]) -> str | None:
    """Arma una oración a partir de las señas, en el orden en que se hicieron.

    >>> armar_oracion(["HOLA", "QUERER", "AYUDAR"])
    'Hola, quiero ayudarte.'
    >>> armar_oracion(["YO", "NECESITAR", "AYUDAR"])
    'Yo necesito ayuda.'
    >>> armar_oracion(["YO", "PODER", "CAMINAR"])
    'Yo puedo caminar.'
    >>> armar_oracion(["YO", "PODER", "AYUDAR"])
    'Yo puedo ayudar.'
    >>> armar_oracion(["NO", "ENTENDER"])
    'No entiendo.'
    >>> armar_oracion(["YO", "QUERER", "ENTENDER"])
    'Yo quiero entender.'
    >>> armar_oracion(["SI", "ENTENDER"])
    'Sí, entiendo.'
    >>> armar_oracion(["BUENAS_TARDES"])
    'Buenas tardes.'
    >>> armar_oracion(["ADIOS"])
    'Adiós.'

    Sin YO, el verbo modal también se conjuga (el modelo puede perder la seña YO):

    >>> armar_oracion(["NECESITAR", "AYUDAR"])
    'Necesito ayuda.'
    >>> armar_oracion(["YO", "NECESITAR", "HABLAR"])
    'Yo necesito hablar.'
    >>> armar_oracion(["PODER"])
    'Puedo.'
    >>> armar_oracion(["NO", "QUERER", "CORRER"])
    'No quiero correr.'
    >>> armar_oracion(["YO", "NO", "PODER", "CAMINAR"])
    'Yo no puedo caminar.'
    >>> armar_oracion(["SI"])
    'Sí.'
    >>> armar_oracion(["SI", "PODER"])
    'Sí, puedo.'
    >>> armar_oracion(["YO", "PODER", "AYUDAR", "GRACIAS"])
    'Yo puedo ayudar, gracias.'

    Vocabulario de 31 señas: PREGUNTA vuelve pregunta la oración, YO + BIEN es "estoy
    bien", los verbos nuevos se conjugan y TU usa la segunda persona:

    >>> armar_oracion(["YO", "PODER", "CAMINAR", "PREGUNTA"])
    '¿Yo puedo caminar?'
    >>> armar_oracion(["YO", "BIEN"])
    'Estoy bien.'
    >>> armar_oracion(["YO", "IR", "CASA"])
    'Yo voy a casa.'
    >>> armar_oracion(["YO", "QUERER", "IR", "CASA"])
    'Yo quiero ir a casa.'
    >>> armar_oracion(["YO", "TENER", "AGUA"])
    'Yo tengo agua.'
    >>> armar_oracion(["YO", "QUERER", "BEBER", "AGUA"])
    'Yo quiero beber agua.'
    >>> armar_oracion(["DONDE", "CASA", "PREGUNTA"])
    '¿Dónde está la casa?'
    >>> armar_oracion(["HOLA", "DONDE", "CASA", "PREGUNTA"])
    'Hola, ¿dónde está la casa?'
    >>> armar_oracion(["TU", "TENER", "AGUA", "PREGUNTA"])
    '¿Tienes agua?'
    >>> armar_oracion(["TU", "PODER", "AYUDAR", "PREGUNTA"])
    '¿Me puedes ayudar?'
    >>> armar_oracion(["YO", "ENFERMO_ENFERMA"])
    'Yo me siento mal.'
    >>> armar_oracion(["DONDE"])
    'Dónde.'
    >>> armar_oracion(["DONDE", "PREGUNTA"])
    '¿Dónde?'
    >>> armar_oracion(["PREGUNTA"]) is None
    True
    """
    # Quitar señas ignoradas y repeticiones seguidas (HOLA HOLA → HOLA).
    limpias: list[str] = []
    for sena in senas:
        if sena in IGNORADAS:
            continue
        if not limpias or limpias[-1] != sena:
            limpias.append(sena)
    es_pregunta = PREGUNTA in limpias
    limpias = [sena for sena in limpias if sena != PREGUNTA]
    if not limpias:
        return None

    # Cada parte lleva su texto y si va separada con coma (saludos, gracias, sí...).
    partes: list[tuple[str, bool]] = []
    saludos_al_inicio = 0
    i = 0
    while i < len(limpias):
        sena = limpias[i]
        siguiente = limpias[i + 1] if i + 1 < len(limpias) else None

        # YO, TU y NO delante de un verbo forman una sola frase: "yo no puedo caminar".
        j = i
        sujeto = None
        negacion = False
        while j < len(limpias) and limpias[j] in ("YO", "TU", "NO"):
            if limpias[j] == "NO":
                negacion = True
            else:
                sujeto = limpias[j]
            j += 1
        verbo = limpias[j] if j < len(limpias) else None
        persona = 1 if sujeto == "TU" else 0
        # "tú" no se dice: "¿Tienes agua?". "yo" sí, como en la seña.
        prefijo = ("yo " if sujeto == "YO" else "") + ("no " if negacion else "")
        if verbo in MODALES or (verbo in CONJUGACION and j > i):
            texto, usadas = _verbo(limpias, j, persona)
            partes.append((prefijo + texto, False))
            i = j + usadas
            continue
        if verbo == "BIEN" and sujeto is not None:
            estar = "estás" if persona else "estoy"
            partes.append((("no " if negacion else "") + f"{estar} bien", False))
            i = j + 1
            continue

        if sena in SALUDOS:
            partes.append((SALUDOS[sena], True))
            if len(partes) == saludos_al_inicio + 1:
                saludos_al_inicio += 1
        elif sena in DESPEDIDAS:
            partes.append((DESPEDIDAS[sena], True))
        elif sena in INTERJECCIONES:
            partes.append((INTERJECCIONES[sena], True))
        elif sena == "SI" and siguiente == "ENTENDER":
            partes.append(("sí, entiendo", True))
            i += 1
        elif sena in ("SI", "NO"):
            partes.append((_texto_sena(sena), True))
        elif sena == "DONDE" and siguiente in SUSTANTIVOS:
            partes.append((f"dónde está {SUSTANTIVOS[siguiente]}", False))
            i += 1
        elif sena == "IR" and siguiente in LUGARES:
            partes.append((f"ir a {LUGARES[siguiente]}", False))
            i += 1
        elif sena in FRASES:
            partes.append((FRASES[sena], False))
        elif sena in VERBOS:
            partes.append((VERBOS[sena], False))
        else:
            partes.append((_texto_sena(sena), False))
        i += 1

    def unir(trozo: list[tuple[str, bool]]) -> str:
        texto = ""
        for k, (palabra, con_coma) in enumerate(trozo):
            if k:
                texto += ", " if con_coma or trozo[k - 1][1] else " "
            texto += palabra
        return texto

    if es_pregunta and saludos_al_inicio < len(partes):
        # Los saludos del principio quedan fuera: "Hola, ¿dónde está la casa?".
        saludo = unir(partes[:saludos_al_inicio])
        pregunta = "¿" + unir(partes[saludos_al_inicio:]) + "?"
        oracion = f"{saludo}, {pregunta}" if saludo else pregunta
    else:
        oracion = unir(partes)
        if es_pregunta:
            oracion = f"¿{oracion}?"

    if oracion.startswith(("¿", "¡")):
        oracion = oracion[0] + oracion[1].upper() + oracion[2:]
    else:
        oracion = oracion[0].upper() + oracion[1:]
    if not oracion.endswith((".", "?", "!")):
        oracion += "."
    return oracion


class Acumulador:
    """Junta señas de un cliente de captura y detecta el fin de la oración.

    Los tiempos se pasan como parámetro (segundos de un reloj monótono) para poder
    probarlo sin esperar de verdad.
    """

    def __init__(self, pausa_manos_s: float = PAUSA_MANOS_S,
                 espera_maxima_s: float = ESPERA_MAXIMA_S):
        self.pausa_manos_s = pausa_manos_s
        self.espera_maxima_s = espera_maxima_s
        self.senas: list[str] = []
        self.ultima_sena_t: float | None = None
        self.sin_manos_desde: float | None = None

    def agregar_sena(self, sena: str, t: float) -> None:
        self.senas.append(sena)
        self.ultima_sena_t = t

    def actualizar(self, hay_manos: bool, t: float) -> tuple[str, list[str]] | None:
        """Se llama con cada cuadro recibido. Devuelve (oración, señas) cuando la
        oración terminó, o None mientras siga abierta."""
        if hay_manos:
            self.sin_manos_desde = None
        elif self.sin_manos_desde is None:
            self.sin_manos_desde = t

        if not self.senas:
            return None
        manos_abajo = (self.sin_manos_desde is not None
                       and t - self.sin_manos_desde >= self.pausa_manos_s)
        sin_senas_nuevas = t - self.ultima_sena_t >= self.espera_maxima_s
        if not (manos_abajo or sin_senas_nuevas):
            return None

        senas = self.senas
        self.senas = []
        self.ultima_sena_t = None
        oracion = armar_oracion(senas)
        return (oracion, senas) if oracion else None
