# Fases — detección zero-shot de lo que hay en la mano

**Alcance:** en clips sin objetos etiquetados ni clasificados, detectar de forma fiable si hay algo en la mano y seguirlo. Sin nombre de producto, sin teléfono, sin botella, sin tipo de contenedor.

**Reparto de modelos**

- YOLO-pose: la persona y las manos (muñeca, codo, palma). Nada más.
- SAM 3 (o un propagador equivalente de máscaras): segmenta lo que hay en la palma, con un prompt geométrico. No recibe una lista de clases.

**Qué se considera fiable.** Un objeto en la mano es una máscara anónima que toca la palma, no es el antebrazo ni la ropa, tiene un tamaño verosímil respecto a la palma y, cuando la mano se mueve, se mueve con ella. Una máscara de un solo fotograma no cuenta.

**Qué queda fuera.** Etiquetado de objetos, arbitraje de clase, calibración entrenada, verificador aprendido y la comparativa de backends. Esos pasos del plan anterior dependen de clases o de ground truth de cajas, y este sistema no los usa.

La confirmación del robo, si se mantiene, es una lectura posterior de ese track. No es una fase de detección.

---

## Fase 0 — Contrato y repetición barata

**Objetivo.** Dejar fijo qué entra, qué modelo hace qué, y poder repetir pruebas sin relanzar la GPU.

**Trabajo.**

- Congelar un conjunto de clips ya grabados (avisos del modelo de robo y casos de mano vacía). Se guardan como vídeo. No se dibujan cajas ni se asignan clases.
- Fijar la salida: por fotograma y por mano, máscara anónima o vacío; por clip, si llegó a haber algo fiable en alguna mano y si seguía al final. Sin campo de categoría.
- Cachear pose y máscaras de SAM 3 (`--dump-candidates` / `--from-candidates`) para que los filtros y el tracker se prueben en CPU.
- Generar el vídeo anotado del comportamiento de partida.

**Cierre.** Dos ejecuciones iguales dan la misma salida. La caché reproduce esa salida sin GPU. Un vídeo anotado permite ver, a ojo, objetos reales, fantasmas y manos vacías. Esa revisión mira la salida del sistema; no es un dataset de objetos.

---

## Fase 1 — Persona y manos solo con YOLO

**Objetivo.** Una persona, dos manos estables, y una zona de búsqueda alrededor de cada palma.

**Trabajo.**

- YOLO-pose elige al sujeto y mantiene el ancla de sesión. En un cruce no se salta a otro.
- De cada mano visible: muñeca, codo, centro de palma y radio, con la función de palma ya existente. Izquierda y derecha son las de la persona.
- Suavizar las muñecas dentro del clip. Interpolar huecos de uno o dos fotogramas y marcarlos. Conservar la pose cruda.
- Zona de búsqueda: disco de palma, un poco dilatado. Cápsula del antebrazo (codo → muñeca) como zona que el objeto no debe ocupar.
- Mano abierta o brazo caído, con las reglas de pose ya existentes: no se busca objeto en esa mano.
- YOLO no propone mercancías ni máscaras de producto. Si hace falta separar el cuerpo del fondo, la única segmentación YOLO admitida es la de la persona, y solo como máscara de búsqueda.

**Cierre.** En los clips de prueba se ve una sola persona, las palmas caen sobre las manos y la zona de búsqueda no se va al fondo cuando el brazo se mueve rápido. Tests de pose con tiempos irregulares, huecos cortos e intercambio izquierda/derecha.

---

## Fase 2 — SAM 3 guiado por la palma

**Objetivo.** Obtener máscaras candidatas de “lo que hay ahí”, sin decirle al modelo qué objeto es.

**Trabajo.**

- Prompt geométrico, el camino principal. Puntos positivos en el abanico de agarre que ya estima la pose, justo por delante de la palma. Puntos negativos en la muñeca, el antebrazo y el torso, para que la máscara no se trague el brazo ni la ropa.
- Caja de apoyo: un recuadro de lado proporcional al radio de palma, centrado en el punto de agarre. SAM 3 segmenta dentro de ese recuadro.
- Propagación dentro del chunk con el predictor de vídeo de SAM 3. La semilla es el primer fotograma en el que la mano está cerrada y el prompt es estable. Si la máscara se vacía, se vuelve a sembrar desde la palma.
- Ablación única de prompt, también zero-shot: los puntos geométricos frente a un texto genérico del estilo “object in the hand”, sin nombres de producto. Se queda el que deje menos brazo y menos fondo dentro de la máscara.
- Pueden salir varias máscaras por mano. En esta fase se conservan todas. No hay score de clase para elegir.

**Cierre.** En manos que llevan algo, al menos una máscara cae sobre ese algo en la mayoría de los fotogramas en los que la palma se ve. En manos vacías, la máscara no se inventa un objeto estable. El fallo de SAM 3 deja la mano como “sin máscara”, no como objeto.

---

## Fase 3 — Quedarse con lo que de verdad está en la mano

**Objetivo.** Tirar piel, antebrazo, ropa y fondo sin usar una clase.

**Trabajo.** Por cada máscara candidata:

- Contacto: una fracción mínima de la máscara cae dentro del disco de palma. Si no toca la palma, no es un objeto en esa mano.
- Antebrazo: si la mayor parte de la máscara vive en la cápsula del antebrazo, se descarta.
- Tamaño: ni una mancha diminuta ni una máscara del orden del torso. El rango se expresa en radios de palma.
- Piel y mano vacía: si la máscara queda contenida en el disco y no sobresale por delante de los dedos, es la propia mano.
- Ropa: histograma de la máscara, excluyendo la piel del disco, comparado con el torso sin brazos. Muy parecido y además pegado a cadera o muslo: fantasma.
- Entre las que sobreviven, por mano se guarda un número corto (tres) ordenadas por contacto con la palma. La elección final es temporal y ocurre en la fase 4.

**Cierre.** Las manos vacías y los brazos estirados dejan de producir una máscara persistente. Un objeto que sobresale de la palma sobrevive. Los umbrales quedan en configuración, ajustados mirando los vídeos anotados de la fase 0, no contra cajas etiquetadas.

---

## Fase 4 — Seguir el objeto con la palma

**Objetivo.** Un mismo objeto, anónimo, conserva un id mientras está en la mano, también si cambia de mano.

**Trabajo.**

- Estado del track: centro, tamaño y velocidad respecto a la palma. Si la palma se ve, la predicción se mueve con ella. Si la palma se pierde, velocidad constante y más incertidumbre.
- Asociación por cercanía a esa predicción y por solape de máscara. Sin término de clase.
- Nace un track solo si la máscara pasa la fase 3 en fotogramas seguidos. Un fotograma suelto no nace.
- Si la palma se mueve y la máscara se queda quieta en la imagen, el track se marca fantasma y se cierra. Si la palma está quieta, ese criterio no se aplica: bastan contacto y máscara estable.
- Como mucho un objeto visible por mano. Un objeto a dos manos ocupa las dos cuando las palmas están juntas y la máscara es compatible con ambas.
- Hueco corto: SAM 3 sigue propagando. Si tampoco puede, el hueco se predice, se dibuja como predicho y no cuenta como fotograma con objeto visto.
- Traspaso: si las palmas se acercan y la máscara pasa de una a la otra, el id se mantiene.

**Cierre.** Un objeto llevado en la mano no se parte en varios ids por un fotograma perdido. Un estante o una mancha de ropa no sobrevive al movimiento de la mano. Tests sintéticos de alcance, parada, traspaso y mancha estática, sin vídeo etiquetado.

---

## Fase 5 — Decisión de “hay algo en la mano”

**Objetivo.** Publicar agarre solo cuando las señales geométricas coinciden.

**Trabajo.**

- Por fotograma y mano: vacío, o máscara con origen `detection`, `propagated` o `predicted`.
- El fotograma cuenta como “sujeta” si el track está confirmado, la máscara toca la palma y no es un fotograma solo predicho.
- Confianza del track: media, en fotogramas vistos, del acuerdo entre contacto, tamaño aceptable y co-movimiento (este último solo si la palma se movió). No hay modelo ajustado con etiquetas.
- Por clip: hubo algo fiable en la mano izquierda, en la derecha o en ambas, y si seguía visible en el último fotograma fiable.
- Si SAM 3 o la pose fallan, la salida es “no fiable” para esa mano. No se rellena con un objeto.

**Cierre.** En la revisión visual, las manos vacías salen vacías y los objetos que se ven en la mano salen con un track continuo. Los casos dudosos llegan marcados como no fiables en lugar de afirmar un agarre.

---

## Fase 6 — Lectura de la alarma, todavía sin clasificar

**Objetivo.** Usar el track de la fase 5 para sostener o retirar el aviso del modelo de robo, sin ponerle nombre al objeto ni al contenedor.

**Trabajo.**

- La alarma se sostiene solo si hubo un objeto fiable en la mano y ese track termina pegado al cuerpo con las palmas ya vacías.
- La alarma se retira si la mano fiable estaba vacía, si el objeto sigue visible en la mano al final, o si el track se separa del cuerpo y permanece visible.
- Un track no fiable no confirma ni retira: el aviso del modelo de robo queda como estaba.
- No se distingue carrito, bolsa o bolsillo. Esa distinción pide reconocer el contenedor, y queda fuera de este alcance.

**Cierre.** Sobre los clips ya revisados como robo o falsa alarma, se cuenta cuántas alarmas se sostendrían y cuántas se retirarían, y se miran los desacuerdos en el vídeo. No hace falta una caja por fotograma para ese conteo: la revisión que ya existe (robo o no) es la referencia del clip.

---

## Fase 7 — Integración

**Objetivo.** Dejar el camino nuevo ejecutable en el servicio sin que un fallo fabrique un objeto.

**Trabajo.**

- Flag de modo. Hasta cerrar la fase 5, el modo por defecto no sustituye una salida ya en producción.
- La respuesta de agarre no añade campos de clase. `roi_fp_review` no cambia hasta que la fase 6 esté aceptada.
- Excepción de SAM 3 o de la pose: esa petición responde “no fiable” y no persiste un éxito a medias.
- Medir tiempo y memoria del chunk en la GPU de producción. El tracker, ya con las máscaras cacheadas, tiene que ser irrelevante al lado de SAM 3.

**Cierre.** El mismo clip da el mismo JSON de tracks. Un fallo del segmentador no crea un objeto en la mano. El servicio sigue respondiendo si SAM 3 no está disponible, con la mano marcada como no fiable.

---

## Orden

```text
0 Contrato y caché
        │
1 YOLO: persona y manos
        │
2 SAM 3 en la palma
        │
3 Filtros geométricos
        │
4 Track anónimo acoplado a la palma
        │
5 “Hay algo en la mano”
        │
6 Lectura de la alarma (opcional para el detector)
        │
7 Servicio
```

Las fases 1 y 2 se pueden probar juntas en cuanto la caché de la fase 0 existe. La fase 6 no bloquea a la 5: detectar lo que hay en la mano ya es el sistema pedido.
