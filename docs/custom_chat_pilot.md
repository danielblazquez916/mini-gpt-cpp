# Piloto conversacional en español

El piloto contiene **1.000 conversaciones sintéticas** en UTF-8, con un JSON por línea. Las redacté como diálogos independientes en 26 lotes temáticos. Cada lote contiene las conversaciones completas, con las respuestas escritas para el contexto concreto. El programa C++ lee, audita y publica el contenido de esos lotes.

| Archivo | Conversaciones | Bytes | SHA-256 |
|---|---:|---:|---|
| `tests/data/custom_chat_pilot/train.jsonl` | 900 | 373.657 | `d594cdc4d0a6b264a10583c0aba051b90adfeb50a698fc04de62580b5a097c8e` |
| `tests/data/custom_chat_pilot/validation.jsonl` | 50 | 21.047 | `0f9be6b0419f1c562118d264864d6b17f6d47c8f4292d1588fb562c8a144c627` |
| `tests/data/custom_chat_pilot/test.jsonl` | 50 | 21.032 | `394c6e8f836e5c6ce418b5aefcf7ebbb29c8d96dc2a0510030255f2c0f1e07af` |
| **Total** | **1.000** | **415.736** | **0,416 MB** |

Se reservó `tests/data/custom_chat/` para la entrega de 100.000 conversaciones. La expansión queda pendiente de la revisión del piloto y de elegir capacidad de generación. El piloto se publicó sin entrenar un modelo.

## Esquema y particiones

Cada registro utiliza el esquema `messages` del lector nativo, con `role` y `content` por mensaje. Los roles alternan `user` y `assistant`, y la conversación acaba en una respuesta. El lector reconoce el split oficial indicado en `metadata.split`. El campo `metadata.semantic_group` conserva la familia temática usada para particionar. Cada uno de los 640 grupos declarados pertenece a un solo split. `id` se deriva del contenido y los roles, con la huella que ya utiliza Mini GPT.

| Categoría | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Cotidianas | 225 | 13 | 12 | 250 |
| Sarcasmo y vaciles | 225 | 12 | 13 | 250 |
| Preguntas útiles | 135 | 7 | 8 | 150 |
| Humor absurdo | 90 | 5 | 5 | 100 |
| Programación, informática y videojuegos | 90 | 5 | 5 | 100 |
| Piques amistosos | 90 | 5 | 5 | 100 |
| Emociones | 45 | 3 | 2 | 50 |
| **Total** | **900** | **50** | **50** | **1.000** |

Hay 650 conversaciones de un intercambio, 250 de dos y 100 de tres. Cada intercambio tiene un mensaje de usuario y una respuesta. Los diálogos de varios turnos incluyen correcciones, aclaraciones y seguimientos donde la respuesta depende del contexto previo.

## Longitud, tokens y supervisión

Se utilizó el BPE `build-json-cuda/Release/finewiki_1gb_8192.bpe` de 8.192 entradas, con huella nativa `777fcae4c6966d8a`. El recuento reproduce el formato `mini-gpt-chat-v1`, incluidos marcas de rol, fin de turno, salto de línea, fin de conversación y el espaciado del serializador.

| Medida | Resultado |
|---|---:|
| Tokens BPE totales | 71.775 |
| Tokens de cuerpo del usuario | 21.751 |
| Tokens de cuerpo del asistente | 40.324 |
| Tokens de estructura conversacional | 9.700 |
| Objetivos con `--assistant-only` | 42.774 |
| Media / mediana BPE por conversación | 71,775 / 60 |
| P90 / P95 / P99 / máximo BPE | 111 / 124 / 140 / 158 |
| Conversaciones por encima de 256 BPE | 0 |
| Tipos BPE distintos, incluidos controles | 3.942 |
| Palabras distintas del usuario | 3.008 de 11.783 |
| Palabras distintas del asistente | 5.382 de 23.855 |
| Media / mediana de palabras por respuesta | 16,45 / 17 |
| P90 / P95 / P99 / máximo de palabras por respuesta | 22 / 23 / 26 / 30 |
| Respuestas de 5 a 50 palabras | 1.441 de 1.450 |

Los cuerpos incluyen el espaciado que añade el serializador. Los objetivos supervisados incluyen el cuerpo del asistente, su fin de turno y el fin de conversación. Los textos del usuario quedan disponibles en las entradas.

| Split | Ventanas | Posiciones reales | Objetivos supervisados | Padding |
|---|---:|---:|---:|---:|
| Train | 900 | 63.771 | 38.566 | 166.629 |
| Validation | 50 | 3.467 | 2.070 | 9.333 |
| Test | 50 | 3.537 | 2.138 | 9.263 |
| **Total** | **1.000** | **70.775** | **42.774** | **185.225** |

Cada conversación del piloto produce una ventana. Hay una posición menos que tokens por diálogo debido al desplazamiento autoregresivo. Con contexto fijo de 256 y una conversación por ventana, el padding ocupa el 72,4 % de las posiciones. Esta medida describe la longitud del material y la forma del batch de prueba.

## Tono, repeticiones y revisión editorial

El recuento léxico encontró **128 apariciones en 122 respuestas** del asistente (8,4 %) y **13 apariciones en 13 mensajes** de usuario. Los tacos se concentran en sarcasmo (68 de 363 respuestas) y piques (31 de 141), con 9 en diálogos cotidianos, 7 en tecnología, 5 en emociones y 1 en cada categoría restante. La lista de conteo recoge variantes ortográficas y agrupa usos citados, insultos, intensificadores y juegos de palabras.

| Término | Usuario | Asistente |
|---|---:|---:|
| cabrón | 1 | 18 |
| puto | 2 | 17 |
| coño | 1 | 13 |
| joder | 0 | 11 |
| mierda | 0 | 11 |
| capullo | 0 | 6 |
| gilipollas | 1 | 1 |
| inútil | 2 | 1 |
| imbécil | 1 | 1 |
| desgraciado | 0 | 1 |
| pendejo | 1 | 1 |
| subnormal | 1 | 1 |

Las dos apariciones de «subnormal» pertenecen a la misma conversación sobre pedir que dejen de usar ese mote. Se incorporaron giros latinoamericanos como «bondi», «quilombo» y «no mames» en situaciones completas. Predomina el español de España.

El auditor encontró **0 conversaciones duplicadas** tras normalizar mayúsculas, puntuación y acentos, **0 pares** por encima del umbral de similitud y **0 eliminaciones por duplicidad**. También encontró **0 respuestas completas repetidas** y **0 aperturas de tres palabras repetidas más de dos veces**. El cribado utiliza Jaccard de trigramas de palabras (0,78 para diálogos completos y 0,86 para primeras preguntas de al menos siete palabras en splits distintos). La separación de grupos se valida por etiqueta. Paráfrasis profundas o familias etiquetadas con nombres distintos pueden superar estos controles.

Revisé 28 conversaciones de forma estratificada, dos de train y una de cada split reservado por categoría, seleccionadas por orden de ID para que el criterio fuese reproducible. Revisé además turnos de seguimiento y casos sensibles al contexto. La lectura detectó una respuesta incoherente en una tanda de tostadas para seis personas y tres remates o formulaciones flojas, que se reescribieron en origen. La revisión llevó también a introducir más tacos en vaciles y piques y a mantener respuestas sobrias ante duelo y límites personales. En los casos sobre observación solar y primeros auxilios se cotejaron las indicaciones con fuentes primarias. [NASA, observación de eclipses](https://science.nasa.gov/eclipses/safety/) · [NHS, quemaduras](https://www.nhs.uk/conditions/Burns-and-scalds/)

## Muestras

| Categoría | Usuario | Asistente |
|---|---|---|
| Cotidiana | «Se me fue el bondi en la cara, che.» | «Qué hijo de puta, todavía te dejó leer el número. Mirá cuándo viene el próximo y ahí decidís si vale la pena correr.» |
| Sarcasmo | «Tengo una app para acordarme de abrir otra app de productividad.» | «Manda cojones: tienes dos aplicaciones haciendo guardia para que a las nueve no hagas una mierda. Dime qué toca y empezamos por ahí.» |
| Útil | «Si 3 cuadernos valen 9 euros, ¿cuánto valen 5 al mismo precio?» | «15 euros. Sale a 3 cada uno.» |
| Absurdo | «Dame un truco de magia para una huevera.» | «Abre y aparecen seis lunes. Ciérrala y vuelves a tener seis huevos y mucha menos responsabilidad.» |
| Tecnología | «¿Una variable de entorno queda grabada en el ejecutable?» | «Solo si tu compilación la mete expresamente. Normalmente el proceso lee las variables del entorno en el que arranca.» |
| Pique | «¿Mi burrito mal enrollado sigue pasando por burrito?» | «Si lo puedes agarrar, sí. Ya que se te salga el frijol por la manga, no mames, eso se sirve en plato.» |
| Emociones | «¿Lo hablo con mi hermana o la pongo triste?» *(tras encontrar un dibujo de su abuelo)* | «Puedes tantear: “encontré un dibujo suyo, ¿te apetece verlo?”. Dale espacio para elegir. A veces da tristeza y compañía a la vez.» |

## Reproducción

Desde la raíz del repositorio, en PowerShell. El auditor se compila en CPU contra el lector y BPE de producción y usa una carpeta de build independiente.

```powershell
cmake -S .\tools\custom_chat -B .\build-custom-chat-pilot -G 'Visual Studio 17 2022' -A x64
cmake --build .\build-custom-chat-pilot --config Release --parallel 4 --target custom_chat_pipeline
ctest --test-dir .\build-custom-chat-pilot -C Release --output-on-failure

$pipeline = '.\build-custom-chat-pilot\Release\custom_chat_pipeline.exe'
$source = '.\tests\data\custom_chat_sources\pilot'
$bpe = '.\build-json-cuda\Release\finewiki_1gb_8192.bpe'
& $pipeline $source $bpe

# Publicar una copia para comprobar la reproducibilidad.
$replica = ".\build-custom-chat-pilot\repro-$([guid]::NewGuid().ToString('N'))"
& $pipeline $source $bpe pilot $replica
if ($LASTEXITCODE -ne 0) { throw 'Falló la publicación del piloto' }
foreach ($split in 'train', 'validation', 'test') {
    $original = (Get-FileHash ".\tests\data\custom_chat_pilot\$split.jsonl").Hash
    $copy = (Get-FileHash "$replica\$split.jsonl").Hash
    if ($original -ne $copy) { throw "Diferencia en $split" }
}
```

### Resultados de las pruebas

- CTest, 1/1. Plegado léxico de UTF-8, escape JSON, lectura de lotes y detección de similitud.
- Relectura de los tres JSONL con el lector nativo. 1.000 registros aceptados, cero rechazados y cero duplicados.
- Recorrido completo del DataLoader en CPU con contexto 256 y batch 4. Se verificaron el objetivo desplazado un token, la máscara a cero en padding y el recuento de objetivos supervisados.
- Comprobación independiente en PowerShell con decodificación UTF-8 estricta y `ConvertFrom-Json`. Alternancia, IDs únicos y separación de grupos correctos. La segunda publicación produjo los mismos tres SHA-256.
- El publicador rechazó un directorio de salida existente y sus tres SHA-256 siguieron siendo idénticos.

Cuando se use el piloto, `gpt_train` puede leer los tres archivos mediante `--corpus .\tests\data\custom_chat_pilot --format jsonl`. Para reproducir las cantidades supervisadas de la tabla, los parámetros de datos son `--assistant-only --context-length 256 --batch-size 4` y el BPE indicado arriba.

## Fase de ampliación

El piloto muestra variación temática y un tono informal, con intensidad moderada para la personalidad solicitada. Los chistes sobre objetos con vida propia y los contrastes «tarea pequeña, consecuencias enormes» se repiten como recursos. La tasa léxica de tacos mide poco de la gracia o la contundencia. Para la siguiente fase conviene fijar ejemplos límite por intensidad y revisar también el equilibrio entre respuestas secas, réplicas con giro, humor autocrítico, absurdo y consultas respondidas de forma directa. La lectura editorial de este piloto la hizo el mismo asistente que lo redactó. Queda pendiente la revisión del usuario sobre qué voz merece ampliarse. Los diálogos son bastante cortos, y el piloto ofrece poca evidencia sobre el tratamiento de mensajes cercanos al límite de 256 o sobre la calidad que aprendería un modelo entrenado desde cero.

El trabajo de generación se puede reanudar por lote. Cada archivo `.chat` tiene una cabecera `categoría|split` y una línea `familia|usuario|asistente[|usuario|asistente...]` por conversación. Los lotes aceptados quedan en disco en UTF-8. El auditor asigna IDs de contenido, ordena los lotes por nombre e impide publicar si hay avisos de duplicación, fugas por grupo o incumplimientos de cuotas. Los reemplazos se redactan de forma independiente y se vuelven a auditar. Se publica a un directorio nuevo tras validar el directorio temporal `.pending`.

### Generación de las 99.000 conversaciones restantes

1. Preparar una lista de situaciones y familias con categoría, split, intensidad, tipo de usuario, expresión regional y turnos objetivo. Reservar las familias de validación y test antes de redactar.
2. Generar diálogos completos en lotes de alrededor de 100. Usar modelos o agentes según la capacidad que se elija, con un registro por lote que conserve origen, versión, grupos y revisión. El piloto solo se incorpora si se aprueba.
3. Aplicar los controles actuales al integrar los lotes. Para esta escala, complementar los trigramas con recuperación semántica de candidatos y revisar esos pares manualmente. Revisar además una muestra por intensidad, región y longitud, y reemplazar casos débiles.
4. Volver a medir el corpus completo y publicar solo al alcanzar las cuotas. El perfil `full` comprueba 90.000/5.000/5.000 y las proporciones temáticas. Este perfil está implementado y queda sin probar a escala de 100.000 conversaciones. El índice de similitud y el recorrido del DataLoader consumen RAM al crecer el corpus. Ambos deben medirse con un bloque intermedio antes de comprometer tiempo o presupuesto.

```powershell
# Tras aprobar y validar los lotes de la fase completa.
& $pipeline '.\tests\data\custom_chat_sources\full' $bpe full '.\tests\data\custom_chat'
```

A la longitud media del piloto, 100.000 conversaciones representarían unos 7,18 millones de tokens del BPE local. Esa cifra describe el corpus final esperado. Los tokens facturados por un generador externo dependerían de su tokenizador, instrucciones, formato y tasa de reemplazo. El piloto puede evaluarse de inmediato como conjunto editorial y técnico. Su tamaño no permite juzgar el aprendizaje de un GPT de 49.992.960 parámetros.
