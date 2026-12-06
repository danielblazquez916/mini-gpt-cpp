# Ampliación del dataset conversacional a 30.000

El primer corte reúne **2.853 conversaciones**, con **1.853 nuevas** y las 1.000 del piloto. Quedan **27.147** para llegar a 30.000. El piloto oficial sigue en `tests/data/custom_chat/`, con sus huellas originales. El corte ampliado está en `tests/data/custom_chat_v30_snapshot_01/`. El conjunto de evaluación independiente está en `tests/data/custom_chat_eval_v30/generalizacion.jsonl`.

La generación fue semántica, por tres agentes de esta sesión y el asistente principal. Los programas serializan y verifican conversaciones completas. Las preguntas y respuestas se escribieron juntas para cada situación, sin plantillas de relleno ni servicios externos.

| Split | Real | Objetivo final | Pendiente | Bytes |
|---|---:|---:|---:|---:|
| Train | 2.578 | 27.000 | 24.422 | 1.214.962 |
| Validation | 138 | 1.500 | 1.362 | 65.194 |
| Test | 137 | 1.500 | 1.363 | 64.920 |
| **Total** | **2.853** | **30.000** | **27.147** | **1.345.076** |

Los **70 lotes nuevos** y los 26 del piloto se identifican en el [manifiesto del corte](../tests/data/custom_chat_sources/v30_snapshot_01.manifest.json), con el recuento y SHA-256 por archivo, el tokenizer, las salidas y la distribución completa por intención y split.

## Intenciones, familias y particiones

Los lotes nuevos se guardan en `tests/data/custom_chat_sources/v30/`. La cabecera `categoría|split|intents-v1` fija categoría y partición. Cada línea contiene `familia|intención|usuario|asistente[|usuario|asistente...]`.

La intención identifica el problema de fondo y admite casos distintos. Una familia identifica el escenario concreto y se mantiene íntegra en un split. Por ejemplo, `calor_casa` incluye sombra para un ventanal al sol, ventilación nocturna con tráfico, un estor sin perforaciones y un ventilador que enfría a la persona. El conjunto reservado puede compartir esa intención con casos nuevos. El auditor impide repetir la misma familia o la primera pregunta normalizada en particiones distintas.

El JSONL mantiene `messages`, roles alternos, ID por contenido y `metadata.split`. Los registros nuevos llevan `metadata.intent` y `metadata.semantic_group`. Para las estadísticas del piloto se toma la familia como intención heredada. Sus filas se conservan sin cambios en el corte ampliado.

| Categoría | Train | Validation | Test | Total | Cuota final |
|---|---:|---:|---:|---:|---:|
| Cotidianas | 721 | 38 | 37 | 796 | 7.500 |
| Sarcasmo y vaciles | 610 | 27 | 28 | 665 | 7.500 |
| Preguntas útiles | 337 | 22 | 22 | 381 | 4.500 |
| Tecnología, programación y videojuegos | 252 | 18 | 17 | 287 | 3.000 |
| Humor absurdo | 257 | 11 | 12 | 280 | 3.000 |
| Piques amistosos | 276 | 15 | 15 | 306 | 3.000 |
| Emociones | 125 | 7 | 6 | 138 | 1.500 |

Los diálogos nuevos abarcan **290 intenciones con etiqueta explícita**. En 284 de ellas hay al menos tres ejemplos nuevos de entrenamiento. Entre las de mayor cobertura figuran identidad del asistente (29), retos amistosos (27), saludos (26), calor en casa (24), despedidas (22) y preferencias de comida (21). Hay 1.561 familias en el corte completo.

## BPE, vocabulario y estilo

El corpus ocupa **1,345 MB** y tiene **230.374 tokens BPE** con `finewiki_1gb_8192.bpe` y la plantilla conversacional real. El recuento incluye 73.386 tokens de usuario, 130.567 de asistente y 26.421 de estructura. Los cuerpos incluyen el espaciado de la plantilla. Se observan 4.704 IDs BPE distintos, incluidos los delimitadores. El vocabulario léxico observado es de 6.102 formas en los mensajes de usuario y 9.956 en los de asistente.

| Medida | Resultado |
|---|---:|
| Media y mediana BPE por conversación | 80,75 y 70 |
| P90, P95, P99, máximo BPE | 124, 132, 156, 203 |
| Conversaciones dentro de 256 tokens | 2.853 de 2.853 |
| Uno, dos y tres intercambios | 1.913, 805 y 135 |
| Media y mediana de palabras por respuesta | 20,10 y 21 |
| P90, P95, P99, máximo de palabras por respuesta | 25, 27, 29, 32 |
| Respuestas de 5 a 35 palabras | 3.919 de 3.928 |
| Respuestas nuevas de 5 a 35 palabras | 2.478 de 2.478 |

El repertorio de búsqueda registró **583 apariciones de 34 formas malsonantes en 573 respuestas** (14,6 %). Entre las respuestas nuevas la frecuencia fue 451 de 2.478 (18,2 %), frente a 122 de 1.450 en el piloto (8,4 %). Las formas más frecuentes fueron «puto» (202), «puta» (116), «cabrón» (56), «mierda» (34), «coño» (29), «joder» (24), «cojones» (14) y «hostia» (12). El recuento mide formas léxicas e incluye sus usos como intensificadores, citas o insultos. En un bloque de sarcasmo y pique, la revisión reescribió 41 respuestas para variar vocabulario y ritmo. En ese bloque, «puto» y «puta» bajaron de 201 a 161 apariciones. En el conjunto las dos formas todavía representan el 54,5 % de las apariciones registradas.

Se detectaron **cero duplicados normalizados, cero pares por encima del umbral de similitud, cero familias cruzadas y cero primeras preguntas normalizadas compartidas entre splits**. Tampoco se detectaron respuestas completas repetidas. Se observaron 16 aperturas de tres palabras con tres o más apariciones, encabezadas por «por lo menos» (5). El cribado compara Jaccard de trigramas (0,78 para diálogos completos y 0,86 para prompts iniciales de al menos siete palabras), y verifica textos iniciales exactos tras plegar mayúsculas, acentos y puntuación.

### Muestras de las conversaciones nuevas

| Categoría | Usuario | Asistente |
|---|---|---|
| Cotidiana | «Hay 29 grados en el dormitorio. ¿Por qué con el ventilador me da gustito pero el termómetro ni se inmuta?» | «Porque mueve el aire sobre tu piel y te ayuda a perder calor. El aire de la habitación sigue caliente. El cacharro refresca al inquilino, no al piso.» |
| Sarcasmo | «Tu chiste parece generado por una freidora vacía.» | «Sí, y aun así lo has dejado reposar en tu cabeza antes de venir a quejarte. Échale una patata y lo intentamos otra vez.» |
| Útil | «Tengo media tableta de chocolate y quiero darle la mitad de eso a mi hermana.» | «Le toca un cuarto de la tableta original. Cortas la mitad en dos y dejáis la discusión para la última onza.» |
| Tecnología | «Tengo jugadores con una puntuación de cero que desaparecen al importar.» | «Comprueba si tu código trata cero como vacío. Tienes que distinguir un valor válido de un campo ausente.» |
| Absurdo | «Un fantasma quiere opositar a portero y atraviesa el torno sin fichar.» | «O lo pones a saludar desde el otro lado o le das una cinta de presencia. A ver cómo justifica pasar de largo todo el turno.» |
| Pique | «Las patatas del plato del otro saben mejor. Defiendo el principio.» | «Saben a patata y a delito minúsculo. Pide un plato para compartir antes de que te pille ejerciendo de gaviota.» |
| Emociones | «Me han aceptado en un curso que quería y ahora tengo miedo de no dar la talla.» | «Tiene sentido que te dé vértigo. El primer día vas a empezar, no a demostrar que lo aprendiste antes de llegar.» |

## Evaluación de la generalización

El [archivo de evaluación](../tests/data/custom_chat_eval_v30/generalizacion.jsonl) contiene **60 casos**, 12 de cada tipo, con una respuesta de referencia y un criterio de corrección por caso.

| Tipo | Qué mide |
|---|---|
| `seen` | Respuesta a un prompt literal del train identificado por ID. Es el control de memorización. |
| `paraphrase` | Misma intención y necesidad de información, formuladas de una manera inédita. |
| `related` | Concepto conocido en una situación nueva. La condición añadida cambia qué respuesta es adecuada. |
| `novel` | Situación redactada aparte, con intención sin etiqueta correspondiente en el corpus y sin ancla de entrenamiento. |
| `context` | Retención de detalles y sustitución de valores cuando el usuario corrige la información. |

La primera comparación reproduce la pregunta del piso a 30 grados y reserva «Hace muchísimo calor en mi casa» para el grupo de reformulaciones. El caso relacionado pide decidir si conviene abrir al patio cuando el aire de fuera sigue más caliente. En el caso multiturno, el modelo debe recordar qué ventana da al patio y cuál a la calle con obras.

El evaluador carga el corpus completo antes de publicar. Comprueba que las anclas pertenezcan a train y que sus intenciones coincidan. Comprueba que los mensajes reservados y sus referencias carezcan de coincidencias exactas normalizadas con el corpus y que los casos completos quepan en 256 tokens. Los controles literales recuperan el material de train deliberadamente. El archivo final usa `prompt` más `reference` y se guarda fuera de los tres splits del corpus.

El caso más largo ocupa 164 tokens con la referencia incluida. La pérdida de entrenamiento de alrededor de 0,71, la de validación de alrededor de 6,07 y el fallo descrito ante una reformulación son compatibles con sobreajuste al piloto. La ampliación aporta más formulaciones y contextos. El resultado en un checkpoint queda por medir con el conjunto de evaluación.

Para medir generalización, ejecutar las mismas configuraciones de decodificación en los cinco grupos y comparar cada respuesta con su criterio. Una escala de 0, 1 y 2 distingue una salida irrelevante o contradictoria, una respuesta parcial y una que cumple el criterio. Registrar estilo por separado de la exactitud. En contexto, reproducir el histórico completo del campo `prompt` antes de generar la última respuesta. La brecha de puntuación entre `seen` y `paraphrase` mide la sensibilidad a la reformulación. Comparar también `related` y `context` para detectar fallos al aplicar restricciones nuevas. Los casos son diagnósticos y sus puntuaciones dependerán del checkpoint y de la decodificación.

## Reproducción

Comandos PowerShell desde la raíz del proyecto.

```powershell
cmake -S .\tools\custom_chat -B .\build-custom-chat-v30 -G 'Visual Studio 17 2022' -A x64
cmake --build .\build-custom-chat-v30 --config Release --parallel 4 --target custom_chat_pipeline
ctest --test-dir .\build-custom-chat-v30 -C Release --output-on-failure

$exe = '.\build-custom-chat-v30\Release\custom_chat_pipeline.exe'
$pilot = '.\tests\data\custom_chat_sources\pilot'
$extra = '.\tests\data\custom_chat_sources\v30'
$bpe = '.\build-json-cuda\Release\finewiki_1gb_8192.bpe'
& $exe --extend $pilot $extra $bpe

$replica = ".\build-custom-chat-v30\replica-$([guid]::NewGuid().ToString('N'))"
& $exe --extend $pilot $extra $bpe snapshot $replica
if ($LASTEXITCODE -ne 0) { throw 'Falló la auditoría o publicación del corpus' }

$cases = '.\tests\data\custom_chat_eval_sources\v30\01-comparacion.eval'
& $exe --evaluate $pilot $extra $bpe $cases "$replica-eval.jsonl"
if ($LASTEXITCODE -ne 0) { throw 'Falló la evaluación de solapamiento' }
```

Para retomar, conservar los lotes aceptados y agregar archivos nuevos con nombres únicos, asignando familias y splits antes de redactar. Auditar los lotes juntos. Para reproducir un corte después de agregar más archivos, copiar únicamente los lotes que enumera su manifiesto a un directorio nuevo y comprobar sus SHA-256. Repetir el control de evaluación contra cada nueva versión del corpus para mantener reservadas sus preguntas. El modo `snapshot` publica un corte parcial en un directorio nuevo. El perfil `v30` exige las 30.000 conversaciones, el reparto 27.000/1.500/1.500 y las siete cuotas temáticas completas.

```powershell
# Cuando se alcancen y validen las cuotas.
& $exe --extend $pilot $extra $bpe v30 '.\tests\data\custom_chat_v30'
```

## Alcance de los controles

- CTest pasó 1/1. Se comprobaron escape JSON, UTF-8, delimitación, roles, etiquetas y similitud.
- El lector nativo aceptó 2.853 de 2.853 registros. El DataLoader en contexto 256 produjo 2.853 ventanas y 137.348 objetivos `assistant-only`, distribuidos en 124.523 de train, 6.362 de validation y 6.463 de test. Se comprobó el desplazamiento de objetivos y que el padding quedara enmascarado.
- Una validación independiente de UTF-8 y JSON comprobó roles, IDs, splits, familias y los controles literales y reservados de evaluación. Confirmó que las filas del piloto se preservan byte a byte.
- Una segunda publicación reprodujo los tres corpus y la evaluación con los mismos SHA-256. Los controles negativos rechazaron duplicados, fugas de familia y de primera pregunta, anclas ausentes, intenciones de ancla incompatibles, casos supuestamente inéditos ya presentes y una entrega incompleta con el perfil `v30`.
- Hubo revisión editorial por lote, muestreo de las siete categorías y una revisión cruzada de 12 diálogos en los tres splits por un agente distinto de sus autores. Se revisaron naturalidad, exactitud, intensidad y retención de información.

Los controles automáticos son exactitud normalizada y similitud léxica, más la separación de las familias declaradas. Las paráfrasis profundas y los escenarios equivalentes etiquetados con otros nombres requieren revisión editorial. La etiqueta `novel` indica situación nueva respecto al material inspeccionado y a sus etiquetas, no una garantía de novedad semántica absoluta. La evaluación tiene 12 casos por tipo y sirve para comparar comportamientos concretos. Para conclusiones amplias conviene ampliarla con más intenciones, hablantes y longitudes.

En la siguiente tanda, reforzar prioritariamente las preguntas útiles y el sarcasmo para acercar las proporciones al objetivo, además de diálogos de tres o más intercambios. De los nuevos diálogos, 590 tienen dos o más intercambios y 35 llegan a tres. También conviene bajar la dependencia de los dos tacos más frecuentes y redactar más réplicas situacionales en registros regionales distintos.

Se validaron formatos, tokenización y batches en CPU. El estado de generalización del modelo permanece por medir hasta ejecutar inferencia con un checkpoint. Durante la ampliación no se entrenó ningún modelo.
