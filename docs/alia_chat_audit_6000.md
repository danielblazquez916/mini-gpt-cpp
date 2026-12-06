# Auditoría conversacional de ALIA a 6.000 pasos

La prueba controlada demuestra que el checkpoint utiliza la pregunta para predecir la respuesta original. La pregunta correcta obtiene menor pérdida que otra pregunta de igual longitud en **509 de 512 pares**. Este resultado mide condicionamiento con teacher forcing. La generación autónoma exige recuperar el tema y mantenerlo después de cada token que el propio modelo elige.

## Punto de partida y fases

1. Verifiqué los archivos guardados, las huellas, la configuración de CMake y la arquitectura. Reproduje la validación usando el manifiesto original.
2. Comprobé el prefijo de entrenamiento e inferencia con datos de ALIA y casos calculables a mano. Añadí pruebas de texto, IDs, desplazamiento, máscaras y packing.
3. Comparé cuatro condiciones emparejadas de validación en CUDA y medí el contenido del dataset cargado con la selección guardada.
4. Aislé Fish Audio en la salida opcional de `gpt_chat`. Validé la ruta de texto, el transporte simulado y una síntesis real en streaming.

El checkpoint, AdamW, metadatos y BPE están en `build-alia-sft/Release`. CMake confirma Visual Studio 17 2022 x64, CUDA 13.5 y Parquet activado. El modelo decoder-only usa embeddings aprendidos de token y de posición, ocho bloques pre-LayerNorm con atención causal y MLP GELU, residuales, LayerNorm final y proyección al vocabulario. Tiene 49.992.960 parámetros, dimensión 640, 10 cabezas de 64, MLP 2.560 y máximo de 256 posiciones. El BPE byte-level tiene 8.192 entradas.

Los metadatos y el optimizador cargado confirman 6.000 actualizaciones, LR 0,0003, clipping 1, FP32 optimizado, cuatro ventanas por microbatch, acumulación 8, packing, semilla 42 y `assistant-only=0`. El solapamiento efectivo es 128 y el agrupamiento por longitud está desactivado. Se registraron 47.995 microbatches. El último grupo de la primera época tuvo tres microbatches, lo que explica la diferencia con 48.000. El código pondera cada microbatch por su fracción de objetivos supervisados y ejecuta AdamW al terminar el grupo.

La cabecera de AdamW confirma beta₁ 0,9, beta₂ 0,999, epsilon 1e-8 y weight decay 0,01. Antes y después de las pruebas coincidieron los SHA-256 del modelo, AdamW, estado de datos, tokenizer y manifiesto.

El estado registra **46.553.507 posiciones reales procesadas** y **26.074.659 objetivos supervisados**, con cursor 13.920 en la segunda época. Los 2106,816110 tokens/s y el training loss 3,899906 proceden del entrenamiento comunicado. La validación de solo lectura reprodujo loss **3,875025035** y perplejidad **48,183902740** con el manifiesto distribuido de 256 ventanas, 256 conversaciones y las 10 regiones.

## Formato y hallazgos

`mini-gpt-chat-v1` emite 256 para `<|user|>`, 257 para `<|assistant|>`, 258 para `<|eot|>` y 259 para `<|end|>`. En conversaciones ALIA no hay BOS. Se codifica cada cuerpo como un espacio, el texto original y un espacio final. A cada EOT le sigue LF, ID 10. El END marca el final del diálogo completo. Si se usa un system, se escribe con el marcador de usuario y el prefijo literal `[system]\n`. El ALIA seleccionado contiene roles de usuario y asistente.

Ejemplo de validación con el BPE del checkpoint. Entrenamiento e inferencia coinciden byte a byte y token a token hasta el marcador del asistente.

```text
<|user|> ¿Qué es una proposición condicional en lógica y cómo se representa simbólicamente? <|eot|>
<|assistant|>
```

Prefijo en IDs `256 7129 350 1754 5070 2534 2848 506 1935 1320 262 7934 1799 434 258 10 257`. Los primeros seis IDs del cuerpo original del asistente son `5162 350 1754 5070 800 1129`. Los IDs completos se encuentran en el registro de la evaluación. La generación comienza con los logits en la última posición del prefijo, que contiene 257. El evaluador verificó esta equivalencia en los 1.649 primeros pares de validación.

En un segundo registro real, el prefijo de inferencia termina en el mismo 257 de la sesión completa.

```text
<|user|> ¿Cuál es la capital de Amazonas Colombia? <|eot|>
<|assistant|> La capital es Leticia <|eot|>
<|end|>
```

IDs completos `256 6241 3261 917 2053 526 269 284 5865 1081 258 10 257 1208 3261 334 282 1638 2075 262 258 10 259`. Los primeros 13 son el prefijo que recibe `gpt_chat`. [Registro de ambas serializaciones](../build-alia-chat-audit/alia-6000-formato.log)

**Discrepancia corregida en diagnóstico de inferencia.** `gpt_chat --expected` codificaba el texto de referencia sin los espacios del cuerpo de entrenamiento. Esto podía cambiar IDs y puntuaciones. Ahora comparte el codificador del cuerpo del asistente. La generación libre ya comenzaba con el prefijo correcto. El cambio es compatible con los pesos y el BPE guardados.

La sesión retiene los IDs que generó el modelo. EOT cierra la respuesta y END reinicia el historial. Al alcanzar `--max-tokens`, la aplicación añade un cierre de turno y LF para continuar en la terminal. El texto visto por TTS se normaliza sobre una copia. El contexto se recorta por la izquierda a 256 y las posiciones vuelven a comenzar dentro de la ventana, como en entrenamiento. Un cierre forzado por límite puede quedar en medio del cuerpo y su historia conserva la segmentación generada. Con el valor predeterminado de 16 tokens, una respuesta de longitud típica de ALIA queda muy incompleta.

## Etiquetas, packing y pérdida

El DataLoader usa `target[i] = tokens[i+1]` y toma la máscara del objetivo. La primera posición de cada conversación solo puede ser entrada. La máscara con ambos roles activos supervisa todos los objetivos válidos incluidos los tokens especiales que tienen contexto previo. Con `assistant-only`, el cuerpo del asistente y su EOT se supervisan, junto con END. Los roles y el contexto del usuario o sistema siguen en la entrada.

| Medida del manifiesto | Recuento | Causa |
|---|---:|---|
| Ventanas | 256 | Selección distribuida guardada |
| Posiciones totales | 65.536 | 256 ventanas × 256 |
| Objetivos supervisados | 36.866 | Próximo token válido y todavía sin supervisar |
| Excluidas por solapamiento | 16.384 | 128 ventanas posteriores × 128 |
| Excluidas por padding | 12.286 | Posiciones más allá del final real de la ventana |
| Excluidas totales | 28.670 | Solapamiento más padding |

Las posiciones excluidas por solapamiento se mantienen como contexto. La validación forma filas independientes con el manifiesto. El entrenamiento concatena filas cuando el packing reduce almacenamiento, conserva objetivos y máscaras, reinicia posiciones en cada segmento y limita atención causal al propio segmento. Su último objetivo sigue siendo el token final de la ventana de origen. La Cross-Entropy usa log-sum-exp estable y divide por el número de objetivos activos. La validación vuelve a ponderar los batches por ese número. No se identificó un error de esta ruta que obligue a descartar los pesos del paso 6.000.

## Dependencia de la pregunta

La prueba usa el primer par de cada conversación de validación. De 1.649 pares, 823 exceden la ventana y cuatro carecieron de pregunta alternativa de la misma longitud y otro grupo. Se seleccionaron 512 de los 822 elegibles con semilla 42. Se evalúa exactamente el mismo cuerpo completo del asistente, con los espacios de la plantilla y fuera del EOT. En cada fila se conservan los IDs estructurales, las posiciones, los 58.547 objetivos agregados y el mismo largo de contexto por par. La alternativa se eligió al azar de otro grupo con igual número de tokens de pregunta.

La condición sin semántica reemplaza la pregunta por el byte 32 repetido, manteniendo las posiciones del resto. Es un control posicional con un patrón artificial. La condición desordenada permuta los IDs de la pregunta y conserva su multiconjunto. La selección favorece primeros pares que caben y el resultado se refiere a ese subconjunto. No mide la recuperación de información de turnos lejanos o diálogos por encima de 256.

| Escenario | Pérdida por par | Pérdida ponderada por tokens | Perplejidad ponderada |
|---|---:|---:|---:|
| A · pregunta correcta | 3,883284 | 3,886246 | 48,7276 |
| B · pregunta alternativa | 4,396429 | 4,193718 | 66,2687 |
| C · espacios sin semántica | 4,405221 | 4,231183 | 68,7986 |
| D · IDs perturbados | 4,098381 | 4,012741 | 55,2983 |

La pérdida por par da el mismo peso a cada conversación. La perplejidad ponderada se calcula exponenciando la media sobre tokens. En el primer caso, el cálculo independiente de Cross-Entropy en CPU sobre los mismos logits coincidió con CUDA dentro de `8,32e-8`. Repetí las cuatro condiciones de ese caso con el motor CUDA de referencia, que usa `gpt_chat`. La máxima diferencia de pérdida frente a FP32 optimizado fue `2,39e-7`.

| Cambio frente a A | Δ medio | Δ relativo | Mediana | Desv. estándar | IC 95 % emparejado | A gana |
|---|---:|---:|---:|---:|---|---:|
| B − A | +0,513144 | +13,21 % | 0,318642 | 0,574113 | [0,463414; 0,562874] | 99,41 % |
| C − A | +0,521937 | +13,44 % | 0,365044 | 0,505707 | [0,478132; 0,565741] | 99,41 % |
| D − A | +0,215097 | +5,54 % | 0,106272 | 0,350775 | [0,184713; 0,245481] | 94,14 % |

El intervalo usa la desviación de las diferencias emparejadas y la aproximación normal para 512 pares. Son comparaciones de sensibilidad a la pregunta, y el cambio de palabras puede incluir señales léxicas directas. Por ejemplo, al preguntar qué actor encarna al diablo en *Lucifer*, evaluar la respuesta «Tom Ellis encarna al diablo en la serie Lucifer» con una pregunta ajena sobre vectores encarece la pérdida 3,479 nats por token. En el otro extremo, un ejemplo de trivia histórica de Chile puntúa 0,055 mejor con una pregunta ajena sobre el Taj Mahal. Un caso cercano al empate pide el diseñador de una alfombra art déco y su respuesta de referencia empieza hablando de tapices medievales. La pérdida comparativa refleja también la calidad de esas referencias. Los 512 pares, conteos y puntuaciones están en el [CSV reproducible](../build-alia-chat-audit/alia-6000-dependencia.csv).

### Generación libre

El mismo checkpoint, en modo chat y greedy con hasta 40 tokens, produjo estos comienzos.

| Pregunta | Comienzo generado | Observación |
|---|---|---|
| ¿Qué es una GPU? | «Una GPU es un dispositivo utilizado para medir la señal humanidad…» | Recupera el término GPU y propone una función incorrecta. |
| Tengo huevos y pan. Dime una cena rápida. | «En el contexto de la cera del ceño, la ceña es…» | Pierde el tema desde el comienzo. |
| ¿Cuánto es dos más dos? | «En el primer lugar, los más utilizados son dos más comunes en inglés…» | Repite palabras de la entrada sin resolver la pregunta. |

En la tercera, `--expected "Cuatro."` puntuó los cuatro IDs del cuerpo entrenado `32 786 782 548`, con pérdida 4,164091. Solo el espacio inicial apareció primero en el ranking. El fallo semántico aparece antes de alcanzar el límite de 40 tokens.

## Perfil de ALIA conservado en el checkpoint

Se cargaron los cuatro Parquet, con 713.619 filas y 133.713 etiquetadas `es`. Coincidió la huella de la selección guardada, `38596506d38cdc5a`. El preset ya aplicado antes del entrenamiento apartó 68.119 filas de la tarea matemática, 24.560 de otras tareas, 805 por señales matemáticas residuales y 7.244 por primera pregunta normalizada duplicada. No hubo rechazos por estructura en la selección. Quedaron 32.985 conversaciones, con 29.687 de train y 1.649 en cada split reservado. Son 23.521 pares únicos de turno simple y 9.464 diálogos multiturno. Hay 57.463 mensajes por rol, 56.716 textos de usuario únicos y 57.217 respuestas únicas tras normalizar. El agrupamiento mantiene juntos los 32.327 grupos de conversaciones que comparten texto sustantivo. La protección cubre coincidencias normalizadas y deja las paráfrasis fuera del cribado léxico.

| Serie real con el BPE entrenado | Tokens | Media | Mediana | P90 | P95 | P99 | Máximo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cuerpo del usuario | 8.684.023 | 151,12 | 20 | 106 | 341 | 2.778 | 47.256 |
| Cuerpo del asistente | 17.938.260 | 312,17 | 180 | 726 | 939 | 1.596 | 15.848 |
| Diálogo con estructura | 27.000.046 | 818,56 | 419 | 1.640 | 2.771 | 7.526 | 48.144 |

El **72,98 %** de los diálogos no cabe completo en una ventana de 256. Hay 3.378 mensajes de usuario de más de 256 tokens y 3.375 diálogos con al menos uno de esos mensajes. Hay 21.088 respuestas de más de 256 y 2.199 de más de 1.024 tokens. El DataLoader conserva las secuencias largas por ventanas y los objetivos se supervisan una vez. En las ventanas tardías el campo receptivo puede haber perdido parte o toda la pregunta original. Esta distribución dedica mucho cómputo a continuar respuestas largas en ausencia del comienzo del diálogo.

| Fuente retenida | Conversaciones |
|---|---:|
| wildchat-curated-deepseekv3-es-2602 | 14.718 |
| fineweb-edu_qa | 11.422 |
| mentor-es | 2.812 |
| aya-dataset | 2.091 |
| mturn-plus5 | 1.942 |

Las etiquetas de tarea cuentan 16.809 `chat`, 11.422 `qa`, 1.942 `multi-turn`, 1.914 `context-free_qa`, 664 `brainstorming` y 234 `generation`. El volumen de los dos orígenes principales y las formulaciones de pregunta-respuesta educativa indican que el material mezcla diálogo y supervisión de estilo documental. Los nombres de origen permiten identificar colecciones curadas o estructuradas. La proporción exacta de turnos generados por modelos requeriría procedencia por turno.

Se contaron en el texto de las respuestas 31.178 con indicadores Markdown, 3.761 con bloques de código, 1.541 con marcas LaTeX y 1.258 que abren con fórmulas como «Claro» o «Por supuesto». La marca inglesa orientativa, basada en combinaciones de palabras funcionales y excluyendo bloques de código, apareció en 461 respuestas. Puede corresponder a citas, traducciones o contenido técnico. Todo el subconjunto tiene etiqueta `es`. La muestra de lectura contiene español fluido, preguntas educativas largas, instrucciones, literales en inglés y referencias fuera de tema. La corrección semántica y lingüística global no se infiere de esos contadores.

| Indicador temático por palabras del usuario | Conversaciones |
|---|---:|
| Cultura general | 7.215 |
| Seguimiento de instrucciones | 2.440 |
| Programación | 1.911 |
| Cotidianas | 1.535 |
| Razonamiento | 1.495 |
| Historia | 1.307 |
| Ciencias | 1.227 |
| Escritura creativa y referencias literarias | 1.189 |
| Matemáticas residuales o sencillas | 912 |
| Saludos y presentaciones | 500 |
| Personales | 304 |
| Humor | 130 |
| Sin coincidencia | 18.408 |

La clasificación solapa temas y depende de coincidencias léxicas. Por ejemplo, «¿Quién es el autor del cuento La caída de la Casa Usher?» dispara la señal literaria aunque la petición es de cultura general. El perfil captura la distribución y los candidatos que conviene inspeccionar. El formato y la longitud se midieron de forma exacta. [Registro del perfil y muestras](../build-alia-chat-audit/alia-6000-perfil-dataset.log)

| Caso real | Pregunta o petición | Rasgo de la respuesta esperada |
|---|---|---|
| Cotidiana | «¿Qué comida me recomiendas para un cumpleaños?» | Sugiere pizza, pollo asado o ensalada de patata. |
| Ciencia | «¿Qué velocidad se necesita para escapar completamente de la gravedad de la Tierra?» | Da una cifra aproximada en km/h y millas por hora. |
| Historia | Resumir en 60 palabras la evolución histórica de la moneda en España. | Enumera etapas y monedas, con cursivas Markdown. |
| Matemáticas básicas | Estimar el ahorro anual a partir de sueldo, gastos y porcentaje. | Plantea y desarrolla el cálculo. |
| Programación | «¿Qué es un puntero a una función en C y cómo se declara?» | Explica el concepto y presenta la sintaxis. |
| Razonamiento | Comparar cadenas montañosas de Estados Unidos por su edad geológica. | Enumera y compara grupos. |
| Seguimiento de instrucciones | Reescribir en tercera persona una presentación de empresa. | Entrega una versión con encabezado Markdown. |
| Creativa | Parodiar el inicio de Don Quijote con Pizza Planet y un vendedor de sartenes. | Imita el arranque y conserva las sustituciones pedidas. |
| Humor | Explicar un chiste sobre espaguetis, salsa y una albóndiga. | Desarrolla una interpretación de la broma. |
| Saludos e identidad | «Hola Hola como estas? Eres el modelo más reciente de OpenAi?» | La referencia afirma «Soy **GPT-4o**». Es una etiqueta de identidad ajena a Mini GPT dentro de la selección. |

La respuesta art déco fuera de tema y la identificación como GPT-4o son problemas concretos de calidad del dato. El perfil no mostró un ejemplo personal breve de validación con el criterio de longitud aplicado a las muestras. Su recuento procede del texto de todos los turnos.

## Fish Audio

`gpt_chat` finaliza y archiva cada respuesta antes de sintetizarla. El proveedor de voz depende de una interfaz de transporte HTTP y la reproducción de una interfaz PCM. Windows usa WinHTTP para TLS y `waveOut` para reproducir con una cola ordenada. Son bibliotecas del sistema, disponibles sin incorporar SDKs de terceros.

La integración usa el POST HTTPS `/v1/tts`, autenticación Bearer, `reference_id` y PCM mono de 16 bits a 24 kHz. Acepta `s2.1-pro-free` por defecto, `s2.1-pro`, `s2-pro` y `drama-3`. El modo streaming consume los bytes HTTP a medida que llegan y puede reproducir antes de recibir el último bloque. Envía una petición por respuesta completa. La clave vive en `FISH_AUDIO_API_KEY`, se incorpora a la cabecera de la petición y las redirecciones se bloquean. [API oficial](https://docs.fish.audio/api-reference/endpoint/openapi-v1/text-to-speech) · [Streaming HTTP oficial](https://docs.fish.audio/features/realtime-streaming)

`--fish-model drama-3 --fish-tag '[crying]'` añade una indicación manual al principio del texto para voz, después de la limpieza habitual. Admite instrucciones libres entre corchetes. Si se omite `--fish-tag`, se envía el texto preparado para voz sin etiquetas añadidas. El historial conserva los IDs originales generados por el modelo. [Guía de Drama 3](https://docs.fish.audio/features/text-to-speech/drama-3)

Con TTS desactivado se usa la ruta tradicional de texto. Con `--tts fish`, `gpt_chat` asciende desde la ubicación real del ejecutable hasta encontrar la raíz de Mini GPT, identificada por `CMakeLists.txt` e `include/mini_gpt/gpt.hpp`. Lee `FISH_AUDIO_API_KEY` exclusivamente del `.env` de esa raíz. Puedes mover juntos el proyecto y sus binarios y ejecutarlos desde cualquier directorio de trabajo. Usa la voz pública Javier por defecto y acepta otra mediante `--fish-voice-id`. Con TTS activo se oculta la respuesta salvo `--tts-show-text`, se eliminan etiquetas de control y se adaptan Markdown, bloques de código y fórmulas para lectura. Las peticiones vacías se omiten. Un fallo de credenciales, HTTP, red, PCM o dispositivo devuelve la sesión a modo texto sin perder el historial. Los tiempos de generación, primer audio, síntesis, inicio de reproducción y total se informan por separado. El inicio de reproducción se mide al encolar el primer bloque al dispositivo.

Las pruebas de transporte y audio simulado cubren el contrato JSON, errores 401/402/429/503, redirecciones, MIME incorrecto, PCM truncado, orden y conservación de los bytes y arranque antes del último bloque. Con el checkpoint real, la salida de `--tts off` fue idéntica al modo predeterminado. Una sesión con Fish activado y sin clave dio dos respuestas de texto y mantuvo la conversación.

La prueba real usó la clave de `.env` en el entorno del proceso y la voz pública Javier, con `s2.1-pro-free`, `--tts-streaming` y una respuesta de prueba de hasta 20 tokens. La aplicación recibió PCM y completó la reproducción según Windows, con la salida `asistente> [audio]`. En esa ejecución, la generación tardó **1,10 s**, el primer audio llegó **2,14 s** después de iniciar la petición y se encoló el primer bloque a **3,31 s** desde el inicio del turno. La recepción completa tardó **6,82 s** desde la petición y el turno completo **9,25 s**. Son tiempos de una ejecución. El indicador de Windows confirma la entrega al dispositivo de salida. [Voz Javier en Fish Audio](https://fish.audio/m/b8623413606443d5b15cdb4c35ad3c9a/)

## Archivos y pruebas

| Archivos | Motivo |
|---|---|
| `include/mini_gpt/conversation.hpp`, `src/conversation.cpp` | Compartir el prefijo, el cuerpo del asistente y el cierre de turno. |
| `apps/gpt_chat.cpp` | Corregir `--expected` e integrar la voz de forma opcional tras archivar la respuesta. |
| `apps/conversation_audit.cpp` | Evaluación reproducible, salida CSV y perfil de ALIA. |
| `include/mini_gpt/conversation_dataset.hpp`, `src/parquet_dataset.cpp` | Conservar el recuento de procedencia para el informe, con la misma huella de datos. |
| `include/mini_gpt/tts.hpp`, `src/tts.cpp`, `src/tts_platform.cpp` | Separar síntesis, transporte, saneamiento de texto y reproducción. |
| `tests/chat_audit_tests.cpp`, `CMakeLists.txt` | Verificación manual de IDs, máscaras, packing, CE y TTS simulado, y compilación de las herramientas. |

Las suites completas de CTest en Release pasaron **33/33 en CPU** y **36/36 en CUDA**. Incluyen pruebas de atención causal, aislamiento de segmentos empaquetados, equivalencia de acumulación, optimizador, validación, reanudación y los nuevos casos. Los únicos pasos de entrenamiento ejecutados por las pruebas fueron los de sus fixtures desechables. Las evaluaciones del checkpoint real fueron de solo lectura.

## Reproducción en PowerShell

Desde la raíz del proyecto.

```powershell
cmake -S . -B build-alia-chat-audit -G 'Visual Studio 17 2022' -A x64 -DMINI_GPT_ENABLE_CUDA=ON -DMINI_GPT_ENABLE_PARQUET=ON
cmake --build build-alia-chat-audit --config Release --parallel 4
ctest --test-dir build-alia-chat-audit -C Release --output-on-failure

$bin = '.\build-alia-chat-audit\Release'
$ckpt = '.\build-alia-sft\Release'
$model = "$ckpt\alia_sft_fp32_step6000.bin"
$bpe = "$ckpt\alia_sft_es_8192.bpe"

& "$bin\gpt_train.exe" --resume $model --optimizer "$ckpt\alia_sft_fp32_step6000_adamw.bin" --eval-only

$csv = ".\build-alia-chat-audit\dependencia-6000-$([guid]::NewGuid().ToString('N')).csv"
& "$bin\conversation_audit.exe" --model $model --samples 512 --seed 42 --dataset-stats --output $csv

# Chat tradicional
& "$bin\gpt_chat.exe" --model $model --tokenizer $bpe --mode chat --max-tokens 80 --tts off

# Chat con voz. Lee FISH_AUDIO_API_KEY del .env de la raíz.
& "$bin\gpt_chat.exe" --model $model --tokenizer $bpe --mode chat --max-tokens 80 `
  --tts fish --fish-model s2.1-pro-free
```

## Decisión sobre continuar

Conservaría el checkpoint de 6.000 pasos. El manifiesto reproduce la validación y el test emparejado encuentra una dependencia fuerte de la pregunta. La pérdida original y la caída observada son compatibles con un entrenamiento funcional. La discrepancia corregida afectaba solo al diagnóstico `--expected`.

Antes de comprometer otras 6.000 actualizaciones con la misma mezcla, mediría generación libre en un conjunto fijo de preguntas breves, reformulaciones inéditas y seguimientos. El dataset observado favorece respuestas largas, educativa o técnicamente densas, con Markdown frecuente. Un modelo de este tamaño y contexto tiene muy pocas ventanas que contienen diálogos completos y un objetivo autoregresivo repartido entre ambos roles. Una etapa posterior desde estos pesos, con respuestas más breves y referencias revisadas y supervisión del asistente, permitiría probar si el fallo dominante es la adecuación del objetivo y del corpus al chat corto. Continuar hasta 12.000 puede mejorar el modelo, pero la medición actual de pérdida no permite predecir la coherencia de esa continuación.
