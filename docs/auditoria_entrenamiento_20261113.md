# Auditoría del entrenamiento conversacional — 13/11/2026

## Dictamen

La pérdida comunicada es reproducible y representa aprendizaje real de la distribución
de este dataset. No se ha encontrado un error de desplazamiento, máscara, denominador,
retropropagación o AdamW que explique una pérdida de aproximadamente 0,615.

Sí se confirma un problema importante de validez de la evaluación como medida de
generalización: **911 de las 1008 respuestas de validación (90,377 %) son idénticas,
byte a byte, a respuestas del entrenamiento**. Las preguntas/conversaciones e IDs
son distintos, pero las respuestas están fuertemente compartidas y el texto restante
es muy repetitivo. Una baja pérdida de continuación con historial correcto no
acredita capacidad de responder a una instrucción nueva.

Se reprodujeron y corrigieron tres defectos numéricos/de coherencia en casos límite.
Ninguno explica el resultado del checkpoint: sus métricas sobre los mismos logits y
datos permanecen iguales antes y después de las correcciones.

## Artefactos y procedimiento

Se auditaron, sin sobrescribirlos:

- `build-json-cuda/Release/chat_4m.bin` y `chat_4m_adamw.bin`.
- `build-json-cuda/Release/chat_4m.bin.data` y `tokenizer.bpe`.
- `tests/data/chat_train.jsonl` y `chat_validation.jsonl`.

Los archivos JSONL coinciden con los SHA-256 del manifiesto oficial archivado en
`build-json-cuda/hf-reference-validation/source.json`, revisión
`c2b887e207e2bb721c05aedd57cd50b636ffed83` de
[OysterCoreAI/SFT-General-Spanish-50K](https://huggingface.co/datasets/OysterCoreAI/SFT-General-Spanish-50K).
Se verificaron también las huellas de compatibilidad guardadas en el estado del
entrenamiento. Los SHA-256 antes/después de los seis archivos están en
`build-audit-results-20261113/inputs_before.json` e `inputs_after.json`: todos permanecen
idénticos. No se ejecutaron comandos de Git ni se tocaron sus archivos.

La evaluación se ejecutó dos veces, antes y después de corregir los casos límite,
sobre las **1008 conversaciones y 1951 ventanas de validación**. No se reentrenó el
modelo de 4,26 M. Los entrenamientos experimentales usaron modelos diminutos nuevos.

Configuración comprobada en el modelo/optimizador y metadatos:

| Campo | Valor |
| --- | ---: |
| Parámetros | 4264448 |
| Vocabulario | 2048 |
| Embedding / cabezas / bloques / MLP | 256 / 4 / 4 / 1024 |
| Batch / contexto de entrenamiento | 2 / 128 |
| Máxima posición del modelo | 256 |
| Pasos AdamW | 500 |
| Learning rate | 0,0003 |
| Weight decay | 0,01 |
| Beta1 / beta2 / epsilon | 0,9 / 0,999 / 1e-8 |
| Clipping de norma global | 1 |
| Máscara | assistant-only |

Los momentos guardados son finitos; el segundo momento es no negativo. Sus normas
son 0,224701976 y 0,000748552. Los valores exactos de configuración FP32 aparecen en
`checkpoint_after/metrics.csv`, sin confundirlos con sus redondeos decimales.

## Pérdida, máscaras y límites

Para cada posición `i` se predice exactamente `tokens[i+1]` a partir de los tokens
hasta `i`. Se verificaron los inputs, objetivos y máscaras del cargador contra una
enumeración independiente de mensajes y ventanas.

La pérdida implementa:

```text
N = suma(mask_i)
L = suma(mask_i * [-log p(target_i | contexto_hasta_i)]) / N
dL/dlogit_ij = mask_i * (p_ij - indicador[j == target_i]) / N
perplexity = exp(L)
```

La evaluación pondera cada pérdida de batch por **sus objetivos supervisados**;
no promedia perplejidades ni divide por padding o tokens de contexto excluidos.

`--assistant-only` funciona según su contrato:

- Supervisa todos los IDs del cuerpo del asistente, incluidos los espacios de la
  plantilla, su `<|eot|>` y el `<|end|>` final.
- Excluye sistema, usuario, encabezados de rol, separadores no supervisados y padding.
- Los delimitadores dentro de texto ordinario no se convierten en IDs de control.
- Cada objetivo supervisado de una conversación aparece exactamente una vez en su
  colección de ventanas; el solapamiento aporta contexto sin repetir la supervisión.
- No se concatenan conversaciones dentro de una secuencia. La atención es causal.
- Una máscara sin ningún objetivo supervisado provoca `invalid_argument` en pérdida
  y backward, en vez de devolver cero o dividir por cero.

Se reconstruyeron exactamente el orden del muestreador y los 500 batches de la primera
época. `training_cursor=1000` y `processed_tokens=113215` concuerdan con la traza.

| Posiciones del entrenamiento de 500 pasos | Cantidad |
| --- | ---: |
| Slots totales: 500 × 2 × 128 | 128000 |
| Objetivos que contribuyeron a la pérdida | **53827** |
| Slots excluidos | 74173 |
| Padding, incluido en los excluidos | 14785 |
| Tokens reales de contexto procesados | 113215 |
| Tokens reales excluidos, incluido solapamiento | 59388 |
| Supervisados por batch: mínimo / mediana / máximo | 11 / 107,5 / 172 |
| Supervisados por batch: media | 107,654 |
| Supervisados en el último batch | 161 |

`training_batches.csv` registra estos valores **para cada uno de los 500 batches**,
incluidos los objetivos EOT/END. La validación completa tiene 104248 objetivos:
102232 de texto y 2016 terminadores, exactamente un EOT y un END por conversación.
Hay 145480 slots excluidos, de los cuales 29317 son padding.

Las ventanas largas conservan aproximadamente medio contexto previo. En 24198
objetivos de texto de validación, la pregunta ya había quedado fuera de la ventana.
Esto es una limitación del contexto, no un desplazamiento erróneo: las continuaciones
siguen viendo texto correcto anterior de la propia respuesta. En esos objetivos la
pérdida es 0,436039.

## Reproducción de los resultados

El estado guardó `validation_cursor=20`. Evaluando las primeras 20 ventanas
(10 conversaciones, **998 objetivos**) se reproduce el resultado comunicado:

| Evaluación del checkpoint | Pérdida | Perplejidad |
| --- | ---: | ---: |
| Primeras 20 ventanas | **0,6149590777** | **1,849580909** |
| Toda la validación | **0,5962337125** | **1,815269084** |
| Modelo aleatorio equivalente, toda la validación | 7,644738803 | — |

El valor aleatorio está cerca de `ln(2048)=7,624619`, con la variación esperable de
logits aleatorios no uniformes. La precisión top-1 del checkpoint con historial
correcto es 90,0535 %.

La pérdida del último batch recalculada sobre el checkpoint es 0,568650837. No debe
igualarse a la training loss comunicada de 0,632869: el log de entrenamiento mide
ese batch **antes de AdamW**, mientras que el checkpoint contiene los pesos después
de su actualización. No se dispone del checkpoint del paso 499 para reconstruir
exactamente esa medición histórica previa.

El máximo error entre la pérdida CUDA del checkpoint y la referencia independiente
es **5,83e-8**. El máximo logit absoluto observado es **11,430917**. Las pérdidas de
validación antes y después de las correcciones coinciden en los resultados guardados.

## Características del dataset y capacidad de responder

Se verificó que no hay mezcla de IDs ni conversaciones completas idénticas entre los
archivos de entrenamiento y validación. Ese control no detecta respuestas compartidas
cuando la pregunta cambia.

| Propiedad medida | Resultado |
| --- | ---: |
| Conversaciones de entrenamiento / validación | 48397 / 1008 |
| Respuestas distintas en entrenamiento | **6734** |
| Respuestas de validación idénticas a alguna de entrenamiento | **911 / 1008** |
| Pérdida en respuestas compartidas | 0,560798111 |
| Pérdida en las 97 respuestas no idénticas | 1,054528479 |
| Cobertura de tokens de respuesta val. por 8-gramas de train | **99,993153 %** |
| Ocurrencias del sufijo final exacto más común en train | 44940 |
| Mayor token BPE, en bytes | 203 |
| Bytes medios por objetivo de texto de validación | 7,686947 |
| Mensajes system distintos en train | 1 |
| Conversaciones multiturno en train | 0 |
| Preguntas exactamente «hola» o «Hola» en train | 0 |
| Bytes de las preguntas: mínimo / media / máximo | 300 / 392,13 / 560 |

La coincidencia de respuestas se comprobó por igualdad de cadenas completas, no solo
por una huella. `answer_overlap.csv` conserva pares de IDs verificables; por ejemplo,
`sgs50k-000097` de validación comparte los 870 bytes de respuesta con
`sgs50k-000853` de entrenamiento. Las huellas de 8-gramas miden repetición aproximada
y no deben confundirse con el control exacto de respuestas.

La reutilización de respuestas y plantillas entre splits contamina la evaluación de
generalización, aunque las conversaciones completas no estén duplicadas. Incluso las
97 respuestas distintas conservan fragmentos de las mismas plantillas: su pérdida
no representa un holdout temático independiente.
Estos pares se buscan en todo el archivo de entrenamiento: no implican que el modelo
haya memorizado individualmente las 911 respuestas durante los 500 pasos. No se hizo
un reentrenamiento controlado con un dataset descontaminado para atribuir una fracción
exacta de la mejora a duplicados, plantillas, BPE o capacidad del modelo.

En una muestra reproducible de 32 conversaciones de validación, con 3285 objetivos:

| Intervención con las mismas posiciones supervisadas | Pérdida |
| --- | ---: |
| Historial correcto original | 0,640253 |
| Sustituir solo el texto de las preguntas por IDs `x` | 0,917138 |
| Sustituir el historial de texto del asistente por IDs `x` | 6,670127 |
| Corromper los objetivos supervisados, conservando los logits | 10,141356 |

El modelo sí utiliza parcialmente la pregunta; también depende fuertemente del
historial correcto de la respuesta. Esta última dependencia es normal en un modelo
autoregresivo evaluado con teacher forcing, pero aquí permite continuar plantillas
muy fáciles sin resolver bien una instrucción nueva.

No se está midiendo solo el aprendizaje de terminadores: la pérdida del texto es
0,607614 y la de EOT/END, que son solo el 1,93 % de los objetivos, es 0,019116.
Los primeros ocho tokens de cada respuesta tienen pérdida 0,863596; el resto, 0,585694.

Se reprodujo también el fallo cualitativo: ante «hola», la generación greedy empieza
con una sesión de estudio de 35 minutos. Preguntas nuevas que pedían «AZUL», `2+2`
o traducir `cat` no obtuvieron la respuesta exigida. El resultado se probó con y sin
el mensaje system exacto del dataset. `generations.txt` conserva los ocho casos y
la pérdida de continuaciones correctas esperadas, aproximadamente entre 7,70 y 9,20.
Esas NLL son medidas auxiliares de los IDs de continuación indicados, no un test de
corrección semántica ni una comparación normalizada por bytes entre tokenizadores.

La plantilla de `gpt_chat` coincide en IDs, espacios y delimitadores con la de
entrenamiento. Omitir `--system` introduce otra diferencia respecto al corpus, que
siempre lo incluye, pero añadirlo no corrige por sí solo la falta de generalización.
Además, el modelo permite 256 posiciones mientras que se entrenó con ventanas de
128: el uso de posiciones posteriores no ha sido validado por este entrenamiento.
Los fallos de las pruebas cortas ya aparecen dentro de las primeras 128 posiciones.

## Gradientes, AdamW y coherencia CPU/CUDA

Se ejecutaron comprobaciones adicionales a las suites existentes:

1. Cross-Entropy y todos sus gradientes frente a un oráculo C++ independiente,
   sin llamar a Softmax/pérdida/backward de producción. Vocabularios 3, 17 y 2048;
   logits positivos/negativos; máscaras completas, parciales y vacías.
2. Error máximo de pérdida aleatoria próximo a 1,06e-6 y de derivada, 6,04e-9.
3. **50 perturbaciones de diferencias finitas en los 25 tensores de parámetros** de
   un GPT pequeño de dos bloques. Incluye embeddings, posiciones, Q/K/V/O, ambas
   LayerNorm de cada bloque, MLP, normalización final y proyección de vocabulario.
   Se amplificaron los pesos para no aceptar trivialmente gradientes Q/K casi nulos.
   Error absoluto máximo CUDA: **1,61e-5**.
4. Acumulación de backward, limpieza exacta con `zero_grad`, norma independiente,
   clipping a un tercio de la norma y tres pasos AdamW frente a cálculos separados.
   Se comprobaron la corrección de sesgo, los momentos y weight decay desacoplado,
   incluido su descarte en los parámetros de normalización.
5. Comparación de todos los logits y gradientes CPU/CUDA de un bloque a dimensiones
   reales: batch 2, secuencia 128, embedding 256, 4 cabezas, MLP 1024, vocabulario 2048.
   Incluye 1869312 coordenadas de gradiente y 524288 logits, además de normas por
   grupo y los estados/pesos de las pruebas pequeñas. Mayor diferencia absoluta
   conjunta: **8,35e-7**.
6. Veinticuatro reutilizaciones de buffers de igual tamaño con logits y máscaras
   cambiantes; se verificaron resultados nuevos y gradientes enmascarados a cero.
7. Sobreajuste deliberado de un modelo diminuto nuevo con dos preguntas y respuestas
   distinguibles: pérdida **5,654376 → 0,030832 en 42 pasos**; generación correcta de
   «rojo» y «azul». La pequeña variación entre ejecuciones CUDA es compatible con
   las acumulaciones atómicas; no se exige identidad binaria independiente en GPU.

Estas pruebas respaldan las fórmulas y dimensiones auditadas. No constituyen una
prueba formal de todos los parámetros/entradas posibles ni permiten inspeccionar
los gradientes históricos de cada uno de los 500 pasos, que no fueron guardados.

## Defectos confirmados y correcciones

| Defecto reproducido antes de corregir | Corrección y regresión |
| --- | --- |
| Logits `[1e20,1e20,1e20]`: CE devolvía 0 en CPU y CUDA en vez de `ln(3)` | Calcular `log(sum_exp) + (max-target)` evitando sumar y restar primero el gran offset. No se cambió la normalización ni la derivada. |
| Continuación con logits `[-1000,0,0,0]`: NLL quedaba artificialmente en 690,7755 en vez de 1001,0986 | Calcular NLL directamente desde logits; conservar probabilidades FP32 solo para presentación/ranking. |
| `span` mutable retenido antes de AdamW: una escritura posterior podía perderse en CUDA; producto 2,7 en vez de 8,8 | Mantener el seguimiento del alias y actualizar su memoria CPU tras escrituras GPU. Separar modificaciones internas de exposición de referencias mutables. |
| Prueba CLI dependía de `tests/data/chat_test.jsonl`, ausente, y las otras rutas ya alojaban los datos reales | Aislar fixtures diminutos en `tests/fixtures/conversation_cli/` sin tocar los datasets del usuario. |

Los logs `regressions_cpu_before.log` y `regressions_cuda_before.log` conservan los
fallos previos. Las nuevas pruebas pasan después. El caso de grandes offsets y el
subdesbordamiento no se activan en el rango de logits del checkpoint. El bucle de
entrenamiento no escribe por spans de parámetros retenidos entre pasos, por lo que
no hay evidencia de que ese defecto afectara a los 500 pasos auditados.

`gpt_train` ahora registra también slots excluidos, padding y norma antes del clipping
por batch; cada evaluación informa ventanas y objetivos supervisados/excluidos.
No se cambió el conjunto evaluado, su ponderación ni el comportamiento de la máscara.
El seguimiento correcto de aliases mutables puede añadir transferencias cuando se
exponen referencias; la corrección prima sobre el rendimiento en ese caso.

## Evidencia y reproducción

Resultados en `build-audit-results-20261113/`:

- `checkpoint_before/` y `checkpoint_after/`: métricas, trazas por batch, frecuencias,
  generaciones, sobreajuste y, en el segundo, pares exactos de respuestas compartidas.
- `before_after_metrics.csv`: comparación numérica de ambos recorridos.
- `cpu_real.snapshot`, `cuda_real.snapshot`, `cpu_real.log`, `cuda_real.log`.
- Logs de los casos fallidos antes de corregir e inventarios SHA-256 antes/después.

Compilar y ejecutar las suites completas:

```powershell
cmake --build build-json-cpu --config Release --parallel 4
cmake --build build-json-cuda --config Release --parallel 4
ctest --test-dir build-json-cpu -C Release --output-on-failure
ctest --test-dir build-json-cuda -C Release --output-on-failure
```

Comparación independiente entre backends, usando un directorio nuevo:

```powershell
$run = 'build-audit-recheck'
if (Test-Path $run) { throw 'El destino ya existe' }
New-Item -ItemType Directory -Path $run | Out-Null
& '.\build-json-cpu\Release\training_audit_tests.exe' --real-shapes --snapshot "$run\cpu.snapshot"
& '.\build-json-cuda\Release\training_audit_tests.exe' --real-shapes --compare "$run\cpu.snapshot" --snapshot "$run\cuda.snapshot"
& '.\build-json-cuda\Release\training_audit.exe' --model '.\build-json-cuda\Release\chat_4m.bin' --output "$run\checkpoint"
```

La herramienta de auditoría lee los archivos originales, crea un modelo aleatorio
de control y entrena un modelo diminuto separado durante un máximo de 120 pasos.
`--validation-limit N` limita ventanas; cero, valor predeterminado, evalúa toda la
validación. La reconstrucción exacta del historial de batches requiere actualmente
un checkpoint de primera época con estado de datos v2. La tokenización completa es
costosa y reside en RAM; no se optimizó como parte de esta auditoría.

Resultado de las suites: **16/16 CPU y 18/18 CUDA aprobadas**, incluido el pipeline
de guardado/reanudación y compatibilidad TXT.

## Limitaciones y siguiente evaluación útil

El checkpoint aprende sus plantillas, pero esta validación no mide adecuadamente
seguimiento de instrucciones nuevas, diálogo corto ni conversación multiturno.
Antes de aumentar los pasos, conviene evaluar un holdout independiente por respuestas
y familias/plantillas, incluir ejemplos cortos y multiturno y medir corrección de la
primera respuesta generada. No basta con quitar duplicados de conversaciones enteras.

Se conservaron las particiones y datasets oficiales sin modificarlos; tampoco se
activó silenciosamente filtrado de respuestas repetidas ni se reentrenó el checkpoint.
Las 97 respuestas no idénticas ofrecen una comprobación adicional, pero no resuelven
la repetición casi total de fragmentos entre splits.
