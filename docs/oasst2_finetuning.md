El pipeline de fine-tuning conversacional con OASST2 está implementado y verificado. Lee directamente los árboles del JSONL, reconstruye rutas independientes en español, divide por árbol y reutiliza BPE, máscaras, DataLoader y CUDA. La prueba real conservó exactamente los pesos del modelo de 80.200 pasos, creó un AdamW nuevo y ejecutó **solo dos pasos CUDA**. No se realizó un entrenamiento completo.

Informe del **16/11/2026**. El archivo encontrado está en `tests/data/oasst2/2023-11-05_oasst2_ready.trees.jsonl`, no en la ruta inicialmente indicada `data/oasst2/...`. Se utilizó ese original de **275.163.382 bytes**, sin moverlo, modificarlo ni convertirlo a TXT u otro dataset intermedio. Su SHA-256 y los de los **67 artefactos preexistentes** permanecen intactos. Las evidencias están en [build-oasst2-20261116](../build-oasst2-20261116/).

**Formato real y política de reconstrucción.** El archivo contiene un objeto por línea, con `message_tree_id` y un `prompt` anidado. Cada mensaje tiene `message_id`, `parent_id`, `role`, `lang`, `text` y `replies`. El adaptador nuevo se selecciona con `--dataset-schema oasst2 --language es`; el lector plano anterior sigue siendo el predeterminado.

Se comprueba la estructura completa de cada árbol antes de emitir conversaciones: IDs únicos dentro del árbol, correspondencia exacta entre `parent_id` y el nodo contenedor, raíz de usuario y alternancia de roles. `prompter` se traduce a usuario y `assistant` a asistente. Los IDs de mensajes retenidos tampoco pueden aparecer bajo árboles diferentes. Cada ruta conserva la secuencia de IDs de sus antecesores, disponible en las estadísticas y ejemplos.

Se emiten rutas máximas raíz→asistente. Las respuestas alternativas de dos ramas nunca se concatenan. Si una rama termina en un usuario sin respuesta aprovechable, se conserva únicamente el prefijo válido que termina en asistente, cuando existe. Se descartan árboles sin una respuesta válida.

El filtro de idioma es estricto según `lang`: al encontrar un nodo de otro idioma se corta ese subárbol. No se salta el nodo para unir mensajes españoles situados a ambos lados, ni se convierte un descendiente español de una raíz extranjera en una conversación nueva. También se cortan subárboles con mensajes eliminados o con `review_result=false`; la ausencia de una desaprobación explícita no se interpreta como rechazo. No se elige únicamente la respuesta de mejor `rank`: se conservan todas las ramas válidas.

El JSONL se lee registro a registro con el parser C++ existente y el límite configurable `--max-record-bytes`. Solo se retienen en memoria las conversaciones seleccionadas y sus IDs tokenizados. No hay Python, nuevas dependencias ni archivos de conversión. La tokenización se prepara una vez por ejecución, no en cada batch.

Las carencias encontradas eran el lector limitado a conversaciones planas y la ausencia de un modo de carga exclusiva de pesos. Repartir las rutas reconstruidas individualmente habría separado ramas del mismo árbol, por lo que se añadió una unidad de partición explícita y una segunda comprobación de grupos en validación. No fue necesario corregir fórmulas de pérdida, gradientes ni AdamW para esta integración; el archivo real no presentó registros estructuralmente inválidos.

**Estadísticas reales.** Se recorrieron **13.854 árboles y 135.174 mensajes**. De estos mensajes, 28.199 tienen `lang=es`. Se encontraron **4.250 árboles aprovechables** después de los filtros. Hubo cero registros inválidos; se eliminaron 15 rutas completas duplicadas. Se registraron 9.650 puntos de corte por idioma y 412 por eliminación/desaprobación: son cortes de subárbol, no recuentos de todos sus descendientes.

La partición se calcula sobre los árboles aprovechables, con semilla 42, validación 0,1 y prueba 0. Todas las ramas de un árbol van a la misma partición. El número de conversaciones por partición no tiene por qué seguir exactamente 90/10 porque los árboles tienen distinto número de ramas.

| Medida | Entrenamiento | Validación |
| --- | ---: | ---: |
| Árboles | 3.825 | 425 |
| Conversaciones/rutas | 14.182 | 1.601 |
| Turnos expandidos | 39.224 | 4.474 |
| Turnos de usuario | 19.612 | 2.237 |
| Turnos de asistente | 19.612 | 2.237 |
| Mensajes distintos por ID | 22.908 | 2.603 |
| IDs BPE, incluidos delimitadores | 5.193.009 | 633.845 |
| Objetivos supervisados con assistant-only | 4.364.706 | 546.207 |
| Objetivos excluidos antes de padding | 814.121 | 86.037 |
| Rutas que exceden el contexto | 7.569 | 877 |
| Máxima longitud de ruta en IDs | 9.599 | 6.422 |
| Ventanas de contexto 256 | 35.824 | 4.490 |

No se reservó una partición de prueba. Las cifras de tokens corresponden a rutas expandidas: un prefijo compartido puede aparecer en varias rutas del mismo árbol. La cuenta de objetivos no incluye el primer token de cada ruta, que no tiene una predicción anterior. La huella de entrada es `952c82a9fa2f76ae`; esquema, idioma, política de árboles, semilla y proporciones se guardan también en el estado del experimento.

**Formato y máscaras.** Se conserva `mini-gpt-chat-v1`, compartido con `gpt_chat`. Los IDs especiales son usuario 256, asistente 257, EOT 258 y END 259. Se utiliza `encode_text` para el contenido literal, de modo que un texto que parezca un delimitador no se convierte en un control. El formato añade los espacios y saltos de línea que ya usa el chat del proyecto.

| Elemento | Disponible como entrada/contexto | Supervisado con assistant-only |
| --- | --- | --- |
| Marcador, contenido y EOT del usuario | Sí, mientras esté dentro de la ventana | No |
| Marcador del asistente | Sí | No; el chat lo proporciona antes de generar |
| Contenido de la respuesta, incluidos espacios del formato | Sí | Sí |
| EOT del asistente | Sí | Sí |
| Saltos entre mensajes | Sí | No |
| END al terminar la conversación | Sí | Sí |

Se comprobaron estas máscaras en **todas las rutas tokenizadas del dataset real** antes de entrenar. Las pruebas verifican también el desplazamiento a objetivos del DataLoader, ventanas aisladas y padding. Una prueba adicional de backward muestra que los embeddings del contexto de usuario reciben gradientes procedentes de la respuesta aunque sus propios objetivos estén excluidos. Excluir un objetivo de la pérdida no elimina su token de entrada.

**Tres ejemplos reales.** El preflight mostró tres conversaciones completas, sin truncamiento, con IDs de árbol y de cada mensaje en [preflight.log](../build-oasst2-20261116/preflight.log). Aquí se acortan únicamente las respuestas largas para facilitar la lectura; los delimitadores y el orden de roles son los procesados realmente.

Ejemplo 1, árbol `002c4715-b026-48d1-8d19-3f724a9fc1e8`, una rama de dos turnos:

```text
<|user|> Dame los pasos de las cosas que debería de aprender para ser un desarrollador de videojuegos. <|eot|>
<|assistant|> Para ser un desarrollador de videojuegos, hay una serie de pasos que se deben seguir.
1. Aprender un lenguaje de programación. Los lenguajes más comunes para programar videojuegos son C++, C# y Java.
[... continúa la respuesta original ...] <|eot|>
<|end|>
```

Ejemplo 2, árbol `0047454b-750d-42aa-a374-85eb1be817ad`:

```text
<|user|> Hoy me apetece comer un plato que tenga pescado y algunas verduras.
¿Me podrías dar unas recomendaciones con descripciones breves? <|eot|>
<|assistant|> Claro, aquí van algunas opciones para un plato con pescado y verduras:
Salmón a la plancha con brócoli: Este plato consiste en un filete de salmón fresco a la plancha servido con una porción de brócoli al vapor.
[... continúa la respuesta original ...] <|eot|>
<|end|>
```

Ejemplo 3, árbol `008870f4-66a8-4fb0-9cc2-06e8f75f0fc0`, ruta de cuatro turnos. Los IDs, en orden, son `008870f4... → f7fd8c6d... → 02b37d61... → 49e5f4cf...`:

```text
<|user|> Cómo instalo manualmente un mod en un videojuego de Steam? <|eot|>
<|assistant|> El proceso de instalacion puede variar dependiendo del juego y del mod en cuestión, aquí te presento algunos pasos generales que pueden ayudarte a realizar la instalación:
[... continúa la respuesta original ...] <|eot|>
<|user|> Lo siento, pero no eh logrado instalar el mod del videojuego y ahora no inicia el Juego. Qué me recomiendas hacer? <|eot|>
<|assistant|> Claro, estoy aquí para ayudarte, podrías brindarme mas información? Por que motivos no has logrado instalar el mod? <|eot|>
<|end|>
```

No se corrigió la redacción del dataset. Las pruebas de ramas utilizan además un árbol controlado en el que dos respuestas hermanas y una continuación profunda deben dar dos rutas diferentes, nunca una concatenación de hermanas. Otro caso mezcla es→en→es y verifica que no se unen los mensajes españoles a través del inglés.

**Inicialización desde pesos frente a reanudación.**

| Opción | Pesos | AdamW | Datos/muestreo y contador |
| --- | --- | --- | --- |
| `--init-from modelo.bin` | Todos los del modelo de origen, arquitectura intacta | Nuevo, momentos nulos y paso cero | Dataset explícito, muestreo nuevo, época 1 y tokens acumulados cero |
| `--resume modelo.bin` | Los de ese checkpoint | Restaura momentos, configuración y paso | Restaura estado y exige datos/configuración compatibles |

`--init-from` requiere el `.data` adjunto para comprobar las huellas del modelo y del BPE. No carga el optimizador de origen ni hereda su corpus, particiones o máscaras. Si no se indica `--tokenizer`, utiliza la ruta del BPE de esos metadatos; en todos los casos exige la misma huella, no solo el mismo tamaño de vocabulario. Si no se especifica contexto, conserva el declarado en el origen. Los hiperparámetros del AdamW nuevo proceden de los argumentos de la nueva etapa o de sus valores predeterminados; el LR antiguo no se hereda.

No se permite combinar `--init-from` con `--resume`, `--optimizer`, `--state`, cambios de arquitectura o `--overwrite`. Los nuevos checkpoints guardan la procedencia en `initialization.*`, sin guardar `--init-from` como argumento heredable. Por tanto, un `--resume` posterior no vuelve a vaciar AdamW.

**Prueba del modelo real y resultados.** Se utilizó `build-json-cuda/Release/finewiki_17m_ctx256_step80200.bin`, de 17.016.576 parámetros, con `finewiki_1gb_8192.bpe`. La etapa de cero pasos produjo `build-oasst2-20261116/oasst2_es_initial.bin` y un AdamW nuevo con LR 0,00001. Antes de iniciar actualizaciones se comparó el SHA-256 de todo el binario de pesos: es idéntico al original. El verificador C++ comprobó después todos los tensores y que ambos momentos del optimizador inicial son exactamente cero. El paso inicial es cero y la procedencia registra 80.200.

El smoke test reanudó esa etapa inicial durante **exactamente dos pasos CUDA**, con batch 2 y contexto 256:

| Paso nuevo | Training loss | Objetivos supervisados | Excluidos, incluido padding | Padding | Norma de gradiente antes de clipping |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,711226 | 202 | 310 | 53 | 3,583184 |
| 2 | 4,690314 | 396 | 116 | 0 | 3,735260 |

Las pérdidas y normas son finitas; los gradientes son no nulos y se aplica el clipping existente de norma 1. El verificador cargó el checkpoint final, encontró momentos finitos no nulos y confirmó actualizaciones de pesos. El contador nuevo terminó en **2**, el cursor en 4 ventanas y los tokens de contexto procesados en 971. El checkpoint de origen sigue en 80.200 y conserva sus archivos.

La validación utilizó 64 ventanas distribuidas de **64 árboles distintos**, en diez franjas del índice de ventanas de validación. Su manifiesto es `oasst2_es_ctx256_64.manifest`, huella `e0c33d83b9f907fd`. La pérdida pasó de **4,758658 a 4,756849** sobre 6.857 objetivos supervisados; se excluyen 9.527 posiciones, incluidas 4.392 de padding. El evaluador reutilizó el mismo manifiesto y no consumió el muestreo de entrenamiento. Estas métricas no son comparables directamente con la validación de FineWiki.

La prueba terminó correctamente en la **RTX 3050 Laptop de 4.096 MiB**, sin modificar el backend. Los pasos duraron aproximadamente 0,63 y 0,61 segundos. Los picos de memoria de proceso registrados son RAM del host, no VRAM: aproximadamente 684 MB en preflight y 810 MB en smoke. No se ha medido un pico exacto de VRAM.

**Pruebas ejecutadas.** Pasó la suite completa: **28/28 CPU y 30/30 CUDA**. Pasaron además las tres pruebas nuevas con Parquet desactivado. Se incluyen:

- `oasst2_tests`: parentesco, ramas, rutas máximas, filtrado de idiomas sin saltos, mensajes eliminados, conversaciones incompletas, IDs duplicados/parent incorrecto, particiones por árbol, determinismo, máscaras y rechazo de grupos de entrenamiento en validación.
- `finetune_tests`: gradientes desde respuestas hacia el contexto de usuario excluido de la pérdida; igualdad de todos los pesos; AdamW nuevo con momentos cero; contador nuevo y actualizaciones finitas tras dos pasos.
- `finetune_cli_pipeline`: aplicación completa en CPU/CUDA, copia de pesos sin optimizador de origen, preflight de cero pasos, ejemplos, dos pasos de entrenamiento, guardado y evaluación posterior, conservación del BPE y rechazo de opciones incompatibles.
- Regresiones anteriores de TXT/JSON/JSONL/Parquet, contexto, LR, checkpoints, pérdida, gradientes, AdamW e inferencia.

No se añadieron dependencias ni se cambiaron arquitectura, BPE, fórmulas de pérdida, AdamW o kernels CUDA. Los cambios están en el adaptador `src/oasst2_reader.*`, integración del lector y CLI, metadatos de árbol/procedencia, defensa de validación por grupo y pruebas. Los hashes de ocho fuentes protegidas permanecen intactos, además del dataset y los 67 artefactos originales. No se ejecutaron comandos Git.

**Comando para iniciar cuando se autorice.** Desde la raíz del proyecto. Este ejemplo propone una siguiente etapa de 1.000 pasos; **no se ha ejecutado** y no constituye una estimación de convergencia. Elegir un nombre de salida nuevo:

```powershell
.\build-json-cuda\Release\gpt_train.exe `
  --init-from "build-json-cuda/Release/finewiki_17m_ctx256_step80200.bin" `
  --corpus "tests/data/oasst2/2023-11-05_oasst2_ready.trees.jsonl" `
  --format jsonl --dataset-schema oasst2 --language es `
  --tokenizer "build-json-cuda/Release/finewiki_1gb_8192.bpe" `
  --assistant-only --context-length 256 --batch-size 2 `
  --validation-ratio 0.1 --split-seed 42 --seed 42 `
  --lr 0.00001 --steps 1000 --save-every 100 --eval-every 100 `
  --validation-mode distributed --validation-seed 42 --validation-samples 64 `
  --validation-manifest "build-oasst2-20261116/oasst2_es_ctx256_64.manifest" `
  --output-model "build-json-cuda/Release/oasst2_es_sft.bin"
```

Puede iniciarse equivalentemente desde la etapa de cero pasos ya preparada, que tiene exactamente esos pesos y el AdamW nuevo, sin repetir `--init-from` ni los argumentos de datos:

```powershell
.\build-json-cuda\Release\gpt_train.exe `
  --resume "build-oasst2-20261116/oasst2_es_initial.bin" `
  --steps 1000 --save-every 100 --eval-every 100 `
  --output-model "build-json-cuda/Release/oasst2_es_sft.bin"
```

Esta variante empieza en el paso nuevo cero, no en el checkpoint de smoke de dos pasos. Conservar el manifiesto junto con el experimento. Para evaluar la prueba de dos pasos sin entrenar:

```powershell
.\build-json-cuda\Release\gpt_train.exe --resume "build-oasst2-20261116/oasst2_es_smoke.bin" --eval-only --validation-repeats 2
```

La preparación utilizada en esta auditoría se reproduce sustituyendo `--steps 1000` por `--steps 0 --eval-every 0 --show-data-examples 3`, quitando la otra opción `--eval-every` y escogiendo otra salida nueva. Los ejemplos se muestran en stdout, no se crean archivos de corpus. Para repetir las pruebas:

```powershell
cmake --build build-json-cpu --config Release --parallel 4
cmake --build build-json-cuda --config Release --parallel 4
ctest --test-dir build-json-cpu -C Release --output-on-failure
ctest --test-dir build-json-cuda -C Release --output-on-failure
```

Para ejecutar solo las pruebas nuevas, añadir `-R "^(oasst2_tests|finetune_tests|finetune_cli_pipeline)$"` a CTest.

**Limitaciones conocidas.** El smoke comprueba funcionamiento, no calidad conversacional. El idioma se filtra según las etiquetas del dataset, sin un detector adicional. Las rutas conservan respuestas de distintos ranks y pueden repetir prefijos de un mismo árbol; el muestreo sigue siendo por ventanas, no por árboles equilibrados. Las rutas largas se fragmentan con el solapamiento existente: un mensaje de usuario distante puede quedar fuera del contexto de una ventana posterior. El sistema comprueba separación por árbol/IDs y duplicados completos, no duplicados semánticos. No se ha ajustado LR ni número de pasos para convergencia. No se han generado TXT, datasets filtrados ni conversiones intermedias del OASST2 real.

Las evidencias principales son `reader-inspection.log`, `preflight.log` con los tres ejemplos completos, `initial-weight-identity.json`, `smoke.log`, `verify-real.log`, manifiesto, checkpoints de prueba, logs CTest, `result.json` e `integrity-after.json`, todos en [build-oasst2-20261116](../build-oasst2-20261116/).
