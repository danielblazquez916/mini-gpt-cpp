# Datasets conversacionales en Mini GPT

Todo el procesamiento se realiza en C++20. No se necesita Python, conversión a TXT,
frameworks de aprendizaje automático ni bibliotecas JSON externas. El backend CUDA
FP32 y los formatos binarios de modelos/BPE se conservan.

## Dataset de referencia verificado

[OysterCoreAI/SFT-General-Spanish-50K](https://huggingface.co/datasets/OysterCoreAI/SFT-General-Spanish-50K)
publica directamente JSONL, no es necesario convertir Parquet. Según su
[manifiesto](https://huggingface.co/datasets/OysterCoreAI/SFT-General-Spanish-50K/blob/main/release_manifest.json):

| Split | Archivo en `data/` | Registros | Bytes |
| --- | --- | ---: | ---: |
| train | train-00000-of-00001.jsonl | 48397 | 129482244 |
| validation | validation-00000-of-00001.jsonl | 1008 | 2700210 |
| test | test-00000-of-00001.jsonl | 1008 | 2695681 |

Cada registro tiene `id`, `messages` y `metadata`. Cada mensaje tiene `role` y
`content`; aparecen `system`, `user` y `assistant`. `metadata.split` identifica la
partición. Los otros metadatos se validan como JSON pero no se usan como texto.
La licencia del dataset es CC BY 4.0; conservar la atribución indicada por sus autores
al redistribuir sus datos. No se incluyen registros de ese dataset en el código fuente.

Descarga sin Python desde PowerShell, desde la raíz del proyecto. Se usa un directorio
nuevo y se comprueba cada destino antes de descargar:

```powershell
$ErrorActionPreference = 'Stop'
$dataset = 'datasets/spanish-sft-001'
if (Test-Path -LiteralPath $dataset) { throw 'El destino ya existe' }
New-Item -ItemType Directory -Path $dataset | Out-Null
foreach ($split in 'train','validation','test') {
    $name = "$split-00000-of-00001.jsonl"
    $target = Join-Path $dataset $name
    if (Test-Path -LiteralPath $target) { throw 'No se sobrescriben datos' }
    Invoke-WebRequest -Uri "https://huggingface.co/datasets/OysterCoreAI/SFT-General-Spanish-50K/resolve/main/data/$name" -OutFile $target
}
```

Las URLs de `main` pueden cambiar. Para archivar un experimento, usar una revisión
inmutable en las URLs y verificar los SHA-256 del manifiesto publicado.

## Compilar y comprobar

Windows, Visual Studio 2022/MSVC y CUDA Toolkit, manteniendo la arquitectura 86
configurada por el proyecto:

```powershell
cmake -S . -B build-json-cuda -G "Visual Studio 17 2022" -A x64 -DMINI_GPT_ENABLE_CUDA=ON
cmake --build build-json-cuda --config Release --parallel 4
ctest --test-dir build-json-cuda -C Release --output-on-failure
```

CPU de referencia:

```powershell
cmake -S . -B build-json-cpu -G "Visual Studio 17 2022" -A x64 -DMINI_GPT_ENABLE_CUDA=OFF
cmake --build build-json-cpu --config Release --parallel 4
ctest --test-dir build-json-cpu -C Release --output-on-failure
```

`conversation_cli_pipeline` ejecuta un entrenamiento diminuto, reanudación, evaluación,
chat, regresiones TXT/JSON y casos negativos en un directorio nuevo. En CPU compara
los pesos de 3+2 pasos con los de 5 pasos continuos. En CUDA se comprueba el pipeline
sin exigir igualdad binaria entre ejecuciones independientes con sumas atómicas.

## Uso del pipeline

Ejemplo breve con ocho registros por archivo y un modelo pequeño. `--max-records`
es una selección de depuración, no una evaluación representativa. Usar el mismo
límite y las mismas opciones de datos al crear BPE y al entrenar.

```powershell
$exe = '.\build-json-cuda\Release'
$run = 'runs/chat-001'
if (Test-Path -LiteralPath $run) { throw 'El destino ya existe' }
New-Item -ItemType Directory -Path $run | Out-Null

& "$exe\tokenizer_train.exe" --corpus $dataset --vocab-size 320 --max-records 8 --output "$run\tokenizer.bpe"

& "$exe\gpt_train.exe" --corpus $dataset --tokenizer "$run\tokenizer.bpe" --max-records 8 --assistant-only --embedding-dim 16 --num-heads 2 --num-layers 1 --mlp-hidden-dim 32 --max-seq-len 128 --context-length 128 --batch-size 2 --steps 3 --eval-every 1 --validation-samples 2 --save-every 1 --output-model "$run\model.bin"

& "$exe\gpt_train.exe" --resume "$run\model.bin" --steps 2 --eval-every 1 --validation-samples 2

& "$exe\gpt_chat.exe" --model "$run\model_next.bin" --tokenizer "$run\tokenizer.bpe" --mode chat --system 'Responde en español claro.' --prompt 'Hola, ¿cómo estás?' --strategy sampling --top-k 20 --temperature 0.8 --max-tokens 24

& "$exe\gpt_chat.exe" --model "$run\model_next.bin" --tokenizer "$run\tokenizer.bpe" --mode chat --prompt 'Hola' --expected ' ¡Hola!' --show-top 5
```

Para procesar el dataset completo, omitir `--max-records` en ambos comandos. BPE
aprende únicamente con `training`, incluidos los textos de contexto de sistema y
usuario. Validación y prueba nunca aportan fusiones ni pasos del optimizador.
El entrenamiento completo del dataset no forma parte de la prueba breve.
Un modelo de este tamaño entrenado cinco pasos no produce respuestas útiles todavía.

El directorio puede contener `data/`. Se descubren, en orden de nombre, shards JSON,
JSONL o NDJSON con prefijos `train`, `validation`/`valid`/`dev` y `test`. También
se pueden proporcionar archivos explícitos:

```powershell
& "$exe\tokenizer_train.exe" --corpus train.jsonl --validation-corpus valid.jsonl --test-corpus test.jsonl --output otro.bpe
& "$exe\gpt_train.exe" --corpus train.jsonl --validation-corpus valid.jsonl --test-corpus test.jsonl --tokenizer otro.bpe --steps 3 --output-model otro.bin
```

Un fichero sin particiones se divide por conversaciones completas con
`--validation-ratio` (0.1), `--test-ratio` (0) y `--split-seed` (42). La asignación
depende de contenido y semilla, no de fragmentos de texto. Los duplicados de contenido
dentro de un split se deduplican; si cruzan splits oficiales se rechazan. Los IDs
reutilizados con contenido o partición distintos se rechazan. No se mezclan filas
con y sin etiqueta de partición. `--split-key ""` permite desactivar una etiqueta
que no represente splits del dataset.

Las etiquetas oficiales de filas o archivos prevalecen: un archivo que contiene solo
filas `train` no crea validación artificial. Proporcionar su validación oficial o usar
`--eval-every 0`. El split test se reserva, se valida y se excluye del entrenamiento;
el CLI muestra pérdida de validación, no utiliza test para elegir checkpoints.

## Esquemas y formatos

Entradas aceptadas:

- JSONL/NDJSON: un objeto por línea; se omiten líneas vacías, se permite BOM UTF-8.
- JSON: un array de objetos o un único objeto de conversación.
- JSON con un array en una clave raíz: `--records-key data` para `{"data":[...]}`.

`--format auto|txt|json|jsonl` permite elegir el formato explícitamente. Para formatos
de almacenamiento diferentes, obtener una exportación JSON/JSONL del proveedor antes
de usar el lector; este proyecto no incorpora un lector Parquet/Arrow.

El esquema predeterminado es `messages[].role/content`. Las rutas de campos aceptan
claves de objeto separadas por puntos; `records-key` designa una clave raíz simple.
Ejemplo ShareGPT:

```json
{"conversations":[{"from":"human","value":"Hola"},{"from":"gpt","value":"Buenas"}]}
```

```powershell
& "$exe\tokenizer_train.exe" --corpus sharegpt.jsonl --messages-key conversations --role-key from --content-key value --user-role human --assistant-role gpt --output sharegpt.bpe
& "$exe\gpt_train.exe" --corpus sharegpt.jsonl --messages-key conversations --role-key from --content-key value --user-role human --assistant-role gpt --tokenizer sharegpt.bpe --assistant-only --steps 3 --output-model sharegpt.bin
```

También son configurables `--id-key`, `--split-key` y `--system-role`. Los alias se
añaden a los nombres estándar; no se adivina un esquema desconocido. `content` debe
ser una cadena; formatos multimodales o pares planos instruction/output requieren
un adaptador adicional. Los campos ajenos al esquema no se entrenan.

## Plantilla y supervisión

La plantilla compartida `mini-gpt-chat-v1` mantiene los espacios y saltos de línea
del chat anterior:

```text
<|user|> [system]
instrucción del sistema <|eot|>
<|user|> pregunta <|eot|>
<|assistant|> respuesta <|eot|>
<|end|>
```

No se añade un quinto token especial: `system` se conserva como un turno de contexto
con ID `user` y prefijo textual `[system]\n`. `gpt_chat --system` aplica exactamente
la misma representación al comenzar y después de `/reset`. Debe proporcionarse el
contexto system apropiado al modelo; no se fija el de un dataset particular.

Los controles se insertan como IDs. El cuerpo del mensaje pasa por `encode_text`, que
no interpreta cadenas como `<|end|>` dentro del contenido. Incluso si BPE aprende esa
cadena literalmente, su ID ordinario no es el ID de control. `encode` conserva su
comportamiento anterior para corpus TXT con delimitadores explícitos.

Por defecto la pérdida supervisa todos los objetivos válidos. `--assistant-only`
supervisa el cuerpo y el `<|eot|>` del asistente y el `<|end|>` final; los encabezados,
mensajes anteriores y padding quedan enmascarados. `supervised_tokens` pondera la
pérdida de evaluación; `real_tokens` mide tokens procesados, incluido contexto.

Cada ventana pertenece a una sola conversación. Las conversaciones largas usan
ventanas con aproximadamente medio contexto de solapamiento; cada objetivo se
supervisa como máximo una vez. Se omiten ventanas sin objetivos supervisados.
No se conserva contexto ilimitado: siguen vigentes el contexto configurado y el
máximo 256 del CLI de entrenamiento. No hay packing entre conversaciones.

## Errores, memoria y reanudación

Se exige uno o más mensajes user/assistant alternados, comenzando por user y acabando
por assistant, con system solo al principio. Se rechazan roles desconocidos, mensajes
vacíos, UTF-8 inválido, conversaciones incompletas, claves JSON duplicadas y escapes
Unicode incorrectos. `--skip-invalid` omite registros completos y muestra hasta 20
diagnósticos, además del total de rechazos. No repara ni inventa respuestas.

JSONL permite recuperarse de una línea mal formada. Una estructura JSON mal formada
es fatal incluso con `--skip-invalid`, porque sus límites no pueden recuperarse con
seguridad. El límite es 16 MiB por registro (`--max-record-bytes`) y profundidad 64.

La lectura es incremental por registro, también para arrays JSON; no se crea un DOM
de todo el fichero. El corpus normalizado y los IDs usados por el entrenamiento sí
residen en RAM. Los mensajes se tokenizan una vez por sesión y se reutilizan en todas
las épocas; no hay caché persistente en disco. El BPE existente sigue siendo un
algoritmo iterativo en memoria; los segmentos repetidos se agrupan por frecuencia.

Cada checkpoint nuevo guarda `model.bin`, `model_adamw.bin` y `model.bin.data`.
El estado v2 guarda el esquema, máscara, rutas, splits, límites, semillas, contexto,
batch, clipping, estado del muestreador y huellas de datos, vocabulario, modelo y
optimizador. Al reanudar se restauran las opciones omitidas y se rechazan diferencias
incompatibles; también se detectan mezclas de archivos de checkpoints distintos.
Las huellas FNV-1a de 64 bits son controles reproducibles de cambios accidentales,
no firmas criptográficas. El SHA-256 del proveedor se verifica separadamente al
archivar el dataset. El guardado sigue siendo secuencial; ante una escritura parcial,
las huellas permiten rechazar el conjunto inconsistente, no recuperarlo automáticamente.

La carga del estado TXT v1 anterior sigue disponible. No puede acreditar los nuevos
contratos conversacionales: para reanudar JSON/JSONL se requiere estado v2.
Si se usan rutas personalizadas, proporcionar `--optimizer` y `--state` al reanudar;
`gpt_chat` también admite `--state`. Conservar los tres archivos juntos.

Por defecto ninguna herramienta sobrescribe artefactos existentes. `gpt_train`
deriva `*_next.bin` al reanudar, y los archivos AdamW/estado se derivan del modelo de
salida. Los guardados periódicos actualizan los archivos creados en esa sesión.
No usar la opción heredada `--overwrite` si se quieren conservar todas las salidas.

TXT y `gpt_chat --mode completion` siguen disponibles. Los argumentos y las rutas
de las tres herramientas principales usan UTF-8 en Windows moderno mediante la
línea de comandos Unicode y un manifiesto UTF-8. No se han modificado kernels CUDA.

## Validación realizada

Se verificó el pipeline sobre los JSONL oficiales de la revisión
`c2b887e207e2bb721c05aedd57cd50b636ffed83`, comprobando los tres SHA-256 publicados.
Se seleccionaron ocho registros por split para una prueba de 3+2 pasos en una RTX
3050 Laptop de 4 GiB, con 14432 parámetros y vocabulario 320. La pérdida de las dos
secuencias de validación evaluadas pasó de 5.769527 a 5.766098. Se verificaron guardado,
reanudación, generación y evaluación de continuaciones; no es una medida de calidad.
Las suites completas terminaron con 15/15 en CPU y 17/17 en CUDA.
