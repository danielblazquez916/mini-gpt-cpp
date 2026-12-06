Mini GPT ya lee artículos Parquet directamente desde C++20, mediante DuckDB 1.4.4 embebido (licencia MIT). No se ejecuta DuckDB CLI, no se convierte el corpus a TXT y no se utiliza Python. TXT, JSON y JSONL conservan sus rutas de procesamiento anteriores.

**Archivo comprobado.** El shard indicado no estaba en `data/raw/finewiki-es/spanish_dataset.parquet`. Se encontró en `tests/data/spanish_dataset.parquet`, sin moverlo ni modificarlo. Ocupa 2.269.752.645 bytes y contiene 481.970 filas en 482 grupos, con compresión ZSTD y metadatos `parquet-cpp-arrow version 21.0.0`.

| Columnas | Tipo |
|---|---|
| text, id, wikiname, title, url, date_modified, in_language, wikidata_id, wikitext, infoboxes | VARCHAR |
| page_id, bytes_html, version | BIGINT |
| has_math | BOOLEAN |

No contiene particiones oficiales ni conversaciones. Se usa `text`; `--id-column id` permite comprobar también la identidad de los artículos. `title`, `wikitext` y las demás columnas no se incorporan al entrenamiento.

**Lectura y selección.** `parquet_dataset.hpp/.cpp` separa la lectura de las aplicaciones. La consulta proyecta únicamente `--text-column` y, si se indica, `--id-column`. El resultado se solicita explícitamente en modo streaming y se consume mediante bloques nativos con RAII. No hay `SELECT` materializado sobre los artículos, ordenación global del shard ni conversión intermedia. DuckDB utiliza un hilo, un presupuesto interno de memoria de 128 MB y un buffer de streaming de 1 MB; estos presupuestos no son un límite absoluto del RSS del proceso. La instalación automática de extensiones y la caché externa de archivos están desactivadas.

`--max-text-mb N` acepta enteros positivos; 1 MB equivale a 1.000.000 bytes UTF-8. El valor predeterminado es **10 MB**. Cuenta el texto único aceptado entre entrenamiento, validación y prueba; no cuenta el tamaño comprimido del Parquet, los IDs ni los delimitadores añadidos posteriormente. Se selecciona un prefijo en orden físico y se detiene antes del primer artículo que no quepa. No se truncan artículos para alcanzar exactamente el presupuesto. Si el primero no cabe, se informa del error. El lector puede descomprimir un bloque adicional y el motor puede anticipar bloques: el presupuesto limita el texto seleccionado, no exactamente los bytes físicos de I/O.

La selección del prefijo es determinista y no pretende ser una muestra aleatoria representativa del shard. `--split-seed` cambia la asignación de los artículos seleccionados a las particiones, sin exigir recorrer todo el archivo para obtener una muestra global.

Se validan columnas VARCHAR, valores NULL/vacíos, UTF-8 y `--max-record-bytes` (16 MiB por defecto). `--skip-invalid` descarta y cuenta los registros NULL, vacíos o demasiado grandes; los errores de descompresión, estructura o UTF-8 detectados por el motor detienen la lectura. `--max-records` limita las filas visitadas por archivo. Los textos repetidos se deduplican antes de dividirlos. Con `--id-column`, un ID repetido con contenido diferente se rechaza. Los nombres de columnas y rutas se escapan, sin admitir expresiones SQL arbitrarias.

**Particiones y checkpoints.** En un shard sin etiquetas se ordenan hashes estables de contenido y semilla para asignar las proporciones solicitadas; cada artículo permanece completo en una partición. BPE aprende exclusivamente del conjunto de entrenamiento. Se admiten archivos Parquet oficiales separados con `--validation-corpus` y `--test-corpus`; se rechazan duplicados entre particiones. En ese caso el presupuesto es global y se aplica en orden entrenamiento, validación, prueba. Si se agota antes de seleccionar los archivos reservados, la operación falla: hay que elegir un presupuesto suficiente.

La identidad de los datos combina ruta, tamaño, hash del footer y contenido/IDs/particiones del subconjunto seleccionado. No se calcula un hash de los 2,27 GB completos. La reanudación verifica esa identidad y la configuración, incluyendo presupuesto, columnas, proporciones, semilla, vocabulario, contexto y batch. Un cambio ajeno al subconjunto que deje iguales el footer y el tamaño no necesariamente cambia esta identidad; los textos que realmente se usan sí se comprueban. Se conserva el estado previo de AdamW y del DataLoader.

**Formato de entrenamiento e inferencia.** Cada artículo se tokeniza una sola vez al preparar el DataLoader:

```text
END_ID + encode_text(artículo) + END_ID
```

El primer END proporciona contexto para supervisar el primer token de texto. El último END es un objetivo supervisado. `encode_text` trata literalmente las cadenas que parecen delimitadores. Se reutilizan las ventanas solapadas del DataLoader, que no cruzan artículos y supervisan cada objetivo una sola vez. Los solapamientos de contexto y el padding quedan enmascarados. No se añaden roles ficticios a FineWiki y `--assistant-only` se rechaza para este formato de artículos.

Los checkpoints guardan la plantilla `mini-gpt-article-v1`. `gpt_chat` la detecta en el archivo `.data`, selecciona `completion` por defecto y empieza un artículo con END; el prompt y la continuación esperada se codifican como texto literal. Los modos y parámetros de generación anteriores siguen disponibles. Hay que conservar el modelo, su vocabulario y su `.data` juntos. FineWiki sirve para preentrenar continuaciones de texto; para obtener un asistente conversacional hace falta posteriormente entrenamiento con conversaciones.

El vocabulario mantiene los 256 bytes y los IDs especiales 256–259. `--vocab-size N` incluye estos **260 tokens base**, por lo que calcula automáticamente hasta `N - 260` fusiones. No cambia el formato binario BPE ni el formato del modelo. Si un corpus muy pequeño agota los pares, el tamaño aprendido puede ser menor que el máximo solicitado; se imprime el tamaño real.

Para hacer viable BPE con varios MB se sustituyeron los recuentos completos por fusión por posiciones enlazadas y recuentos incrementales. La codificación de segmentos largos también actualiza solo los vecinos de cada fusión. Se preservan el desempate lexicográfico, las frecuencias de segmentos repetidos y las fusiones de izquierda a derecha. Las pruebas comparan los resultados con el algoritmo de referencia anterior en 80 corpus, además de probar los tres tamaños de vocabulario y los tests históricos.

**Compilación en Windows x64.** La dependencia queda en `third_party/duckdb`, con licencia y procedencia en `source.json`. La descarga oficial tiene SHA-256 `18184f2d73bf962cb78eeefb17196d112fcd18b9411b16a3b47cd718693e004c`. El script verifica el archivo y no sustituye una instalación existente incompleta. CMake no descarga dependencias durante la configuración.

Desde PowerShell en la raíz del proyecto:

```powershell
cmake -P cmake/FetchDuckDB.cmake
cmake -S . -B build-json-cuda -G "Visual Studio 17 2022" -A x64 -DMINI_GPT_ENABLE_CUDA=ON -DMINI_GPT_ENABLE_PARQUET=ON
cmake --build build-json-cuda --config Release --parallel 4
ctest --test-dir build-json-cuda -C Release --output-on-failure
```

`DUCKDB_ROOT` permite proporcionar otra instalación C/C++ compatible. CMake copia `duckdb.dll` junto a los ejecutables en Windows. Se distribuyó y probó la biblioteca Windows x64 1.4.4; otras plataformas/versiones no se han validado. Con `-DMINI_GPT_ENABLE_PARQUET=OFF` no se necesita DuckDB y TXT/JSON/JSONL siguen funcionando. Para usar una biblioteca del sistema en otras plataformas, activar explícitamente Parquet y proporcionar `DUCKDB_ROOT`.

**Comandos de uso.** Utilizar una carpeta de salida nueva. Las aplicaciones conservan la protección contra sobrescritura.

Inspeccionar solo el esquema/footer; con el segundo comando, comprobar también el subconjunto:

```powershell
.\build-json-cuda\Release\parquet_inspect.exe --corpus "tests/data/spanish_dataset.parquet"
.\build-json-cuda\Release\parquet_inspect.exe --corpus "tests/data/spanish_dataset.parquet" --id-column id --max-text-mb 10 --split-seed 42 --validation-ratio 0.1
```

Crear los tres vocabularios, cada uno a partir de los mismos artículos de entrenamiento:

```powershell
New-Item -ItemType Directory -Path "runs/finewiki-10mb"
foreach ($vocabularySize in 4096,8192,16384) {
    .\build-json-cuda\Release\tokenizer_train.exe --corpus "tests/data/spanish_dataset.parquet" --id-column id --max-text-mb 10 --split-seed 42 --validation-ratio 0.1 --vocab-size $vocabularySize --progress-every 1000 --output "runs/finewiki-10mb/tokenizer-$vocabularySize.bpe"
}
```

Entrenamiento CUDA breve, con el vocabulario de 4.096 tokens:

```powershell
.\build-json-cuda\Release\gpt_train.exe --corpus "tests/data/spanish_dataset.parquet" --id-column id --max-text-mb 10 --split-seed 42 --validation-ratio 0.1 --tokenizer "runs/finewiki-10mb/tokenizer-4096.bpe" --embedding-dim 64 --num-heads 4 --num-layers 2 --mlp-hidden-dim 128 --max-seq-len 128 --context-length 128 --batch-size 2 --steps 12 --eval-every 2 --validation-samples 8 --save-every 0 --output-model "runs/finewiki-10mb/model-4096.bin"
```

Para 8.192/16.384, cambiar tanto el vocabulario como el nombre del modelo de salida. El tamaño de la proyección de salida CUDA se obtiene automáticamente del vocabulario.

Reanudar tres pasos, conservando los parámetros del subconjunto y el optimizador. Crea `model-4096_next.bin` y sus archivos asociados:

```powershell
.\build-json-cuda\Release\gpt_train.exe --resume "runs/finewiki-10mb/model-4096.bin" --steps 3 --eval-every 1 --validation-samples 8 --save-every 0
.\build-json-cuda\Release\gpt_chat.exe --model "runs/finewiki-10mb/model-4096_next.bin" --tokenizer "runs/finewiki-10mb/tokenizer-4096.bpe" --mode completion --prompt "La historia de España" --max-tokens 8 --show-top 3
```

No se especifica `--assistant-only` para FineWiki. Para un esquema de artículos distinto se usa `--text-column contenido` y opcionalmente `--id-column identificador`; las columnas deben ser VARCHAR. La detección por extensión acepta `.parquet`; `--format parquet` permite usar otros nombres. Los directorios de shards Parquet y las columnas anidadas no se descubren automáticamente.

**Validación realizada el 13/11/2026.** NVIDIA RTX 3050 Laptop, 4 GiB, CUDA 13.5, MSVC 19.44, Release FP32. Presupuesto de 10.000.000 bytes: se seleccionaron **9.975.935 bytes**, **4.120 artículos** (3.708 entrenamiento y 412 validación), sin rechazos ni duplicados. Se visitó el artículo 4.121 para comprobar que no cabía y se consumieron cinco bloques. Identidad común: `23f2c20f4207f9ff`. No se recorrieron todos los artículos del shard.

| Vocabulario | Fusiones | Tamaño BPE guardado | Parámetros del modelo de prueba | Pasos CUDA | Loss validación inicial → final |
|---:|---:|---:|---:|---:|---:|
| 4.096 | 3.836 | 90.099 bytes | 598.656 | 12 | 8,326013 → 8,294581 |
| 8.192 | 7.932 | 188.334 bytes | 1.122.944 | 2 | 9,021184 → 9,019392 |
| 16.384 | 16.124 | 409.801 bytes | 2.171.520 | 2 | 9,706842 → 9,706724 |

Los tres vocabularios se guardaron, cargaron en CUDA y utilizaron para generar texto con `gpt_chat`. BPE comprobó encode/decode de todos los artículos seleccionados. La reanudación del modelo de 4.096 tokens pasó de AdamW 12 a 15, recuperó el siguiente batch y obtuvo loss 8,264007 (perplejidad 3.881,615234). Estas pérdidas corresponden al subconjunto de evaluación de ocho ventanas, no a una evaluación exhaustiva de todos los artículos reservados. Las muestras tras tan pocos pasos no tienen calidad lingüística útil; es una prueba de integración y actualización de parámetros.

Memoria observada por muestreo de RSS: lector **157.863.936 bytes**; BPE 8.192 **359.952.384 bytes**; BPE 16.384 **406.310.912 bytes**. Los dos últimos procesos tardaron aproximadamente 7,50 y 9,32 segundos, incluyendo lectura y roundtrip. La memoria depende del texto seleccionado y de las estructuras BPE; no del tamaño completo del archivo comprimido.

Pasaron **19/19 pruebas CPU con Parquet**, **21/21 CUDA con Parquet** y **17/17 CPU sin Parquet**. Se probaron además rutas con espacios/acentos, cambios incompatibles de presupuesto/semilla/prefijo/datos al reanudar, protección de salidas, enmascarado de ventanas, terminadores, textos literales con tokens especiales, NULL/vacíos, deduplicación y particiones oficiales. La equivalencia CPU entre 3+2 pasos reanudados y 5 continuos es exacta. Se corrigieron fixtures de pruebas que dependían de archivos ausentes, haciéndolos autocontenidos.

Las evidencias están en [build-parquet-validation-20261113](../build-parquet-validation-20261113/), especialmente [cuda-smoke-verified](../build-parquet-validation-20261113/cuda-smoke-verified/). Los hashes SHA-256 de los cuatro artefactos originales de `build-json-cuda/Release` coinciden antes y después. No se ejecutaron comandos de Git ni se modificaron sus archivos.

Para repetir automáticamente el pipeline real completo en una carpeta nueva (genera vocabularios, entrena brevemente, evalúa, guarda, reanuda y genera):

```powershell
cmake '-DBIN_DIR=build-json-cuda/Release' '-DCORPUS=tests/data/spanish_dataset.parquet' '-DOUTPUT_DIR=runs/finewiki-smoke-nuevo' -P tests/parquet_smoke_test.cmake
```

Las comillas completas en cada argumento `-D...` son necesarias en PowerShell para preservar rutas con puntos. El script limita el texto a 10 MB y rechaza una carpeta de salida ya existente. En la validación registrada se utilizó `-DEXISTING_VOCAB_DIR=build-parquet-validation-20261113` para reutilizar los tres BPE ya comprobados y guardar todos los resultados CUDA con logs completos.

**Límites actuales.** El lector es incremental, pero BPE y el DataLoader mantienen en RAM el texto/IDs del subconjunto elegido. No se ha implementado una caché de IDs en disco ni entrenamiento completamente online de un shard ilimitado. Un presupuesto grande aumenta la RAM necesaria; esta entrega valida únicamente 10 MB. El hashing FNV usado para compatibilidad y deduplicación no es una firma criptográfica. No se admiten Parquet cifrados ni footers de más de 64 MiB. No se ha entrenado un modelo convergido ni procesado el shard completo.

Referencias: [lectura Parquet y proyección de columnas en DuckDB](https://duckdb.org/docs/stable/data/parquet/overview), [API C y consumo de bloques](https://duckdb.org/docs/preview/clients/c/api), [distribución oficial 1.4.4](https://github.com/duckdb/duckdb/releases/tag/v1.4.4).
