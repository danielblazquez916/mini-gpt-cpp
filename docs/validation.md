La validación de `gpt_train` utiliza ahora una selección distribuida y persistente, independiente del muestreo de entrenamiento. La nueva referencia del checkpoint `finewiki_17m_test_next_next.bin`, en el paso **20.100**, es **Validation Loss = 5,306716405** y **perplejidad = 201,686889648**, sobre 500 ventanas de 500 artículos y 10/10 regiones de FineWiki. No se continuó su entrenamiento.

**Selección de ventanas.** `--validation-mode distributed` es el valor predeterminado. Divide la lista ordenada de artículos de validación que contienen ventanas supervisadas en tantos estratos como artículos se van a seleccionar. Un hash determinista, identificado como `article-stratified-v1`, elige un artículo por estrato y una ventana dentro de cada artículo. La clave incorpora `--validation-seed` y la identidad del catálogo. En Parquet, si hay suficientes muestras, garantiza que todas las regiones disponibles participen. Cuando se piden más ventanas que artículos elegibles, añade ventanas distintas hasta alcanzar el límite. Nunca selecciona ventanas de entrenamiento.

Con `--validation-samples 500` se evalúan exactamente 500 ventanas, incluso si el último batch queda incompleto. Si el conjunto contiene menos ventanas, se evalúan todas. Con hasta una ventana por artículo se evita que unos pocos artículos largos ocupen toda la evaluación. La selección es una muestra equilibrada por artículos; no es una estimación insesgada de la pérdida sobre todos los tokens del corpus. La pérdida del subconjunto sigue siendo la Cross-Entropy ponderada por el número de objetivos supervisados de cada batch, con las máscaras existentes.

En Parquet, las diez regiones son intervalos iguales de bytes UTF-8 del texto seleccionado, contando entrenamiento y validación, y se asignan según el inicio de cada artículo (`region_space=selected-text/article-start`). Un artículo que atraviesa varios intervalos pertenece al de su inicio. Se registran tanto las regiones representadas como las disponibles. En JSON/JSONL y TXT se usan diez intervalos del índice de ventanas de validación (`region_space=validation-windows`). TXT conserva su partición anterior por posiciones del corpus y se trata como un único documento, sin inventar límites de artículos.

**Manifiesto y reanudación.** `--validation-manifest` crea un archivo de texto versionado, o carga y comprueba el existente. Conserva los índices de ventanas, identificadores y hashes de artículos, offsets locales de entrada y primer objetivo, longitud, región y hash de los IDs de entrada, objetivos y máscara de cada ventana. La identidad del catálogo incluye dataset, vocabulario, plantilla, política `assistant-only`, contexto y descriptores de las ventanas. Se comprueba además que ningún identificador ni hash de contenido de validación aparezca en entrenamiento. Los hashes son las huellas FNV de la infraestructura existente, para detectar incompatibilidades; no son firmas criptográficas.

La lectura de un manifiesto nunca lo sobrescribe. Rechaza cambios de configuración o contenido, índices inválidos, ventanas repetidas y datos adicionales. Los nuevos checkpoints guardan la ruta absoluta y la huella del manifiesto, junto con modo, semilla y número de muestras. Al reanudar se heredan esos valores; si falta o cambia el manifiesto asociado, se rechaza la operación. Hay que conservarlo junto con el experimento. Para trasladarlo se puede indicar explícitamente su nueva ruta: se vuelven a comprobar las identidades y el contenido de las ventanas.

Si no se proporciona ruta, el nombre automático contiene la identidad del catálogo, modo, número solicitado y semilla. Se crea junto al estado de salida, o junto al modelo de entrada con `--eval-only`. Al cambiar explícitamente modo, semilla o número de muestras sin indicar una ruta se elige el nombre automático correspondiente, en lugar de reutilizar por error el manifiesto anterior.

No cambia ningún formato binario de pesos, AdamW o estado del DataLoader. Los checkpoints anteriores sin configuración de validación siguen cargándose. La evaluación consulta batches por índice mediante una API `const`: no consume el cursor, el orden ni el generador aleatorio del entrenamiento, y tampoco modifica el estado histórico del cursor de validación. La semilla nueva es independiente de `--seed` y `--split-seed`.

**Compatibilidad histórica.** `--validation-mode sequential` reproduce el prefijo del orden de validación guardado, con el redondeo a batches completos que usaba el evaluador anterior. Por ejemplo, cinco muestras con batch cuatro evalúan ocho ventanas; en modo distribuido evalúan cinco. Para comparar con métricas históricas hay que mantener el mismo checkpoint, datos, vocabulario, contexto, batch y número de muestras. La política histórica debe solicitarse explícitamente: el nuevo valor predeterminado es `distributed`.

**Resultado real del 14/11/2026.** Se cargaron los pesos, AdamW y `.data` originales de `build-json-cuda/Release/finewiki_17m_test_next_next.bin`. El lector preparó **499.995.891 bytes** de `tests/data/spanish_dataset.parquet`, con **146.284 artículos de entrenamiento y 16.253 de validación**, sin modificar sus particiones. La huella del dataset sigue siendo `030389f1e3598901` y hay 168.453 ventanas de validación disponibles. Batch cuatro, contexto 128, semilla de validación 42.

| Evaluación | Ventanas | Artículos | Regiones | Objetivos supervisados | Excluidos, incluido padding | Padding | Pérdida | Perplejidad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefijo histórico | 100 | 28 | 1/10 | 6.873 | 5.927 | 1.319 | 5,153627083 | 173,058013916 |
| Distribuida | 500 | 500 | 10/10 | 34.547 | 29.453 | 8.973 | 5,306716405 | 201,686889648 |

Ambas evaluaciones se repitieron dos veces con diferencia exactamente cero en esta GPU/backend. Un proceso adicional volvió a cargar el manifiesto distribuido (`loaded=1`) y obtuvo otra vez **5,306716405**. El registro final confirma `optimizer_step=20100 sampler_unchanged=1 checkpoint_saved=0`. La mayor pérdida corresponde a un subconjunto diferente y más amplio; no representa un cambio de pesos ni una regresión del modelo.

El manifiesto distribuido tiene huella `aa4ab8e43989b2e9`. Sus 500 índices son distintos, desde el 75 hasta el 168.432. Las diez regiones contienen respectivamente **58, 52, 45, 50, 50, 49, 50, 52, 47 y 47** artículos seleccionados. Se verificaron sin cambios los SHA-256 de los 31 checkpoints, estados y vocabularios preexistentes en `build-json-cuda/Release`, así como las cinco fuentes protegidas de arquitectura, BPE, gradientes y AdamW. El tamaño y la fecha del Parquet permanecen iguales.

**Comandos desde la raíz del proyecto.** Repetir únicamente la evaluación nueva, sin pasos de entrenamiento ni escritura de checkpoints:

```powershell
.\build-json-cuda\Release\gpt_train.exe --resume "build-json-cuda/Release/finewiki_17m_test_next_next.bin" --eval-only --validation-mode distributed --validation-seed 42 --validation-samples 500 --validation-manifest "build-validation-20261114/distributed-500.manifest" --validation-repeats 2
```

Reproducir la evaluación histórica del mismo checkpoint:

```powershell
.\build-json-cuda\Release\gpt_train.exe --resume "build-json-cuda/Release/finewiki_17m_test_next_next.bin" --eval-only --validation-mode sequential --validation-seed 42 --validation-samples 100 --validation-manifest "build-validation-20261114/sequential-100.manifest" --validation-repeats 2
```

Para continuar posteriormente, por ejemplo 1.000 pasos con la misma validación distribuida, elegir un nombre de salida que todavía no exista. **Este comando se documenta; no se ha ejecutado sobre el modelo del usuario:**

```powershell
.\build-json-cuda\Release\gpt_train.exe --resume "build-json-cuda/Release/finewiki_17m_test_next_next.bin" --steps 1000 --eval-every 100 --validation-mode distributed --validation-seed 42 --validation-samples 500 --validation-manifest "build-validation-20261114/distributed-500.manifest" --output-model "build-json-cuda/Release/finewiki_17m_distributed_next.bin"
```

El checkpoint original restaura automáticamente corpus, límite de 500 MB, particiones, vocabulario, contexto, pesos, momentos, paso y estado del DataLoader. Sin `--lr` se conserva su LR `0.0003`. Los siguientes checkpoints incorporarán el vínculo al manifiesto; al reanudarlos no hará falta repetir las opciones de validación. Se mantienen las protecciones de sobrescritura existentes.

**Implementación y pruebas.** El módulo nuevo `mini_gpt/validation.hpp` / `src/validation.cpp` genera y valida los manifiestos. El DataLoader solo añade metadatos de documentos de validación y acceso por índice; Parquet añade la coordenada del inicio del artículo. `gpt_train` integra la selección, el registro, la persistencia de configuración y `--eval-only`. No se cambian la arquitectura, BPE, máscaras, fórmulas de pérdida, AdamW, particiones ni muestreo de entrenamiento. Se mantiene TXT, JSON y JSONL. No se añaden dependencias.

Las pruebas `validation_tests` y `validation_cli_pipeline` se ejecutaron en CPU y CUDA y comprueban:

- Determinismo, efecto de la semilla, ventanas únicas, selección exacta y cobertura de artículos/regiones.
- Exclusión de identificadores y contenido presentes en entrenamiento; rechazo de manifiestos incompatibles, alterados o con datos sobrantes.
- Pérdida ponderada frente a una Cross-Entropy independiente calculada en precisión extendida, incluido un último batch incompleto.
- Igualdad del siguiente batch de entrenamiento, del estado del generador y del siguiente shuffle tras evaluar.
- Carga de estado anterior sin las nuevas claves, reproducción histórica y persistencia del manifiesto en nuevos checkpoints.
- Reanudación real de una fixture diminuta con configuración heredada, evaluación repetida sin avanzar AdamW ni guardar checkpoints, y hashes de entradas intactos.

La suite completa pasó **23/23 pruebas CPU y 25/25 CUDA**. También se compilaron `gpt_train` y `validation_tests` con `MINI_GPT_ENABLE_PARQUET=OFF`, y pasó `validation_tests` en esa configuración, comprobando que la nueva validación no obliga a incorporar el lector opcional. Las únicas actualizaciones de entrenamiento ejecutadas corresponden a fixtures pequeñas de las pruebas automatizadas, en directorios nuevos.

```powershell
cmake --build build-json-cpu --config Release --parallel 4
cmake --build build-json-cuda --config Release --parallel 4
ctest --test-dir build-json-cpu -C Release --output-on-failure
ctest --test-dir build-json-cuda -C Release --output-on-failure
```

Para ejecutar solo las dos pruebas nuevas, añadir `-R "^(validation_tests|validation_cli_pipeline)$"` a CTest.

**Límites conocidos.** Se evalúa una muestra fija, no los 16.253 artículos completos. La cobertura de diez regiones mide ubicación en el corpus, no diversidad temática. La separación comprueba artículos y contenido exacto dentro de las particiones actuales; no detecta paráfrasis o duplicados aproximados, ni demuestra el historial de exposición de checkpoints entrenados anteriormente con otras particiones. La reproducibilidad numérica exacta observada corresponde al backend y hardware probados; el manifiesto garantiza los mismos datos, pero otra GPU puede introducir diferencias FP32. Cada proceso sigue preparando el subconjunto completo de 500 MB antes de evaluar: esta tarea no introduce una caché de tokenización. Los procesos reales alcanzaron aproximadamente 2,62 GB de RAM.

Las evidencias están en [build-validation-20261114](../build-validation-20261114/): manifiestos, `distributed.log`, `distributed-reloaded.log`, `sequential.log`, logs CTest, `coverage.json`, medidas de tiempo/memoria y verificaciones de integridad. No se ejecutaron comandos Git.
