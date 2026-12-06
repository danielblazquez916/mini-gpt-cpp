`gpt_train --resume ... --change-context-length 256` permite pasar del contexto entrenado 128 a 256 sin reconstruir el modelo ni reiniciar AdamW. La opción cambia únicamente la longitud de las ventanas: conserva todos los pesos, incluidos los embeddings posicionales ya reservados, y los momentos, hiperparámetros y contador del optimizador.

**Por qué se rechazaba.** La aplicación comparaba estrictamente la configuración del checkpoint con la solicitada y después restauraba las permutaciones, cursores y generador del DataLoader. Cambiar la longitud altera las ventanas y sus índices, aunque el dataset y las particiones sean los mismos. Ignorar simplemente el mensaje de incompatibilidad habría permitido restaurar un muestreo incorrecto. El rechazo anterior era una protección necesaria.

**Comportamiento de la transición.**

- Requiere `--resume` y metadatos `.data` que contengan el contexto anterior y las identidades del experimento. La nueva longitud debe ser positiva, diferente de la anterior y no superar el `max_seq_len` del modelo ni el límite actual de 256. No amplía embeddings ni cambia la arquitectura.
- No se puede combinar con `--context-length`. Sin la opción nueva, una longitud incompatible sigue dando `Resume configuration/data mismatch: --context-length`.
- Se siguen comprobando todos los demás parámetros protegidos: corpus, límite de texto, huellas, BPE, particiones, semilla, batch, máscaras, plantilla y clipping. El cambio de contexto no autoriza cambiar a la vez esos valores.
- El modelo y AdamW se cargan mediante sus rutas anteriores, sin reinicialización ni cambios de formato. El LR se conserva salvo que se proporcione explícitamente `--lr`, conforme al comportamiento existente.
- El DataLoader crea las ventanas nuevas y su permutación determinista usando el `--seed` guardado. La política `restart-seed-v1` comienza la nueva etapa en época 1, con ambos cursores a cero. **No se restaura ningún índice, cursor ni estado RNG anterior.** Se conserva el contador acumulado `processed_tokens` y el paso global de AdamW.
- El progreso de la época parcial anterior no se traduce a las ventanas nuevas. Se pueden volver a ver artículos/objetivos visitados antes; eso es deliberado y no cambia su partición. La época se refiere ahora a la etapa de contexto nueva y los contadores acumulados siguen incluyendo la anterior.
- Se descarta la ruta de manifiesto heredada. Si no se indica otra, el nombre automático incorpora la identidad del catálogo de contexto 256. Una ruta explícita igual a la antigua se rechaza; otro archivo existente debe superar todas las comprobaciones de compatibilidad con el nuevo contexto. Nunca se sobrescribe un manifiesto. Las ventanas de validación continúan perteneciendo únicamente a los artículos reservados.
- Los checkpoints nuevos guardan el contexto efectivo, la selección/manifiesto de validación y la procedencia `context_change.*`: longitud anterior/nueva, paso, época/cursor/tokens anteriores, identidades de modelo/optimizador de origen y política de muestreo. Estos datos de procedencia se conservan en las reanudaciones posteriores. La opción de transición, de un solo uso, no se guarda como argumento heredable.
- La transición exige salidas nuevas y rechaza `--overwrite`. El manifiesto debe tener una ruta diferente de las salidas del checkpoint. Los pesos, AdamW y `.data` siguen usando sus formatos actuales.

**Preparar una copia desde el checkpoint de 60.100 pasos.** Desde la raíz del proyecto, con nombres de salida que todavía no existan:

```powershell
.\build-json-cuda\Release\gpt_train.exe `
  --resume "build-json-cuda/Release/finewiki_17m_test_next_next_next_next_next.bin" `
  --change-context-length 256 `
  --steps 0 `
  --eval-every 0 `
  --save-every 0 `
  --validation-manifest "build-json-cuda/Release/finewiki_17m_ctx256_validation.manifest" `
  --output-model "build-json-cuda/Release/finewiki_17m_ctx256.bin"
```

`--steps 0` solo se admite cuando se solicita una transición explícita. Prepara los datos, crea/verifica la validación nueva y guarda pesos, AdamW y estado sin hacer actualizaciones. Esta copia mantiene el paso 60.100. Permite comprobar la transición antes de comenzar la siguiente etapa.

Después puede continuarse, por ejemplo durante diez pasos:

```powershell
.\build-json-cuda\Release\gpt_train.exe `
  --resume "build-json-cuda/Release/finewiki_17m_ctx256.bin" `
  --steps 10 `
  --eval-every 10 `
  --output-model "build-json-cuda/Release/finewiki_17m_ctx256_next.bin"
```

No hay que repetir `--change-context-length`: el contexto 256, el muestreo y el manifiesto se recuperan del checkpoint nuevo. Se conserva el LR del optimizador, 0,0002 en este experimento. Se pueden combinar transición y entrenamiento en una sola invocación usando `--steps 2` en vez de cero y una salida nueva.

Para inspeccionar la validación de la nueva copia sin entrenar ni guardar checkpoints:

```powershell
.\build-json-cuda\Release\gpt_train.exe --resume "build-json-cuda/Release/finewiki_17m_ctx256.bin" --eval-only --validation-repeats 2
```

También puede utilizarse `--eval-only --change-context-length 256` directamente sobre el checkpoint anterior, indicando un manifiesto diferente: evalúa las ventanas nuevas con los pesos antiguos y no guarda la conversión. Para continuar entrenando a 256 después será necesario efectuar la transición guardada o volver a solicitarla.

**Pruebas automatizadas.** Se añaden `context_transition_tests` y `context_transition_cli_pipeline`, ejecutadas en CPU y CUDA. La prueba numérica calcula gradientes en todas las filas posicionales 128–255 y compara su actualización AdamW con una referencia independiente; verifica que el cambio supera lo atribuible únicamente a weight decay. El error máximo observado fue cero en CPU y `3,72529e-9` en CUDA.

La prueba de la aplicación real crea un modelo diminuto con capacidad 256, lo entrena tres pasos a contexto 128 y hace la conversión a 256 con cero pasos. Los SHA-256 del modelo y AdamW convertido coinciden exactamente con los originales. Se comparan todos los tensores de pesos y ambos momentos, además de la configuración y el contador. Se reconstruye independientemente el DataLoader y se compara su estado nuevo completo, incluido RNG; se valida el manifiesto nuevo y la separación por artículos.

Después se comparan dos pasos seguidos con dos continuaciones de un paso. Los estados de muestreo y contadores coinciden exactamente; el máximo desacuerdo entre pesos/momentos observado fue cero en CPU y `1,86265e-9` en CUDA. Todas las filas posicionales superiores cambian y acumulan momentos. También se comprueba que una reanudación normal a 128 conserva el cursor anterior y que las evaluaciones repetidas no avanzan el optimizador.

Las regresiones rechazan el cambio implícito, opciones contradictorias, ausencia de metadatos, longitudes fuera de capacidad, cambios adicionales de batch o partición, reutilización del manifiesto antiguo, colisiones de rutas y sobrescritura. El modelo base, BPE y manifiesto original de cada fixture conservan sus hashes. Cuando Parquet está desactivado se prueba la transición con JSONL usando la misma infraestructura.

Pasó la suite completa: **25/25 pruebas CPU y 27/27 CUDA**. También pasaron las dos pruebas nuevas con `MINI_GPT_ENABLE_PARQUET=OFF`.

```powershell
cmake --build build-json-cpu --config Release --parallel 4
cmake --build build-json-cuda --config Release --parallel 4
ctest --test-dir build-json-cpu -C Release --output-on-failure
ctest --test-dir build-json-cuda -C Release --output-on-failure
```

Para ejecutar solo las regresiones nuevas, añadir `-R "^context_transition_(tests|cli_pipeline)$"` a CTest.

**Prueba real del 15/11/2026.** Se realizó la transición desde `finewiki_17m_test_next_next_next_next_next.bin`, paso 60.100, conservando sus 17.016.576 parámetros y LR 0,0002. La copia con cero pasos y su AdamW tienen los mismos SHA-256 que los archivos originales. Un verificador adicional cargó todos los tensores y confirmó igualdad exacta de todos los pesos, momentos, configuración y contador antes de entrenar.

El dataset mantiene la huella `030389f1e3598901`, los 146.284 artículos de entrenamiento y los 16.253 de validación. Las ventanas cambian de 1.499.114/168.453 a **741.990 de entrenamiento y 83.398 de validación**. Se creó `finewiki_ctx256_500.manifest`, huella **`007393131eca0a92`**, con 500 ventanas de 500 artículos y diez regiones; el encabezado vincula contexto 256 y batch cuatro. El segundo proceso cargó ese manifiesto con `loaded=1`.

La copia convertida se reanudó durante **exactamente dos pasos CUDA**, hasta el paso **60.102**. El verificador comprobó que **cada una de las 128 filas posicionales 128–255** cambió y tiene momentos primero y segundo no nulos. No se ejecutaron pasos posteriores.

| Medida | Antes de los dos pasos | Después |
| --- | ---: | ---: |
| Paso AdamW | 60.100 | 60.102 |
| Contexto | 256 | 256 |
| Validation Loss, manifiesto nuevo | 4,705313 | 4,678513 |
| Cursor de entrenamiento de la etapa | 0 | 8 |
| Tokens procesados acumulados | 29.906.555 | 29.908.548 |

La evaluación utiliza 69.069 objetivos supervisados, 58.931 posiciones excluidas y 32.307 de padding. La evaluación al paso 60.102 y la final dieron ambas 4,678513. Los dos pasos duraron aproximadamente **1,51 segundos cada uno**; la mayor parte del tiempo de los procesos correspondió a preparar los 500 MB y a las evaluaciones, no a entrenamiento adicional.

Los artefactos reales nuevos están en `build-context-transition-20261115/`:

- `finewiki_ctx256_step60100.bin`, su `_adamw.bin` y `.bin.data`: transición sin actualizaciones, para continuar exactamente desde los pesos del paso 60.100.
- `finewiki_ctx256_step60102.bin`, su `_adamw.bin` y `.bin.data`: copia después de la prueba de dos pasos.
- `finewiki_ctx256_500.manifest`: conservar junto con el experimento; su ruta absoluta está registrada en ambos estados.
- `zero-step-identity.json`, `verify-real.log`, `transition.log`, `two-steps.log`, logs de CTest y `integrity-after.json`: pruebas e integridad.

Puede continuarse directamente desde la copia ya comprobada, sin repetir ni la transición ni los dos pasos de prueba. Este comando se documenta y **no se ha ejecutado**:

```powershell
.\build-json-cuda\Release\gpt_train.exe `
  --resume "build-context-transition-20261115/finewiki_ctx256_step60102.bin" `
  --steps 10 `
  --eval-every 10 `
  --output-model "build-json-cuda/Release/finewiki_17m_ctx256_continued.bin"
```

Para partir exactamente del paso 60.100, puede usarse en su lugar `finewiki_ctx256_step60100.bin`: ya está convertido y tampoco necesita repetir la opción de cambio. Los **53 artefactos preexistentes** mantienen sus hashes; se conservaron también los hashes de diez fuentes protegidas de arquitectura, BPE, DataLoader, lectores y CUDA, y el tamaño/fecha del Parquet. No se usaron comandos Git.

**Límites.** Dos pasos comprueban funcionamiento y actualización, no suficiencia de entrenamiento de las nuevas posiciones ni mejora semántica. La validación a 256 usa otras ventanas/objetivos y tiene otra huella: su pérdida no debe compararse directamente con la referencia histórica a 128. La preparación sigue leyendo y tokenizando el subconjunto configurado completo; no se añade una caché ni se cambia el algoritmo de muestreo. La transición no ajusta automáticamente LR, batch o clipping. No se han cambiado la inferencia, BPE, arquitectura, fórmulas de pérdida o CUDA.

Los cambios de producción se limitan a `apps/gpt_train.cpp`, el registro de pruebas en CMake y las nuevas pruebas. Las evidencias de la ejecución están en [build-context-transition-20261115](../build-context-transition-20261115/).
