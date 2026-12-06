# OffendES: fine-tuning y auditoría C++20/CUDA

Auditoría realizada el 16-11-2026 sobre la RTX 3050 Laptop de 4.096 MiB. Se ejecutaron **cuatro actualizaciones CUDA del modelo real**, repartidas entre dos ramas de prueba: dos pasos continuos y un paso + guardado + reanudación de otro paso. No se ejecutaron los 500 pasos. Las pruebas unitarias emplean modelos sintéticos pequeños, incluyendo un sobreajuste de 50 pasos.

No se modificaron la arquitectura, BPE, DataLoader de ventanas, fórmulas de entrenamiento, kernels ni AdamW. Los 86 archivos protegidos registrados antes del trabajo conservan su SHA-256: checkpoints, vocabularios, metadatos, TSV originales y fuentes matemáticas principales. Evidencia: `build-offendes-20261116/protected-before.json`, `protected-after.json` y `initial-identity.json`.

## Implementación

- `include/mini_gpt/tsv_dataset.hpp` y `src/tsv_dataset.cpp`: lector nativo, sin dependencias nuevas ni conversiones a TXT/JSON. Lee un registro lógico cada vez; para verificar duplicados mantiene los registros y sus índices en memoria. No es un cargador de entrenamiento de memoria constante: conserva los documentos y tokens preparados, como el resto de la infraestructura actual. Los tres TSV locales suman aproximadamente 6,4 MB.
- TSV entrecomillado estricto: BOM UTF-8 opcional, LF/CRLF, tabuladores dentro de comillas, comillas escapadas mediante `""`, saltos de línea dentro de campos, cabeceras únicas y columnas configurables. Valida UTF-8 en todos los campos y el número de columnas. Rechaza ID, etiqueta o texto vacíos/compuestos sólo de espacios ASCII.
- Los errores semánticos abortan por defecto; `--skip-invalid` permite excluir y contar registros inválidos completos. Una estructura de comillas dañada o un registro que supera `--max-record-bytes` aborta siempre: no se puede recuperar con seguridad el límite del siguiente registro. El límite predeterminado es 16.777.216 bytes por registro lógico. `--max-records` limita registros por archivo sólo para depuración.
- `dataset_cli`, `tokenizer_train` y `gpt_train` reconocen `--format tsv` y la extensión `.tsv` con `auto`. Antes, `auto` interpretaba TSV como TXT, incluyendo cabecera y metadatos: se ha corregido esa ruta de entrada.
- `--text-column comment`, `--id-column comment_id`, `--label-column label` y `--tsv-labels NOE,OFP` permiten configurar esquema y categorías. Las etiquetas son literales y sensibles a mayúsculas; una etiqueta seleccionada ausente del entrenamiento se rechaza. No se infieren equivalencias entre datasets.
- Se exigen los tres archivos oficiales. No se generan nuevas particiones; los ratios deben omitirse o ser cero. `--assistant-only` se rechaza: un comentario independiente no contiene roles de asistente.
- El BPE del experimento se carga intacto. El soporte TSV de `tokenizer_train` se comprobó únicamente con un vocabulario sintético nuevo de pruebas; nunca se reentrenó el vocabulario original.

## Inspección de los datos locales

Cabecera real: `comment_id`, `comment`, `influencer`, `influencer_gender`, `media`, `label`. Sólo `comment` se tokeniza; ID y etiqueta sirven para selección, identidad y auditoría. Las demás columnas se validan, pero no entran en el modelo.

Según las [definiciones de los autores de OffendES](https://github.com/fmplaza/OffendES), `NOE` identifica lenguaje malsonante no ofensivo, `OFP` ofensas dirigidas a personas, `OFG` ofensas dirigidas a grupos y `NO` contenido no ofensivo. El experimento selecciona `NOE,OFP` y excluye `OFG`. **La etiqueta OFP no certifica que todo comentario esté libre de referencias o insultos relacionados con identidades protegidas**; haría falta revisión de contenido para establecer esa garantía.

| Categoría | Training original | Dev original | Test original |
|---|---:|---:|---:|
| NO | 13.212 | 64 | 9.651 |
| NOE | 1.235 | 10 | 1.404 |
| OFP | 2.051 | 22 | 2.340 |
| OFG | 212 | 4 | 211 |
| Total | 16.710 | 100 | 13.606 |

El lector nativo procesó los **30.416 registros**, sin errores UTF-8, de columnas o de comillas. Manejó correctamente el registro con un tabulador dentro del comentario entrecomillado.

Se encontraron **17 duplicados de entrenamiento respecto a test**, ninguno dentro de un split ni entre dev y los otros splits. Catorce de los duplicados de entrenamiento tenían etiquetas seleccionadas. Existe una discrepancia de anotación para el ID `55820`: mismo texto e ID, `NO` en entrenamiento y `OFP` en test.

La política predeterminada `--tsv-duplicates error` aborta ante contaminación entre splits. Para este experimento se verificó explícitamente `--tsv-duplicates holdout-first`: conserva test antes que dev, y dev antes que entrenamiento. Descarta el duplicado de menor prioridad **antes de filtrar etiquetas**, incluso si el ejemplar de test tiene una categoría no seleccionada. No mueve registros ni inventa etiquetas. Dentro de una partición conserva la primera aparición. El mismo ID con textos diferentes aborta.

La identidad de texto para deduplicar colapsa espacios ASCII, tabuladores y saltos de línea, conservando mayúsculas, acentos y puntuación. El texto entregado al BPE permanece original. No se garantiza detectar duplicados semánticos, diferencias de normalización Unicode o paráfrasis.

| Split seleccionado | Documentos | NOE | OFP | IDs tokenizados, incluidos límites | Objetivos supervisados | Ventanas T=256 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 3.272 | 1.231 | 2.041 | 118.958 | 115.686 | 3.300 |
| Dev | 32 | 10 | 22 | 1.949 | 1.917 | 32 |
| Test | 3.744 | 1.404 | 2.340 | 147.450 | 143.706 | 3.801 |

Texto seleccionado: 755.714 bytes UTF-8. Huella del dataset preparado: `2e25420cb2a261b1`. No se usó test para optimizar el modelo ni para escoger hiperparámetros.

## Ventanas, máscaras y fórmulas

Se reutiliza el formato de documentos existente: **END + `encode_text(comment)` + END**, con END=`<|end|>` (ID 259). El END inicial es contexto; todos los tokens del cuerpo y el END final son objetivos. No se añaden `<|user|>` ni `<|assistant|>`, ni preguntas ficticias. Una cadena de control literal dentro de un comentario se codifica como texto ordinario mediante `encode_text`.

El objetivo de la posición t es exactamente el ID t+1. Las ventanas pertenecen a un único comentario. En documentos largos se solapa medio contexto para aportar historia y se excluye de la pérdida ese prefijo ya supervisado. No se predice el primer token de otro comentario.

La auditoría independiente recorrió **cada objetivo** de los tres splits preparados y comprobó IDs de entrada/objetivo, máscara, límites y cobertura exactamente una vez. Los 3.272/32/3.744 END finales también se supervisan exactamente una vez. Hay 18 documentos largos en train y 30 en test; dev no contiene ninguno.

Por época completa de entrenamiento: 115.686 objetivos, 3.584 posiciones de contexto solapado excluidas y 725.530 posiciones de padding. La fracción de padding es aproximadamente **85,9 %** de las 844.800 posiciones de las 3.300 ventanas. Dev tiene 6.275 posiciones de padding, 1.917 supervisadas y ningún prefijo solapado.

Para N posiciones activas, la pérdida es la suma de `log(sum(exp(z-max(z)))) + max(z)-z[target]`, dividida entre **N**, no entre B×T. Su derivada es `(softmax(z)-one_hot(target))/N`; las posiciones excluidas tienen derivada cero. La perplejidad es `exp(loss)`. La evaluación agrega por objetivos supervisados, no promedia por igual batches de tamaños efectivos distintos. Una máscara completamente inactiva se rechaza explícitamente, tanto en forward como en backward.

Atención: Q=XWq, K=XWk, V=XWv; escala `1/sqrt(head_dim)`, softmax restando el máximo y causalidad j≤i. Las pruebas controladas de Q/K/V y de modificación de tokens futuros pasan. LayerNorm usa la varianza poblacional de cada posición y epsilon; las dos ramas residuales se incluyen en backward. Los gradientes se acumulan en `backward`; el bucle real llama a `zero_grad` antes de cada paso. Las pruebas verifican acumulación doble, limpieza y reutilización de buffers con máscaras distintas.

El clipping calcula la norma global y escala todos los gradientes por `min(1, 1/norma)`. AdamW conserva momentos de primer/segundo orden, usa corrección de sesgo por paso y decay desacoplado. La política existente aplica decay a matrices y embeddings, excluyendo gamma/beta de LayerNorm. **En este experimento weight decay=0**, el valor predeterminado existente; las pruebas independientes verifican también decay no nulo.

## Evidencia numérica

| Comprobación | Resultado |
|---|---|
| Suite CPU completa | 30/30 pasan |
| Suite CUDA completa | 32/32 pasan |
| TSV sin soporte Parquet/DuckDB | 2/2 pasan |
| Gradient checking, modelo pequeño de dos bloques | 50 coordenadas en 25 tensores; máximo error absoluto CPU 1,34e-5, CUDA 1,60e-5 |
| Diferencias finitas | Paso 0,002; tolerancia 2e-4 + 1,5 % del gradiente numérico |
| Snapshot CPU/CUDA de logits, gradientes, pesos y momentos de prueba | Máxima diferencia absoluta 2,98e-7; criterio 3e-5 + 3e-4 relativo |
| CE independiente B=4,T=256,V=8192, máscaras densas y dispersas | Error de loss 6,77e-7; derivada 4,60e-10 |
| Checkpoint real, primer batch, CE independiente | 6,385336098 frente a 6,385335922; error 1,76e-7 |
| Logits del modelo real CPU/CUDA | Máxima diferencia 9,18e-5; error relativo L2 1,49e-6 |
| Gradientes reales recortados CPU/CUDA, todos los parámetros | Máximo error 5,20e-7; error relativo L2 6,60e-6 |
| AdamW CUDA guardado frente a fórmula independiente en 17.016.576 coordenadas | Máximo error 5,96e-8; error relativo L2 2,37e-8 |

La comparación real CPU usa el mismo primer batch y elimina sólo padding al final común: T=51 en lugar de 256, con los mismos 90 objetivos. Se verificó aparte que el camino CUDA completo T=256 conserva esos logits válidos (diferencia máxima 1,02e-4) y la misma loss a la precisión mostrada. El clipping CPU pasa de norma 7,496648797 a 0,999999999888. CUDA registra 7,496659 antes del clipping.

Se recuperó el gradiente CUDA a partir del primer momento del checkpoint del paso 1, que partía de cero. **13.818.240 coordenadas** presentan primer momento no nulo. Los ceros de embeddings no visitados o posiciones futuras/padding son esperados. Todos los tipos de tensor tienen gradiente no nulo. Esta comparación cubre los 65 tensores reales, además de las diferencias finitas sobre el modelo pequeño; no se han calculado diferencias finitas para los 17 millones de parámetros individualmente.

Hay sensibilidad numérica de Adam cerca de epsilon=1e-8: entre CPU y CUDA, 463 pesos difieren más de 1e-6 tras el primer paso, con máximo 2,09e-5 y error relativo global 2,60e-7. En la coordenada más sensible (`block0.v`), los gradientes son -1,54e-9 y -1,22e-8. La fórmula del optimizador aplicada a los momentos CUDA sigue coincidiendo con su actualización guardada; no se ha cambiado epsilon ni la fórmula para ocultar esta diferencia.

Las reducciones CUDA de embeddings, LayerNorm y atención usan `atomicAdd`: no prometen igualdad bit a bit entre ejecuciones. En el experimento real, dos pasos continuos frente a 1+1 reanudados conservan exactamente el estado de muestreo, época, tokens y contador AdamW=2. Diferencias máximas: pesos 6,48e-6, primer momento 3,71e-8, segundo momento 8,62e-12. Errores relativos L2: 4,19e-8, 3,91e-6 y 3,82e-6. Las pruebas CPU de esa misma propiedad exigen igualdad exacta; las CUDA comprueban tolerancias sobre pesos y momentos. Esto distingue reproducibilidad del muestreo de determinismo aritmético estricto.

## Checkpoint y smoke test

`--init-from` ya existía y se reutiliza. Carga exclusivamente los pesos/arquitectura, exige identidad del tokenizer, crea AdamW nuevo y reinicia el muestreo y los contadores de la etapa. No utiliza el optimizador de OASST2. La fuente registra 11.000 pasos de su etapa conversacional.

El archivo `offendes_zero.bin` es idéntico byte por byte a `oasst2_es_sft_11k.bin`, SHA-256:

`33221005406CE2DA4A7BD13C87E90E16085BDD5A97531B4FD02F1853528C9AD9`

Se comprobaron todos los pesos y todos los momentos iniciales: pesos iguales, momentos exactamente cero, AdamW=0, cursor=0. Tras los dos pasos reanudados se verificaron pesos actualizados, momentos finitos no nulos, AdamW=2 y cursor=8. Los archivos de prueba están en `build-offendes-20261116/`.

| Estado | Training loss del batch | Objetivos | Padding | Norma antes del clipping | Dev loss |
|---|---:|---:|---:|---:|---:|
| Antes de entrenar | — | — | — | — | 6,079803 |
| Paso 1 | 6,385336 | 90 | 934 | 7,496659 | 6,022474 |
| Paso 2, reanudado | 5,413104 | 190 | 834 | 4,336197 | 5,977635 |

Dos evaluaciones desde `offendes_step2.bin` obtienen exactamente **5,977635003**, perplejidad **394,506225586**, sobre los mismos 32 documentos/1.917 objetivos, sin alterar muestreo ni guardar checkpoints. `--validation-samples 64` se limita a las 32 ventanas disponibles; no inventa repeticiones. El manifiesto tiene huella `b8eae8dadd4f9090`. La cobertura muestra 1/10 regiones globales porque los archivos oficiales se concatenan en las coordenadas de metadatos y dev es pequeño; se evalúa **todo dev**, no sólo su primera región.

## Hallazgos y prioridades

| Gravedad / impacto | Tipo | Hallazgo y actuación |
|---|---|---|
| Alto: integridad de datos | Confirmado, corregido | Auto-detección TSV caía en TXT. Ahora hay lectura estructurada y sólo se entrena `comment`. |
| Alto: evaluación contaminada | Confirmado, corregido | 17 duplicados train/test, uno con discrepancia de etiqueta. Política explícita de prioridad a holdouts, comprobada antes del filtro. |
| Alto para el objetivo conversacional | Limitación del dataset | OffendES aporta estilo de comentarios, no relaciones pregunta/respuesta. No demuestra que el GPT vaya a responder con ese estilo en chat. Priorizar datos realmente emparejados o una mezcla de replay OASST2 si se autoriza un experimento posterior. No fabricar turnos. |
| Medio: fiabilidad de métricas | Confirmado | Dev seleccionado sólo tiene 32 comentarios; NLL muy variable y no mide adecuación conversacional ni calidad estilística. Mantener test reservado para evaluación final y preparar prompts de evaluación fijos. |
| Medio: eficiencia | Confirmado | 85,9 % de padding por época. Priorizar recorte dinámico del padding por batch o agrupación por longitud en un cambio independiente, conservando causalidad, máscaras y estado reproducible. No se ha alterado el muestreo. |
| Medio si se exige repetición binaria | Limitación numérica | Reducciones atómicas FP32 y sensibilidad de Adam cerca de epsilon. Una modalidad determinista requeriría reducciones con orden fijo y pruebas nuevas; no es una pérdida del estado del sampler. |
| Medio: calidad del corpus | Limitación | La separación elimina duplicados exactos y de espacios, no paráfrasis; las categorías no certifican ausencia de ataques por identidad. Revisar contenido antes de interpretar el experimento como estilo controlado. |
| Bajo / opcional | Estabilidad y diagnóstico | Mejorar en el futuro el aviso de actualización que actualmente observa una sola coordenada, y el guardado transaccional del conjunto modelo/AdamW/estado. La auditoría actual verifica todos los tensores y las huellas. |
| Opcional, fuera de este cambio | Arquitectura y eficiencia | KV cache de inferencia y menor sincronización/transferencias CUDA podrían acelerar; no corrigen la semántica de estos datos. Cambios como embeddings ligados o posiciones relativas afectarían arquitectura/checkpoints y no se recomiendan como primer paso de este experimento. |

No se ha demostrado un error en las fórmulas de CE, normalización, backpropagation, clipping, AdamW o causalidad en las pruebas ejecutadas. El smoke test verifica funcionamiento técnico; **cuatro actualizaciones no permiten concluir que ya haya aprendido el estilo deseado**. 500 pasos B=4 visitarían 2.000 de las 3.300 ventanas de la primera época, aproximadamente el 61 % de ella.

## Comandos reproducibles

Ejecutar desde la raíz del proyecto. Los comandos de pruebas generan fixtures nuevos. No requieren Python, conversiones ni operaciones de Git.

```powershell
cmake --build .\build-json-cpu --config Release --parallel 4
cmake --build .\build-json-cuda --config Release --parallel 4
ctest --test-dir .\build-json-cpu -C Release --output-on-failure
ctest --test-dir .\build-json-cuda -C Release --output-on-failure

# Usar un nombre de snapshot que no exista.
.\build-json-cpu\Release\training_audit_tests.exe `
  --offendes-shapes --snapshot .\build-offendes-20261116\cpu-reference-new.snapshot
.\build-json-cuda\Release\training_audit_tests.exe `
  --offendes-shapes --compare .\build-offendes-20261116\cpu-reference-new.snapshot

# Sólo lee los artefactos existentes y hace un paso CPU en memoria.
.\build-json-cpu\Release\offendes_audit.exe `
  --zero .\build-offendes-20261116\offendes_zero.bin `
  --step-one .\build-offendes-20261116\offendes_step1.bin

.\build-json-cuda\Release\offendes_audit.exe `
  --zero .\build-offendes-20261116\offendes_zero.bin `
  --forward-only --reference .\build-offendes-20261116\cpu-first-logits.f32

.\build-json-cuda\Release\gpt_train.exe `
  --resume .\build-offendes-20261116\offendes_step2.bin `
  --eval-only --validation-repeats 2
```

Comando preparado para **500 pasos nuevos desde los pesos OASST2**, pendiente de autorización. No parte del smoke test. Las rutas de salida deben seguir libres; el programa rechaza salidas existentes y no se usa `--overwrite`:

```powershell
.\build-json-cuda\Release\gpt_train.exe `
  --init-from .\build-json-cuda\Release\oasst2_es_sft_11k.bin `
  --tokenizer .\build-json-cuda\Release\finewiki_1gb_8192.bpe `
  --corpus .\tests\data\offender\training_set.tsv `
  --validation-corpus .\tests\data\offender\dev_set.tsv `
  --test-corpus .\tests\data\offender\test_set.tsv `
  --format tsv `
  --text-column comment --id-column comment_id --label-column label `
  --tsv-labels NOE,OFP --tsv-duplicates holdout-first `
  --lr 0.00005 --beta1 0.9 --beta2 0.999 --epsilon 0.00000001 `
  --weight-decay 0 --clip 1.0 `
  --batch-size 4 --context-length 256 --seed 42 `
  --steps 500 --log-every 10 --eval-every 50 --save-every 100 `
  --validation-mode distributed --validation-seed 42 --validation-samples 64 `
  --validation-manifest .\build-json-cuda\Release\offendes_noe_ofp_500.validation `
  --output-model .\build-json-cuda\Release\offendes_noe_ofp_500.bin
```

AdamW es el optimizador nativo; `--optimizer` indica un archivo de momentos para reanudación, no un nombre de algoritmo, y no se usa con `--init-from`. `--save-every 100` actualiza periódicamente el **nuevo** destino de este experimento; no crea un archivo histórico por paso ni toca la fuente OASST2. Para preflight sin actualizaciones, usar este mismo comando con `--steps 0 --eval-every 0` y otras rutas de salida nuevas. Para reanudar una etapa existente se usa `--resume` y un destino nuevo, conservando AdamW y el sampler; `--steps` siempre cuenta pasos adicionales.

El nuevo checkpoint registra `mini-gpt-article-v1`: `gpt_chat` lo reconoce como completion y añade END al principio, coincidiendo con el entrenamiento. Ejemplo técnico con el smoke test:

```powershell
.\build-json-cuda\Release\gpt_chat.exe `
  --model .\build-offendes-20261116\offendes_step2.bin `
  --tokenizer .\build-json-cuda\Release\finewiki_1gb_8192.bpe `
  --mode completion --prompt 'Vaya día de mierda, ' `
  --strategy greedy --max-tokens 24
```

El comando de generación anterior se ejecutó correctamente sobre el checkpoint guardado y produjo una continuación de 24 tokens; evidencia en `generation-smoke.log`. Su texto sigue siendo poco coherente: es una comprobación de compatibilidad, no una demostración de mejora estilística tras sólo dos pasos.

Se puede forzar `--mode chat` para comprobar retención del SFT anterior, pero OffendES no entrena ese formato. No interpretar la disminución de loss ni una continuación aislada como una evaluación suficiente del estilo o la adecuación al prompt.

Los logs principales están en `build-offendes-20261116/`: `preflight-2.log`, `math-cpu.log`, `math-cuda.log`, `real-cpu-final.log`, `real-cuda-forward.log`, `real-initialization-verify.log`, `real-resume-numeric.log`, `repeated-validation.log` y `ctest-*-final.log`. Los primeros logs de intentos fallidos se conservan: documentan la discrepancia de etiquetas y el criterio bit a bit que no es apropiado para ejecuciones CUDA independientes.
