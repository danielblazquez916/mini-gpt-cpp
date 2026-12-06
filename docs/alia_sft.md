# ALIA-2606-SFT en español

El preset `--format parquet --dataset-schema alia-sft` lee directamente los cuatro `train-*.parquet` de `tests/data/ALIA` con DuckDB. Las cinco columnas de los cuatro shards son `id`, `task`, `lang`, `dataset_name` y `messages`. Las cuatro primeras son VARCHAR. `messages` es una lista nativa de estructuras con `content` y `role` VARCHAR. El lector proyecta las columnas por bloques, conserva el orden y los roles explícitos y entrega las conversaciones a la misma plantilla BPE y al mismo DataLoader que JSONL.

## Selección y particiones

De 713.619 filas, 133.713 están etiquetadas exactamente con `lang='es'`. El lector descarta 68.119 filas de la tarea o fuente matemática y 24.560 de tareas ajenas a la selección. Prioriza chat, preguntas generales sin pasajes de referencia, diálogos de varios turnos y peticiones creativas. Entre los 41.034 candidatos restantes elimina 805 con indicios de matemáticas avanzadas, como ecuaciones diferenciales o varias fórmulas LaTeX en un mensaje. El filtro textual es heurístico.

Se conserva una fila por cada primera pregunta tras normalizar espacios y mayúsculas ASCII. Si hay versiones distintas, se conserva la de más turnos y los empates se resuelven por ID. Se eliminaron 7.244 filas en esa etapa y 0 por estructura inválida.

La semilla 42 ordena grupos deterministas. Dos conversaciones que comparten texto normalizado de al menos 48 bytes en un turno de usuario o asistente se mantienen en la misma partición, incluso si están relacionadas a través de una tercera conversación. Se comprobaron los grupos y los textos reutilizados en la salida real. Las coincidencias de expresiones breves pueden ocurrir de forma natural y el agrupamiento léxico deja fuera las paráfrasis.

| Split | Conversaciones |
|---|---:|
| Train | 29.687 |
| Validation | 1.649 |
| Test | 1.649 |
| **Total** | **32.985** |

Hay **57.463** mensajes por rol, con **56.716** preguntas o peticiones únicas y **57.217** respuestas únicas tras normalizar. **9.464** conversaciones tienen varias respuestas. El [fichero BPE](../build-alia-sft/Release/alia_sft_es_8192.bpe) se aprendió solo de train y contiene 8.192 entradas, con 7.932 fusiones. Su SHA-256 es `c4520bfa3b849f1b99392125e4a5bee835f7f928893f7f659fabe4e076f96684`.

| Tarea original retenida | Conversaciones |
|---|---:|
| `chat` | 16.809 |
| `qa` | 11.422 |
| `multi-turn` | 1.942 |
| `context-free_qa` | 1.914 |
| `brainstorming` | 664 |
| `generation` | 234 |

Los indicadores de tema en los mensajes del usuario detectan 3.449 conversaciones cotidianas, 3.259 de tecnología y 168 con señales explícitas de humor. Las etiquetas de palabras clave pueden solaparse. El humor explícito es minoritario y la distribución principal de tareas se basa en los metadatos.

## Tokens y longitudes

Los recuentos incluyen `<|user|>`, `<|assistant|>`, `<|eot|>`, `<|end|>` y el espaciado de la plantilla.

| Split | Tokens BPE | Media | Mediana | P95 | Máximo | Cabe en 256 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 24.216.886 | 815,74 | 418 | 2.747 | 48.144 | 27,01 % |
| Validation | 1.385.287 | 840,08 | 424 | 3.061 | 27.895 | 27,96 % |
| Test | 1.397.873 | 847,71 | 426 | 3.060 | 27.387 | 26,38 % |
| **Total** | **27.000.046** | **818,56** | **419** | **2.771** | **48.144** | **27,02 %** |

El P90 global es 1.640 y el P99 es 7.526. El DataLoader conserva las conversaciones largas en la misma partición y las procesa en ventanas solapadas. El modelo dispone de hasta 256 posiciones por ventana.

| Split | Ventanas | Objetivos supervisados con ambos roles |
|---|---:|---:|
| Train | 178.058 | 24.187.199 |
| Validation | 10.190 | 1.383.638 |
| Test | 10.308 | 1.396.224 |

En cada split, la suma de objetivos coincide exactamente con los tokens de las conversaciones menos un token inicial por conversación. El solapamiento aporta contexto sin volver a supervisar los mismos objetivos.

## Verificación

- Las pruebas de Parquet y CLI pasaron 2/2. Los fixtures cubren el idioma, la selección matemática, roles, duplicados y agrupamiento.
- La generación del BPE y el comprobador obtuvieron la misma huella del dataset, `38596506d38cdc5a`. Los 32.985 primeros mensajes de usuario son únicos tras normalizar. La comprobación recorrió 110.543 turnos sustantivos distintos y verificó que ninguno cruza los splits.
- Con el BPE publicado se compararon ocho microbatches de cuatro conversaciones reales empaquetadas en CUDA FP32 optimizado con un batch de referencia. Se comprobó el desplazamiento de objetivos en los segmentos y se repitió la prueba con `--assistant-only`. Las diferencias máximas fueron `3,34e-7` en pérdida y `1,49e-8` en gradiente. Se usó un GPT pequeño para la comparación numérica, sin AdamW ni actualizaciones.

## Comandos

Desde la raíz del proyecto, en PowerShell.

```powershell
cmake -S . -B build-alia-sft -G 'Visual Studio 17 2022' -A x64 -DMINI_GPT_ENABLE_CUDA=ON -DMINI_GPT_ENABLE_PARQUET=ON
cmake --build build-alia-sft --config Release --parallel 4 --target tokenizer_train gpt_train daily_dialog_checks parquet_dataset_tests cli_tests
ctest --test-dir build-alia-sft -C Release --output-on-failure -R '^(parquet_dataset_tests|cli_tests)$'

$bin = '.\build-alia-sft\Release'
$data = '.\tests\data\ALIA'
$bpe = "$bin\alia_sft_es_8192.bpe"
$datasetArgs = @(
  '--corpus', $data, '--format', 'parquet', '--dataset-schema', 'alia-sft',
  '--language', 'es', '--validation-ratio', '0.05', '--test-ratio', '0.05', '--split-seed', '42'
)

# Regenerar el BPE con destino nuevo.
$newBpe = ".\build-alia-sft\alia_sft_es_8192_$([guid]::NewGuid().ToString('N')).bpe"
& "$bin\tokenizer_train.exe" @datasetArgs --vocab-size 8192 --output $newBpe

# Medir el corpus y verificar CUDA con el BPE entregado, sin optimizador.
& "$bin\daily_dialog_checks.exe" --alia $data $bpe
```

Para un futuro entrenamiento desde cero, elegir el número de actualizaciones de AdamW. Omitir `--assistant-only` supervisa ambos roles.

```powershell
$steps = [int](Read-Host 'Número de pasos de AdamW')
& "$bin\gpt_train.exe" @datasetArgs `
  --tokenizer $bpe `
  --embedding-dim 640 --num-layers 8 --num-heads 10 --mlp-hidden-dim 2560 `
  --max-seq-len 256 --context-length 256 --batch-size 4 `
  --gradient-accumulation-steps 8 --batch-layout packed --cuda-engine fp32 `
  --lr 0.0003 --steps $steps --output-model "$bin\alia_sft_fp32_scratch.bin"
```
