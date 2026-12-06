# DailyDialog español en Parquet

Mini GPT admite los tres Parquet oficiales con `--format parquet --dataset-schema dailydialog-es`. El lector de DuckDB proyecta `dialog` y `dialog_es` por bloques. Entrega conversaciones al mismo DataLoader que usa JSONL y aplica la plantilla `mini-gpt-chat-v1` de BPE e inferencia.

## Reconstrucción

Los archivos contienen `dialog` y `dialog_es` como VARCHAR, `act_label` y `emotion_label` como BIGINT y sus dos etiquetas de texto como VARCHAR. `dialog` concatena prefijos del original inglés, con `  |  ` entre turnos. Los 89.861 prefijos de más de un turno prolongan exactamente la fila anterior de su cadena. El español traduce cada prefijo como un bloque y puede modificar o perder frases de los turnos anteriores. Hay 69 traducciones nulas.

El lector identifica las cadenas con el inglés y localiza el turno español añadido a cada prefijo. Primero busca coincidencia literal. Si la redacción cambia, busca un límite de frase con alineación léxica cercana y única. La longitud del turno inglés ayuda a descartar cortes incompatibles. Se conserva un solo tramo inicial por cadena y se alternan `user` y `assistant`. Al perder un límite, el lector termina el tramo recuperable. Se retira un posible usuario final suelto para cumplir el contrato de la plantilla. El proceso es heurístico, porque el Parquet no contiene turnos españoles alineados.

| Split | Filas | Cadenas | Conservadas | Sin un par recuperable | Duplicados dentro | Copias en varios splits retiradas |
|---|---:|---:|---:|---:|---:|---:|
| Train | 87.170 | 11.118 | 6.995 | 3.389 | 531 | 203 |
| Validation | 8.069 | 1.000 | 704 | 290 | 2 | 4 |
| Test | 7.740 | 1.000 | 696 | 301 | 3 | 0 |
| **Total** | **102.979** | **13.118** | **8.395** | **3.980** | **536** | **207** |

Se encontraron 5.685 cadenas con un tramo emparejado recuperable y con turnos posteriores sin localizar, antes de deduplicar. El recuento final conserva 35.932 turnos. Las divisiones del dataset se mantienen. Cuando hay copias exactas por diálogo inglés completo o conversación española recuperada, se conserva la copia de su split original con prioridad test, validation y train. El inglés sirve para reconstruir y deduplicar. BPE aprende únicamente de los mensajes españoles conservados en train.

## Comparación BPE

Los dos vocabularios se guardaron en `build-daily-dialog/Release/`. Contienen 3.836 y 7.932 fusiones respectivamente, además de 256 bytes y cuatro tokens especiales. Regeneré ambos y obtuve los mismos SHA-256. Verifiqué la ida y vuelta de todos los mensajes en los tres splits.

| Medida sobre los tres splits | 4.096 | 8.192 |
|---|---:|---:|
| Tokens de train | 536.051 | 461.820 |
| Tokens de validation | 54.288 | 47.203 |
| Tokens de test | 52.583 | 45.768 |
| Tokens totales con delimitadores | 642.922 | 554.791 |
| Tokens de texto por palabra | 1,325 | 1,103 |
| Tokens por conversación | 76,58 | 66,09 |
| Conversaciones de hasta 256 tokens | 8.346 (99,42 %) | 8.391 (99,95 %) |
| Piezas BPE que tocan una palabra, media | 1,476 | 1,323 |
| Palabras fragmentadas | 30,83 % | 23,39 % |
| Palabras con tilde, diéresis o ñ fragmentadas | 38,28 % | 28,89 % |

La métrica por palabra cuenta los tokens del cuerpo tal como se codifica en la plantilla, incluyendo espaciado y puntuación. La fragmentación cuenta las piezas que solapan cada palabra en su mensaje real. Una pieza puede incluir más de una palabra.

Ejemplos de validación, mostrando los cortes dentro de las palabras y omitiendo el espaciado del token.

| Texto original | 4.096 | 8.192 |
|---|---|---|
| «Hay uno. 5 cuadras de aquí?» | `cu` · `adr` · `as de` | `cuadr` · `as de` |
| «Bueno, eso es demasiado lejos. ¿Puedes cambiar algo de dinero para mí?» | `. ¿P` · `uedes` | `. ¿Puedes` |
| «Seguramente, por supuesto. ¿Qué tipo de moneda tienes?» | `moned` · `a` | `moneda` |

Para este corpus y la RTX 3050 de 4 GB, usaría **4.096** como primer punto de partida. Cubre el 99,42 % de las conversaciones completas con el contexto elegido y mantiene las dos matrices de vocabulario y los logits más pequeños. Con la arquitectura solicitada son 44.750.080 parámetros frente a 49.992.960. Ocho mil ciento noventa y dos compacta el corpus un 13,71 % y reduce la fragmentación. La comparación mide tokenización y coste estructural. La calidad aprendida y el rendimiento a escala completa quedan por comprobar durante un entrenamiento autorizado.

## Verificación y comandos

Se comprobó el lector con Parquet de prueba, incluyendo reescrituras, traducciones incompletas, prefijos rotos y duplicados en splits. Las pruebas CLI verifican el tipo de dataset, configuración de checkpoint y la separación de particiones. En la RTX 3050, para cada BPE y cada máscara, se compararon ocho microbatches de cuatro conversaciones reales empaquetadas con un batch de referencia equivalente. Se comprobaron los segmentos, los objetivos y los cuatro tokens especiales. La mayor diferencia fue `2,83e-7` en loss y `3,73e-8` en gradiente. La comprobación fue numérica con un modelo pequeño, sin AdamW ni actualizaciones.

Desde la raíz del proyecto:

```powershell
cmake -S . -B build-daily-dialog -G 'Visual Studio 17 2022' -A x64 -DMINI_GPT_ENABLE_CUDA=ON -DMINI_GPT_ENABLE_PARQUET=ON
cmake --build build-daily-dialog --config Release --parallel 4 --target tokenizer_train gpt_train daily_dialog_checks parquet_dataset_tests cli_tests
ctest --test-dir build-daily-dialog -C Release --output-on-failure -R '^(parquet_dataset_tests|cli_tests)$'

$exe = '.\build-daily-dialog\Release'
$data = '.\tests\data\new_conversations'
$train = Join-Path $data 'train-00000-of-00001.parquet'
$validation = Join-Path $data 'validation-00000-of-00001.parquet'
$test = Join-Path $data 'test-00000-of-00001.parquet'
$datasetArgs = @(
  '--corpus', $train, '--validation-corpus', $validation, '--test-corpus', $test,
  '--format', 'parquet', '--dataset-schema', 'dailydialog-es'
)

# La comprobación abre los BPE publicados.
& "$exe\daily_dialog_checks.exe" $train $validation $test "$exe\daily_dialog_4096.bpe" "$exe\daily_dialog_8192.bpe"

# Regeneración opcional en rutas nuevas.
foreach ($size in 4096,8192) {
    $out = ".\build-daily-dialog\daily_dialog_${size}_$([guid]::NewGuid().ToString('N')).bpe"
    & "$exe\tokenizer_train.exe" @datasetArgs --vocab-size $size --output $out
    if ($LASTEXITCODE -ne 0) { throw "Falló la creación del BPE de $size" }
}
```

Comando para el futuro entrenamiento desde cero. Elegir el número de actualizaciones de AdamW en `$steps`. Omitir `--assistant-only` mantiene la supervisión autoregresiva de ambos roles.

```powershell
$steps = [int](Read-Host 'Número de pasos de AdamW')
& "$exe\gpt_train.exe" @datasetArgs `
  --tokenizer "$exe\daily_dialog_4096.bpe" `
  --embedding-dim 640 --num-layers 8 --num-heads 10 --mlp-hidden-dim 2560 `
  --max-seq-len 256 --context-length 256 --batch-size 4 `
  --gradient-accumulation-steps 8 --cuda-engine fp32 --batch-layout packed `
  --lr 0.0003 --steps $steps --output-model "$exe\daily_dialog_fp32_4096_scratch.bin"
```
