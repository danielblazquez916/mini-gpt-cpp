# Auditoría del motor de entrenamiento GPT en la RTX 3050

26 de noviembre de 2026. RTX 3050 Laptop con 4.096 MiB. El checkpoint de partida contiene 49.992.960 parámetros y el estado confirma 22.408 actualizaciones de AdamW. La arquitectura es D=640, 8 bloques, 10 cabezas de dimensión 64, MLP de 2.560, BPE de 8.192 y contexto 256. Las pruebas utilizan salidas independientes bajo `build-engine-audit-20261126`.

## Perfil original y cambios de CUDA

La captura válida de Nsight Systems ejecutó tres pasos del binario original con los pesos de 50 M, B=4 y T=256 sobre un subconjunto de 1 MB del mismo Parquet. Ayuda a atribuir el coste a kernels concretos. Los resultados de rendimiento sobre los 500 MB se midieron aparte, usando los IDs reales del sampler guardado.

| Operación original | Tiempo acumulado de kernels | Fracción del perfil |
|---|---:|---:|
| Atención forward, 72 llamadas | 2,827 s | 59 % |
| Atención backward, 24 llamadas | 1,374 s | 28 % |
| Cross-entropy, 6 llamadas | 0,103 s | ≈2 % |
| LayerNorm forward y backward | 0,117 s | ≈2 % |
| Actualizaciones AdamW, 255 kernels | 0,024 s | <1 % |

Los kernels de atención asignaban un hilo por fila y recorrían las dimensiones internas y las claves en serie. `cudaDeviceSynchronize` contó 4.866 llamadas y 5,07 s de espera acumulada de host. Esa espera incluye trabajo de GPU. El perfil de todo el proceso registra aproximadamente 494 MB CPU→GPU y 642 MB GPU→CPU, incluidos carga, inicialización, comprobaciones y escritura del checkpoint. Las transferencias de los tensores registrados durante el tramo cronometrado se cuentan aparte. Evidencia en `reference-small-trace.nsys-rep` y `reference-nsys-stats.txt`.

- `--cuda-engine fp32` utiliza `cublasSgemmStridedBatched` para calcular las puntuaciones, la combinación de valores y los productos de backward. Un kernel cooperativo calcula softmax causal y otro su derivada. Q, K, V, probabilidades, pesos y momentos siguen en FP32.
- Backward reutiliza el resultado de la atención de la recomputación local del bloque. El perfil original hacía tres forward de atención por bloque y microbatch. Guardar toda la activación del decoder habría aumentado los requisitos de VRAM. La recomputación local conserva un solo bloque de detalles.
- Se reutiliza el handle cuBLAS en los motores optimizados. Los buffers registrados se usan directamente en las operaciones sin reservar un duplicado temporal. Se mantiene un pool por tamaño con un límite para memoria libre retenida y se libera el caché entre escenarios. Las dependencias usan el mismo stream por defecto. Las lecturas a host, las comprobaciones y los límites de microbatch/actualización conservan sus sincronizaciones.
- Cross-entropy calcula loss y derivadas en una pasada de entrenamiento. El kernel optimizado asigna un bloque por fila del vocabulario y reduce en doble precisión para conservar estabilidad. La comprobación de finitud de AdamW y la reducción de la norma global usan una lectura de resultado por conjunto. Siguen verificando todos los tensores antes de escribir.
- `--cuda-engine reference` conserva los kernels originales FP32 de atención y la referencia de GEMM. Comparte las correcciones de loss y almacenamiento. El binario previo está archivado para la comparación estrictamente histórica. La build CPU ofrece además la referencia independiente de backend.
- `--cuda-engine tf32` y `--cuda-engine fp16` son experimentales y se seleccionan explícitamente. Los GEMM lineales usan `cublasGemmEx` con conversión interna TF32 o FP16 y acumulación/salida FP32. Conservan pesos maestros, gradientes acumulados y estados FP32. La atención conserva sus productos FP32. Se eligió primero la integración cuBLAS comprobada. El perfil original concentra el coste en atención, por lo que una migración a cuBLASLt para ajustar algoritmos y epílogos se deja como medición posterior, junto con kernels fusionados de LayerNorm o AdamW. [Documentación cuBLAS de NVIDIA](https://docs.nvidia.com/cuda/cublas/)

En FP16 el loss scaling predeterminado es 128 y se aplica a la derivada. Antes del clipping se desescala el gradiente. Si los logits supervisados o la norma no son finitos, se reinicia el gradiente y se vuelve a usar el mismo grupo reduciendo la escala a la mitad. Si vuelve a fallar en escala 1, se intenta el grupo en FP32. Sólo una actualización exitosa avanza AdamW y el scheduler. El valor de la escala se guarda en los metadatos. La política reduce la escala tras overflow y la mantiene entre actualizaciones válidas. [Guía de precisión mixta de NVIDIA](https://docs.nvidia.com/deeplearning/performance/mixed-precision-training/)

## Acumulación, scheduler y reanudación

`--gradient-accumulation-steps N` agrupa N microbatches para cada incremento de AdamW. Con B=4, N=8 y T=256 son hasta 32 ventanas y 8.192 posiciones. Si el grupo contiene \(n_i\) objetivos en cada microbatch, el backward usa la derivada de su media multiplicada por \(n_i/\sum_j n_j\). La loss informada usa la misma ponderación. Así, todos los objetivos tienen peso \(1/\sum_j n_j\). El código comprueba el recuento contra la máscara antes del backward.

El clipping se aplica una vez al gradiente acumulado y desescalado. Se informa de norma anterior, factor \(\min(1, C/\|g\|)\) y norma esperada tras el escalado. Las pruebas vuelven a calcular la norma del tensor recortado y la comparan con el límite. El log informa de actualizaciones, microsteps, tokens reales, objetivos supervisados y reintentos. Las unidades de `--steps`, `--save-every` y `--eval-every` son actualizaciones efectivas. El resumen separa carga y preparación, cómputo de entrenamiento, validación y guardado.

Un final de época puede producir un grupo con menos de N microbatches. Se aplica su denominador real y se guarda el cursor que lo produjo. Ante Ctrl+C, el proceso termina el grupo efectivo que ya comenzó y guarda el resultado comprometido. Esto acota el retraso a un grupo y permite reanudar sin serializar gradientes parciales. Ante cierre forzoso se vuelve al último checkpoint íntegro y se repite lo posterior a éste.

El LR puede ser constante o usar `--warmup-steps` lineal, `--lr-schedule cosine --decay-steps` y `--min-lr`. El warmup parte del mínimo configurado y llega al LR base en la última actualización del warmup. A continuación el coseno llega al mínimo al final de su número de actualizaciones. Se guardan el LR base, el ancla y la fase a través del contador AdamW. Para iniciar o cambiar un programa de LR en un entrenamiento existente se solicita `--restart-lr-schedule`. El uso histórico de `--lr` con un checkpoint de LR constante sigue funcionando. El binario original devolvía error con LR=0 porque vigilaba el cambio de una única coordenada. La prueba comparativa sobre el mismo checkpoint sintético confirma que el nuevo código completa el paso con pesos byte a byte idénticos y conserva las comprobaciones de finitud. Quedó incorporada como regresión CPU/CUDA. Evidencia en `old-lr-zero.log` y `new-lr-zero.log`.

Los modos de precisión, el recorte y el packing conservan el orden, cursor y RNG del sampler. `--window-overlap` y `--length-bucket` cambian las ventanas o el orden. Para aplicarlos sobre una reanudación hace falta `--reset-window-sampler`, que conserva pesos, momentos, contador y el split verificado, reinicia la permutación de ventanas y registra el paso de la transición. El solapamiento nuevo cambia la identidad del manifiesto de validación. La reanudación comprueba los fingerprints de modelo, optimizador, corpus y tokenizer, y comprueba el manifiesto cuando se reutiliza.

## Ventanas, padding y separación

| Opción | Comportamiento |
|---|---|
| `--batch-layout padded` | Ventanas tradicionales, cada fila se rellena hasta T. |
| `--batch-layout trimmed` | Elimina padding común posterior a la fila más larga. Conserva posiciones y orden. |
| `--batch-layout packed` | Empaqueta las ventanas cortas del mismo microbatch dentro de T mediante best fit, conserva el objetivo desplazado original y reinicia las posiciones por segmento. La atención sólo ve las claves causalmente anteriores de su segmento. |
| `--length-bucket 128` | Ordena de forma estable cada bloque de 128 ventanas previamente barajadas por longitud. Requiere una política explícita al reanudar. |
| `--window-overlap N` | Conserva N posiciones de historia para las ventanas siguientes. El comportamiento anterior usa T/2. |

Para packing se copian cada máscara binaria, cada ID y cada objetivo existente. Los marcadores de artículo y de rol permanecen intactos. La última posición de una ventana conserva su objetivo original, incluido END cuando corresponda. No se construye un nuevo target a partir de la siguiente ventana empaquetada. La historia de los turnos `user` sigue disponible para los objetivos del asistente. Las particiones se formaron antes del DataLoader, cada batch procede de un único split y la validación sigue usando su manifiesto y formato histórico. El CLI exige documentos estructurados para packing. El modo TXT conserva su contrato de flujo continuo.

## Verificación matemática

Se verificó la estructura pre-LayerNorm \(x+\mathrm{Attention}(\mathrm{LN}(x))\) y el segundo residual de MLP con GELU exacta. Los gradientes incluyen ambas ramas residuales. Q, K y V se proyectan de forma independiente, las cabezas se combinan después de multiplicar por los valores y la máscara excluye las claves fuera del segmento o posteriores a la consulta. Se comprobó \(dP=dC\,V^\top\), \(dV=P^\top dC\), la derivada por fila \(P\odot(dP-\langle P,dP\rangle)\) y el factor de escala \(1/\sqrt{d_h}\) antes de las multiplicaciones para \(dQ,dK\).

El log-sum-exp resta el máximo de cada fila antes de exponentiar. Se divide por los objetivos activos, con derivada cero para padding y exclusiones. Las pruebas incluyen logits con desplazamiento común extremo, pérdida de probabilidad por underflow, máscara vacía/completa/parcial, reutilización de buffers, targets corridos un token y normalización independiente de la loss y su gradiente.

El chequeo por diferencias finitas perturba coordenadas de todos los tipos de tensor. Se compara con una referencia log-sum-exp independiente. También se verifican acumulación de dos backward, puesta a cero, LayerNorm, embeddings de token y posición, clipping global, momentos de AdamW, corrección de sesgo y weight decay desacoplado. La prueba con conversaciones usa 31 objetivos y distintos recuentos en los microbatches. Comparó logits, gradientes y pesos de batch normal, acumulación y packing, más invariancia de un segmento cuando se cambia el anterior. Las máximas diferencias de gradiente CPU/CUDA de acumulación y packing en esa prueba son del orden de \(10^{-9}\).

En el checkpoint real, sobre el mismo batch antes de actualizar, se midieron loss/norma del gradiente de 5,73009/3,29229 en referencia, 5,73009/3,29203 en FP32 optimizado, 5,73004/3,35795 en TF32 y 5,73005/3,43126 en FP16. La pérdida por sí sola oculta desviaciones del gradiente. En el caso FP16 la norma sube 4,22 %. Se mantienen TF32 y FP16 como opciones de evaluación y se recomienda FP32 para retomar el modelo.

Los pesos desde cero usan la inicialización uniforme existente en ±0,02, incluyendo las proyecciones residuales. En el batch real la RMS de embeddings es 0,058. Las RMS residuales de los ocho bloques son 39,6 a 51,1, con máximo absoluto observado de 1.159. La LayerNorm final devuelve RMS 0,864 y los gradientes son finitos en los bloques. Las medidas incluyen las posiciones de padding del batch. El gran salto en el primer residual merece monitorización en nuevas etapas, especialmente antes de usar FP16. Las pruebas no identifican un defecto de propagación ni justifican cambiar la inicialización de un checkpoint entrenado. Para comparar inicializadores en una futura etapa desde cero conviene registrar cuantiles de activación y normas por bloque desde el primer paso.

| Verificación | Resultado |
|---|---|
| CTest CPU | 32/32 |
| CTest CUDA | 35/35 |
| Diferencias finitas en FP32 CUDA | 50 coordenadas de 25 tensores, error máximo absoluto 1,44·10⁻⁵ |
| Referencia CPU frente a CUDA FP32 optimizado | Diferencia máxima 2,68·10⁻⁷ en snapshot de logits, gradientes, pesos y momentos del modelo de prueba |
| Cross-entropy B=4, T=256 y V=8.192 | Error de loss 6,76·10⁻⁷ y de gradiente 4,60·10⁻¹⁰ frente a la referencia independiente |
| FP16 en unidad sintética | Diferencia de loss −2,86·10⁻⁶ y error máximo absoluto de gradiente 4,32·10⁻⁵ |
| Overflow provocado en FP16 | 11 reintentos, escala 65.536 → 32 y un solo paso AdamW comprometido |
| Checkpoint y scheduler | Ruta continua y ruta partida coinciden con las tolerancias del backend, el grupo final reducido se aplica con el LR correcto |
| Transición de muestreo | Cambio rechazado sin opción explícita, sampler reiniciado y AdamW preservado con la opción |

La reanudación real del checkpoint en FP32 optimizado reprodujo **5,403621 de NLL y 222,209625 de perplejidad** a seis decimales en su manifiesto de 500 ventanas, con 69.069 objetivos de validación. Se ejecutó una actualización A=8 y se guardó un checkpoint separado en el paso 22.409. El grupo tuvo 8.192 posiciones, 7.672 tokens reales y 4.472 objetivos. El estado guardado registra un avance del cursor de 89.632 a 89.664 y conserva la huella original del manifiesto. La norma se redujo de 1,519416 a 1,000000, con factor 0,658148 y cero reintentos. Se midieron 3,44 s de entrenamiento, 66,41 s de preparación, 63,27 s de validación en tres pases y 15,06 s de guardado. La loss de validación quedó en 5,400361 tras ese paso, un dato de verificación para el smoke test. Evidencia en `real-resume-acc8.log`, `engine-tests-final.log`, `math-cuda-final.log` y los logs de CTest.

Los SHA-256 de los seis archivos de partida coinciden antes y después. Incluyen modelo, AdamW, estado del sampler, manifiesto, tokenizer y Parquet. Evidencia en `protected-after.json`.

## Dataset y uso del contexto

La reconstrucción de los datos coincide con `dataset_fingerprint=030389f1e3598901`. El presupuesto selecciona 499.995.891 bytes, 146.284 artículos de entrenamiento y 16.253 de validación. La auditoría utiliza etiquetas heurísticas mutuamente excluyentes por términos, con prioridad a municipios/demografía. Las proporciones se refieren a esta muestra y este BPE.

| Categoría detectada | Artículos train | Tokens de texto train | Artículos dev | Tokens de texto dev |
|---|---:|---:|---:|---:|
| Municipios y demografía | 17.535 | 8.358.547 | 2.012 | 971.968 |
| Otra geografía | 16.167 | 15.150.564 | 1.778 | 1.726.471 |
| Taxonomía | 18.836 | 5.814.561 | 2.011 | 642.284 |
| Cine y televisión | 9.476 | 11.977.529 | 1.054 | 1.358.350 |
| Otros o sin clasificar | 84.270 | 58.443.261 | 9.398 | 6.507.469 |

En train, 14.002 artículos incluyen «censo» y 18.198 «habitantes» en coincidencias literales. Hay 1.111 repeticiones de prefijos de 160 bytes tras sustituir dígitos por un marcador. Los temas geográficos suponen el 23,6 % de los tokens de texto de train y el 23,7 % de los objetivos ya supervisados. La distribución medida no muestra que el sampler sobrerrepresente esa categoría. Los prefijos son sólo una cota parcial de texto repetitivo.

El sampler se encuentra en la primera época. El cursor consumió 89.632 de 741.990 ventanas, el 12,08 %, y éstas abarcan 49.790 artículos distintos, el 34,04 %. Se reconstruyeron exactamente 21.269.297 tokens reales y 12.082.993 objetivos supervisados. Sólo 6 de 22.408 batches repitieron un artículo dentro del batch y 82 eran enteramente geográficos según la heurística. La cantidad de tokens supervisados está en la misma proporción que la cobertura de ventanas sobre los 99.890.746 objetivos de una época completa.

Se eligieron 48 objetivos a intervalos regulares entre las 416 ventanas elegibles del manifiesto reservado. En los cuatro casos se mantuvo el target y el último token del prompt. El control desordenado permutó los otros 95 tokens con semilla 42. El control de otro documento utilizó 95 tokens de una ventana de un artículo distinto. El control corto retuvo los últimos 16, con las posiciones de una secuencia corta normal.

| Contexto | NLL media | Probabilidad media del target | Targets en los que empeora frente a correcto |
|---|---:|---:|---:|
| Correcto, 96 tokens | 5,31130 | 4,53295 % | — |
| Desordenado | 5,50123 | 3,66080 % | 27/48 |
| Otro documento | 6,50558 | 3,57648 % | 33/48 |
| Reducido a 16 | 5,66148 | 1,36574 % | 30/48 |

El contexto correcto aporta una ventaja medible en predicción. El patrón de generación geográfica es compatible con la frecuencia de artículos y sus fórmulas repetidas, y con la poca cobertura de la primera época. Esta prueba mide distribuciones para objetivos reales, con el mismo modelo y las mismas posiciones objetivo largas. Las generaciones libres sobre prompts fuera de FineWiki requieren una evaluación separada de coherencia temática. Evidencia en `context-distributed.log`.

## Benchmarks y recomendaciones

Los escenarios usan 32 microbatches medidos y dos microbatches previos de calentamiento. Se reinicia cada escenario desde el mismo checkpoint con su AdamW, se conserva el mismo conjunto de 128 ventanas y se cronometra sólo entrenamiento. Bucketing cambia su orden. Se excluyen carga, tokenización, validación y escritura. A=16 tiene dos actualizaciones medidas, suficientes para una comprobación de coste inicial con mayor incertidumbre que A=1. Las muestras de memoria y utilización de `nvidia-smi` corresponden a todo el dispositivo a intervalos de unos 250 ms. La reserva y el pico vivo del pool se registran por proceso aparte y excluyen el runtime y cuBLAS.

| Motor y layout | A | Posiciones/s | Reales/s | Supervisados/s | Microbatch ms | Actualización ms | AdamW ms | Padding | VRAM pico observada MiB | GPU media | Clipping |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Referencia, padded | 1 | 423 | 393 | 226 | 2.377 | 2.421 | 24,0 | 7,1 % | 2.403 | 75,3 % | 32/32 |
| FP32, padded | 1 | 1.549 | 1.439 | 828 | 633 | 661 | 14,4 | 7,1 % | 2.279 | 43,3 % | 32/32 |
| TF32, padded | 1 | 798 | 741 | 426 | 1.249 | 1.283 | 18,2 | 7,1 % | 2.447 | 23,0 % | 32/32 |
| FP16, padded | 1 | 1.739 | 1.615 | 929 | 560 | 589 | 13,9 | 7,1 % | 2.318 | 34,2 % | 32/32 |
| FP32, trimmed | 1 | 1.934 | 1.797 | 1.034 | 503 | 529 | 13,9 | 7,1 % | 2.452 | 48,2 % | 32/32 |
| FP32, packed | 1 | 1.868 | 1.777 | 1.022 | 510 | 535 | 13,4 | 4,9 % | 2.528 | 43,8 % | 32/32 |
| FP32, agrupado y recortado | 1 | 1.656 | 1.637 | 942 | 544 | 581 | 21,2 | 1,1 % | 3.322 | 59,1 % | 32/32 |
| FP32, padded | 4 | 1.874 | 1.741 | 1.002 | 540 | 2.186 | 12,7 | 7,1 % | 2.391 | 39,8 % | 8/8 |
| FP32, padded | 8 | 1.871 | 1.738 | 1.000 | 544 | 4.379 | 13,2 | 7,1 % | 2.411 | 36,3 % | 4/4 |
| FP32, padded | 16 | 2.121 | 1.971 | 1.134 | 481 | 7.724 | 12,4 | 7,1 % | 2.415 | 43,1 % | 0/2 |

El lote medido contiene 30.440 tokens reales y 17.512 objetivos supervisados. Con B=4 y padding fijo hay 32.768 posiciones de cómputo. FP32 optimizado con el mismo layout aumenta **3,66 veces** el throughput supervisado frente a la referencia. Las 32 actualizaciones tardaron 21,15 s frente a 77,48 s. La referencia de la tabla ya comparte el almacenamiento optimizado y la reutilización local de atención. Los 334,42 tokens/s históricos proceden de otra sesión. Conviene distinguirlos de la comparación controlada.

El recorte deja las mismas 32.768 posiciones porque cada microbatch contiene alguna ventana completa. Su duración difiere aun con formas idénticas, lo que acota la variabilidad de estos ensayos. El tramo TF32 presenta intervalos de GPU ociosa y picos de 4,3 s por actualización, coincidiendo con actividad de compilación en el equipo. En la primera ronda, con la ruta anterior a la reducción de sincronizaciones, TF32 y FP32 resultaron similares, 1.096 y 1.078 tokens reales/s. La cifra lenta de la tabla por sí sola no identifica una penalización del formato TF32. FP16 tuvo cero reintentos en esta muestra, con mayor diferencia en los gradientes del lote de control.

El pool vivo alcanzó 1.003 MiB en los casos medidos. La reserva del pool varía con las formas, de 1.034 MiB en FP32 padded a 1.529 MiB con bucketing y recorte. La cifra de VRAM de la tabla incluye el escritorio y otras reservas del driver. El pico es el máximo de las muestras y puede omitir picos entre muestras. No se observaron copias de tensores registrados en el tramo estabilizado. Los IDs y las máscaras sí viajan a la GPU y la loss vuelve al host.

El cálculo de norma para A=8 quedó entre 1,34 y 1,59, con clipping en las cuatro actualizaciones. A=16 quedó entre 0,88 y 0,99 en dos actualizaciones. Las cifras de utilización muestran que hay margen de reducir trabajo de host y sincronizaciones adicionales. El ranking entre layouts y los pequeños cambios de throughput entre A=4 y A=8 requieren repeticiones con temperatura y actividad de host comparables. Evidencia en `benchmark.log`, `benchmark-gpu-summary.csv` y `gpu-samples.csv`.

En cada época completa el solapamiento conserva la misma cantidad de objetivos. Las ventanas solapadas procesan tokens que ya fueron objetivos pero aportan historia para los nuevos. En el experimento de 16 artículos de longitudes de 300–600 IDs seleccionados a lo largo del corpus se recorrieron los mismos 6.325 objetivos, con calentamiento, forward y backward. El orden de ventanas y el contexto de los targets cambian según el solapamiento.

| Solapamiento | Ventanas por época | Tokens reales por época | Historia reprocesada | Objetivos/s en la prueba de 16 artículos |
|---|---:|---:|---:|---:|
| 0 | 467.226 | 99.890.746 | 0 | 1.257 |
| 64 | 558.589 | 126.278.266 | 26.387.520 | 1.159 |
| 128 | 741.990 | 176.141.114 | 76.250.368 | 1.059 |
| 192 | 1.293.873 | 320.227.834 | 220.337.088 | 744 |

Con 128 de solapamiento se dedica el 43,3 % de la secuencia real a historia repetida sobre la época completa. El contexto corto empeora la NLL de la prueba, así que la mejora de throughput con menos historia debe contrastarse luego con pérdida de validación comparable, midiendo también los targets cercanos al reinicio de cada ventana.

Prioridades para la RTX 3050:

1. Continuar con FP32 optimizado, contexto 256, microbatch 4 y LR guardado de 0,0003. Para una comparación directa contra el historial, empezar con A=1, layout padded y el solapamiento guardado. Eso conserva los targets y el tamaño de cada actualización.
2. Probar A=8 por separado usando la cantidad de objetivos supervisados y la exposición al corpus como ejes del experimento. Un aumento de A reduce las veces que se aplica AdamW y su corrección por paso. La frecuencia de clipping cambia y puede influir en cada trayectoria. Los benchmarks cortos no permiten recomendar un cambio de LR o concluir que el modelo converja antes. El clipping habitual de norma 3–7 usa factores aproximadamente 0,33–0,14 con límite 1. AdamW normaliza sus momentos, por lo que ese factor no equivale a multiplicar el LR efectivo en la misma proporción.
3. Usar recorte o packing para lotes de conversaciones cortas después de medir la proporción de padding. FineWiki sólo muestra 7,1 % de padding en este bloque de 128 ventanas. Reducir el padding a 4,9 % con packing cambia poco la carga rectangular y añade máscaras por segmento. Para el dataset conversacional se necesita su propia medición.
4. Mantener TF32 y FP16 optativos hasta validar la estabilidad y la pérdida a igualdad de objetivos supervisados a lo largo de una etapa. Investigar después caché de conversiones FP16, cuBLASLt, kernels de menor granularidad para atención y LayerNorm y evitar la inicialización de buffers cuyo kernel los sobrescribe por completo. La colocación de pesos y momentos FP32 preserva la compatibilidad.

## Comandos PowerShell

Ejecutar desde la raíz del repositorio. Los comandos escriben archivos nuevos. Ajustar `--steps` al número de actualizaciones autorizadas antes de ejecutarlos.

Continuar desde 22.408 con el mismo sampler y LR histórico:

```powershell
.\build-engine-audit-20261126\cuda\Release\gpt_train.exe `
  --resume .\build-json-cuda\Release\finewiki_50m_step30k_final.bin `
  --cuda-engine fp32 --batch-layout padded --gradient-accumulation-steps 1 `
  --steps 100 --log-every 10 --eval-every 50 --save-every 0 `
  --output-model .\build-json-cuda\Release\finewiki_50m_fp32_step22508.bin
```

Para el ensayo A=8 desde el mismo estado, usar `--gradient-accumulation-steps 8` y un destino distinto. El AdamW original usa beta₁=0,9, beta₂=0,999, ε=1e-8 y decay=0,01. Se carga intacto. El checkpoint ya guarda contexto, microbatch, corpus, tokenizer, estado de datos, momentos y manifiesto. Comparar ambos ensayos por objetivos supervisados en el log.

Entrenamiento desde cero cuando exista el JSONL conversacional. El nombre de corpus representa el futuro archivo con registros `messages` de `role` y `content`. Estos 1.000 pasos son un ejemplo de presupuesto. El warmup del 5 % introduce gradualmente el LR base mientras se inicializan los momentos de AdamW. El piso del 10 % permite seguir actualizando al final del ensayo. Son valores de partida para medir, con LR máximo igual al histórico. El corpus y los objetivos supervisados por actualización determinarán si conviene mantenerlos.

```powershell
.\build-engine-audit-20261126\cuda\Release\gpt_train.exe `
  --corpus .\data\conversaciones-es.jsonl --format jsonl --assistant-only `
  --tokenizer .\build-json-cuda\Release\finewiki_1gb_8192.bpe `
  --embedding-dim 640 --num-layers 8 --num-heads 10 --mlp-hidden-dim 2560 `
  --max-seq-len 256 --context-length 256 --batch-size 4 `
  --cuda-engine fp32 --batch-layout packed --gradient-accumulation-steps 8 `
  --lr 0.0003 --lr-schedule cosine --warmup-steps 50 --decay-steps 950 --min-lr 0.00003 `
  --clip 1.0 --weight-decay 0.01 --seed 42 --split-seed 42 --validation-ratio 0.1 `
  --steps 1000 --log-every 10 --eval-every 50 --validation-samples 500 --save-every 100 `
  --output-model .\build-json-cuda\Release\conversaciones_es_50m_1000.bin
```

Reproducir benchmarks y pruebas:

```powershell
ctest --test-dir .\build-engine-audit-20261126\cpu -C Release --output-on-failure
ctest --test-dir .\build-engine-audit-20261126\cuda -C Release --output-on-failure
.\build-engine-audit-20261126\cuda\Release\engine_audit.exe `
  --resume .\build-json-cuda\Release\finewiki_50m_step30k_final.bin --microbatches 32
```
