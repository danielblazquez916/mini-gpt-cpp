`gpt_train` permite cambiar el learning rate al reanudar sin reiniciar AdamW. Si se proporciona `--lr`, ese valor sustituye el guardado en el optimizador. Si se omite, se conserva el del checkpoint, aunque sea distinto del valor predeterminado para un entrenamiento nuevo.

**Causa corregida.** La aplicación leía `--lr` dentro de `optimizer_config`, pero esa configuración solo se pasaba al constructor usado al entrenar desde cero. En la rama de reanudación, `AdamW::load` recuperaba su propia configuración del archivo y el valor solicitado se descartaba. El mensaje mostraba correctamente el valor que realmente seguía usando AdamW; el fallo estaba en no aplicar la opción explícita.

**Cambio.** `AdamW::set_learning_rate(float)` valida el valor con las reglas existentes y modifica únicamente `config_.learning_rate`. No reconstruye el optimizador ni altera pesos, gradientes, momentos, enlaces a parámetros, flags de weight decay, betas, epsilon o contador. Una entrada negativa o no finita se rechaza sin modificar el estado.

`gpt_train` registra si `--lr` se indicó antes de restaurar argumentos desde los metadatos. Después de cargar el optimizador aplica el setter solo en ese caso. El registro inicial continúa consultando `optimizer.config().learning_rate`, que es también el valor pasado a las actualizaciones CPU/CUDA, y se vacía inmediatamente a la salida.

El nuevo LR se guarda en el archivo del optimizador (`*_adamw.bin`) mediante la serialización existente. No cambia la versión del formato binario ni se añade una restricción de LR a la configuración de los datos. Los checkpoints anteriores siguen siendo compatibles. Los pesos y el estado de muestreo se cargan y guardan por las rutas anteriores.

**Uso desde la raíz del proyecto.** Elegir un nombre de salida nuevo:

```powershell
.\build-json-cuda\Release\gpt_train.exe --resume "ruta/modelo.bin" --optimizer "ruta/modelo_adamw.bin" --lr 0.0002 --steps 10 --output-model "ruta/modelo_lr0002.bin"
```

Mostrará `Learning rate: 0.000200`. Para conservar el LR que esté guardado:

```powershell
.\build-json-cuda\Release\gpt_train.exe --resume "ruta/modelo.bin" --optimizer "ruta/modelo_adamw.bin" --steps 10 --output-model "ruta/modelo_continuado.bin"
```

Si después se reanuda `modelo_lr0002.bin` sin `--lr`, el optimizador asociado conserva `0.0002`. Se mantienen las protecciones de sobrescritura. El nombre de `--optimizer` debe corresponder al checkpoint y sus metadatos.

**Validación del 14/11/2026.** La regresión se ejecutó antes de corregir la aplicación: un optimizador guardado con LR `0.0007` siguió mostrando y usando `0.0007` al pedir `--lr 0.0002`. Se usa un valor inicial diferente del predeterminado para detectar también una sustitución accidental por `0.0003` cuando se omite la opción.

Las nuevas pruebas `resume_learning_rate_tests` y `resume_lr_cli_pipeline` se ejecutan tanto en CPU como en CUDA:

- Guardar/cargar sin override conserva el LR, los momentos y el contador.
- Cambiar únicamente el LR preserva exactamente pesos, gradientes, momentos y demás configuración antes del siguiente paso.
- Las actualizaciones numéricas de AdamW, con y sin weight decay, coinciden con una referencia independiente después del cambio.
- Los valores negativos, NaN e infinitos se rechazan sin modificar el estado.
- La aplicación real crea un modelo diminuto y un checkpoint con tres pasos, y reanuda dos ramas desde ese mismo punto: sin `--lr`, y con `--lr 0.0002`, ambas con `--optimizer` explícito.
- Se comprueban todos los tensores de pesos: después del primer paso, las diferencias producidas por las dos ramas escalan según `0.0002 / 0.0007`, con momentos coincidentes y el contador en cuatro. El error máximo de esa relación fue `6.81199e-08` en CPU y CUDA, dentro del redondeo FP32.
- Se vuelve a reanudar el checkpoint modificado sin indicar LR: muestra y carga `0.0002` y avanza al paso cinco. Se verifican los valores guardados leyendo los binarios de AdamW.
- Se comprueban permutaciones, generador, cursores, época, tokens procesados y fingerprints de los checkpoints, junto con la integridad de los archivos de entrada.

Estas pruebas usan corpus y checkpoints pequeños creados en directorios nuevos del build. No reentrenan ni escriben sobre los modelos del usuario. Los momentos evolucionan normalmente durante cada actualización; lo que se preserva al cambiar el LR es su estado previo, sin reiniciarlo.

Pasó la suite completa: **21/21 pruebas CPU** y **23/23 CUDA**. Comandos:

```powershell
cmake --build build-json-cpu --config Release --parallel 4
cmake --build build-json-cuda --config Release --parallel 4
ctest --test-dir build-json-cpu -C Release --output-on-failure
ctest --test-dir build-json-cuda -C Release --output-on-failure
```

Para ejecutar solo las regresiones nuevas, añadir `-R "^(resume_learning_rate_tests|resume_lr_cli_pipeline)$"` a CTest.

Las evidencias de esta ejecución están en [build-lr-validation-20261114](../build-lr-validation-20261114/). Se conservaron los SHA-256 de los 16 checkpoints/vocabularios existentes en `build-json-cuda/Release`, las fuentes de arquitectura/tokenizador/lectores protegidas y el tamaño/fecha del dataset. No se modificó la arquitectura, el tokenizador ni el corpus, ni se ejecutaron comandos Git.
