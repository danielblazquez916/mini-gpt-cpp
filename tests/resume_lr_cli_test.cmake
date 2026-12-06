# Real CLI regression: all artifacts live in a fresh directory, never user checkpoints.
string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef run_id)
set(work "${BINARY_DIR}/resume_lr_${run_id}")
if(EXISTS "${work}")
    message(FATAL_ERROR "Refusing to reuse LR test directory")
endif()
file(MAKE_DIRECTORY "${work}")
function(run name)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error ENCODING UTF-8 TIMEOUT 90)
    file(WRITE "${work}/${name}.log" "${output}\n${error}")
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${name} failed: ${output}\n${error}")
    endif()
    set(last_output "${output}" PARENT_SCOPE)
endfunction()
function(expect_lr expected)
    if(NOT last_output MATCHES "Learning rate: ${expected}")
        message(FATAL_ERROR "Expected effective LR ${expected}: ${last_output}")
    endif()
endfunction()
file(WRITE "${work}/corpus.txt" "Texto breve para comprobar el optimizador y su reanudación. Cada paso debe conservar el estado y cambiar solo el learning rate indicado.\nOtro ejemplo con suficientes tokens para varias secuencias autoregresivas y pasos reproducibles.\n")
run(tokenizer "${TOKENIZER}" --corpus "${work}/corpus.txt" --vocab-size 276 --validation-ratio 0 --output "${work}/tokenizer.bpe")
run(initial "${TRAIN}" --corpus "${work}/corpus.txt" --tokenizer "${work}/tokenizer.bpe" --validation-ratio 0
    --embedding-dim 8 --num-heads 2 --num-layers 1 --mlp-hidden-dim 16 --max-seq-len 8
    --context-length 8 --batch-size 2 --steps 3 --eval-every 0 --save-every 0
    --lr 0.0007 --beta1 0.8 --beta2 0.95 --epsilon 0.0000001 --weight-decay 0.1
    --output-model "${work}/base.bin")
expect_lr("0.000700")
foreach(file base.bin base_adamw.bin base.bin.data tokenizer.bpe)
    file(SHA256 "${work}/${file}" before_${file})
endforeach()
run(keep "${TRAIN}" --resume "${work}/base.bin" --optimizer "${work}/base_adamw.bin"
    --steps 1 --eval-every 0 --save-every 0 --output-model "${work}/keep.bin")
expect_lr("0.000700")
run(override "${TRAIN}" --resume "${work}/base.bin" --optimizer "${work}/base_adamw.bin"
    --lr 0.0002 --steps 1 --eval-every 0 --save-every 0 --output-model "${work}/override.bin")
expect_lr("0.000200")
run(inherited "${TRAIN}" --resume "${work}/override.bin" --optimizer "${work}/override_adamw.bin"
    --steps 1 --eval-every 0 --save-every 0 --output-model "${work}/inherited.bin")
expect_lr("0.000200")
# The C++ verifier checks all weights, moment tensors, optimizer configuration,
# step counters, sample order, cursors and the LR saved in every binary checkpoint.
run(verify "${VERIFY}" --verify-cli "${work}")
foreach(file base.bin base_adamw.bin base.bin.data tokenizer.bpe)
    file(SHA256 "${work}/${file}" after)
    if(NOT "${before_${file}}" STREQUAL "${after}")
        message(FATAL_ERROR "Resume changed input artifact ${file}")
    endif()
endforeach()
message(STATUS "LR resume pipeline passed; evidence: ${work}")
