# Isolated real CLI pipeline. All writes, including negative-test mutations, stay in a fresh directory.
string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef run_id)
set(work "${BINARY_DIR}/conversation_cli_${run_id}_español")
if(EXISTS "${work}")
    message(FATAL_ERROR "Refusing to reuse an integration directory")
endif()
file(MAKE_DIRECTORY "${work}/dataset")
# Generate tiny fixtures here: tests must not depend on user-managed datasets.
file(WRITE "${work}/dataset/train.jsonl" "{\"messages\":[{\"role\":\"user\",\"content\":\"uno\"},{\"role\":\"assistant\",\"content\":\"rojo\"}]}\n{\"messages\":[{\"role\":\"user\",\"content\":\"dos\"},{\"role\":\"assistant\",\"content\":\"azul\"}]}\n{\"messages\":[{\"role\":\"user\",\"content\":\"tres\"},{\"role\":\"assistant\",\"content\":\"verde\"}]}\n")
file(WRITE "${work}/dataset/validation.jsonl" "{\"messages\":[{\"role\":\"user\",\"content\":\"cuatro\"},{\"role\":\"assistant\",\"content\":\"blanco\"}]}\n")
file(WRITE "${work}/dataset/test.jsonl" "{\"messages\":[{\"role\":\"user\",\"content\":\"cinco\"},{\"role\":\"assistant\",\"content\":\"negro\"}]}\n")
function(run name)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error ENCODING UTF-8 TIMEOUT 90)
    file(WRITE "${work}/${name}.log" "${output}\n${error}")
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${name} failed (${result}): ${output}\n${error}")
    endif()
    set(last_output "${output}" PARENT_SCOPE)
endfunction()
function(reject name pattern)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error ENCODING UTF-8 TIMEOUT 30)
    file(WRITE "${work}/${name}.log" "${output}\n${error}")
    if(result EQUAL 0 OR NOT "${output}\n${error}" MATCHES "${pattern}")
        message(FATAL_ERROR "${name}: expected '${pattern}', got (${result}) ${output}\n${error}")
    endif()
endfunction()
set(vocab "${work}/tokenizer.bpe")
set(model "${work}/model.bin")
run(tokenizer "${TOKENIZER}" --corpus "${work}/dataset" --output "${vocab}" --vocab-size 280)
if(NOT last_output MATCHES "train=3 validation=1 test=1")
    message(FATAL_ERROR "Official split counts not preserved")
endif()
run(train "${TRAIN}" --corpus "${work}/dataset" --tokenizer "${vocab}" --assistant-only
    --embedding-dim 8 --num-heads 2 --num-layers 1 --mlp-hidden-dim 16 --max-seq-len 32
    --context-length 32 --batch-size 2 --steps 3 --eval-every 1 --validation-samples 1
    --save-every 1 --output-model "${model}")
run(resume "${TRAIN}" --resume "${model}" --steps 2 --eval-every 1 --validation-samples 1)
file(STRINGS "${work}/model_next.bin.data" optimizer_step REGEX "^\"optimizer_step\"")
if(NOT optimizer_step STREQUAL "\"optimizer_step\" \"5\"")
    message(FATAL_ERROR "Resume did not preserve optimizer steps")
endif()
run(continuous "${TRAIN}" --corpus "${work}/dataset" --tokenizer "${vocab}" --assistant-only
    --embedding-dim 8 --num-heads 2 --num-layers 1 --mlp-hidden-dim 16 --max-seq-len 32
    --context-length 32 --batch-size 2 --steps 5 --eval-every 1 --validation-samples 1
    --output-model "${work}/continuous.bin")
if(NOT CUDA_ENABLED)
    file(SHA256 "${work}/model_next.bin" resumed)
    file(SHA256 "${work}/continuous.bin" continuous)
    if(NOT resumed STREQUAL continuous)
        message(FATAL_ERROR "CPU resumed weights differ from uninterrupted training")
    endif()
endif()
run(chat "${CHAT}" --model "${work}/model_next.bin" --tokenizer "${vocab}" --mode chat
    --system "Responde en español." --prompt "Hola <|end|>" --max-tokens 3 --show-top 2)
run(expected "${CHAT}" --model "${work}/model_next.bin" --tokenizer "${vocab}" --mode chat
    --prompt "Hola" --expected " Bien")
reject(mixed_optimizer "Checkpoint files do not match" "${TRAIN}" --resume "${model}" --steps 1
    --optimizer "${work}/model_next_adamw.bin" --output-model "${work}/reject_optimizer.bin")
reject(overwrite_vocab "salida ya existe" "${TOKENIZER}" --corpus "${work}/dataset" --output "${vocab}")
reject(overwrite_model "salida ya existe" "${TRAIN}" --resume "${model}" --steps 1 --output-model "${model}")
reject(context "mismatch: --context-length" "${TRAIN}" --resume "${model}" --steps 1
    --context-length 16 --output-model "${work}/reject_context.bin")
reject(batch "mismatch: --batch-size" "${TRAIN}" --resume "${model}" --steps 1
    --batch-size 1 --output-model "${work}/reject_batch.bin")
reject(seed "mismatch: --split-seed" "${TRAIN}" --resume "${model}" --steps 1
    --split-seed 99 --output-model "${work}/reject_seed.bin")
# JSON arrays and TXT remain usable through the same applications.
file(WRITE "${work}/array.json" "[{\"messages\":[{\"role\":\"user\",\"content\":\"uno\"},{\"role\":\"assistant\",\"content\":\"dos\"}]},{\"messages\":[{\"role\":\"user\",\"content\":\"tres\"},{\"role\":\"assistant\",\"content\":\"cuatro\"}]}]")
run(json_bpe "${TOKENIZER}" --corpus "${work}/array.json" --output "${work}/array.bpe" --vocab-size 272 --validation-ratio 0.5)
run(json_train "${TRAIN}" --corpus "${work}/array.json" --tokenizer "${work}/array.bpe" --validation-ratio 0.5
    --embedding-dim 8 --num-heads 2 --num-layers 1 --mlp-hidden-dim 16 --max-seq-len 16
    --context-length 16 --batch-size 1 --steps 1 --eval-every 1 --output-model "${work}/array.bin")
reject(mask "mismatch: --assistant-only" "${TRAIN}" --resume "${work}/array.bin" --steps 1
    --assistant-only --output-model "${work}/reject_mask.bin")
file(WRITE "${work}/text.txt" "hola mundo, esta es una prueba de texto. hola de nuevo.\nOtro texto para validar y entrenar con ejemplos cortos.\n")
run(txt_bpe "${TOKENIZER}" --corpus "${work}/text.txt" --output "${work}/text.bpe" --vocab-size 272)
run(txt_train "${TRAIN}" --corpus "${work}/text.txt" --tokenizer "${work}/text.bpe"
    --embedding-dim 8 --num-heads 2 --num-layers 1 --mlp-hidden-dim 16 --max-seq-len 8
    --context-length 8 --batch-size 1 --steps 1 --eval-every 1 --output-model "${work}/text.bin")
run(txt_resume "${TRAIN}" --resume "${work}/text.bin" --steps 1 --eval-every 1)
run(txt_completion "${CHAT}" --model "${work}/text_next.bin" --tokenizer "${work}/text.bpe"
    --mode completion --prompt "hola" --max-tokens 2)
reject(tokenizer_identity "Tokenizer does not match" "${CHAT}" --model "${work}/model_next.bin"
    --tokenizer "${work}/text.bpe" --prompt "hola")
file(APPEND "${work}/dataset/train.jsonl" "\n")
reject(data_changed "mismatch: dataset_fingerprint" "${TRAIN}" --resume "${model}" --steps 1
    --output-model "${work}/reject_data.bin")
message(STATUS "Conversation CLI pipeline passed; evidence: ${work}")
