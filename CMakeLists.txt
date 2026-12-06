cmake_minimum_required(VERSION 3.20)

project(mini_gpt VERSION 0.1 LANGUAGES CXX)

option(MINI_GPT_ENABLE_CUDA "Enable CUDA acceleration with MSVC" ${MSVC})
option(MINI_GPT_ENABLE_PARQUET "Enable native Parquet reading with embedded DuckDB" ${WIN32})
set(DUCKDB_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/duckdb/win-x64" CACHE PATH "DuckDB C library directory (or installation prefix)")
if(MINI_GPT_ENABLE_PARQUET)
    find_path(DUCKDB_INCLUDE_DIR duckdb.h HINTS "${DUCKDB_ROOT}" "${DUCKDB_ROOT}/include" REQUIRED)
    find_library(DUCKDB_LIBRARY NAMES duckdb HINTS "${DUCKDB_ROOT}" "${DUCKDB_ROOT}/lib" REQUIRED)
    add_library(mini_gpt_duckdb UNKNOWN IMPORTED)
    set_target_properties(mini_gpt_duckdb PROPERTIES IMPORTED_LOCATION "${DUCKDB_LIBRARY}" INTERFACE_INCLUDE_DIRECTORIES "${DUCKDB_INCLUDE_DIR}")
    if(WIN32)
        find_file(DUCKDB_RUNTIME duckdb.dll HINTS "${DUCKDB_ROOT}" "${DUCKDB_ROOT}/bin" REQUIRED)
    endif()
endif()

if(MINI_GPT_ENABLE_CUDA)
    if(NOT MSVC)
        message(FATAL_ERROR "CUDA on Windows requires the MSVC host compiler")
    endif()

    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "CUDA Toolkit with NVCC is required")
    endif()

    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

add_library(mini_gpt_tensor STATIC
    src/tensor.cpp
)

if(MSVC)
    add_compile_definitions(NOMINMAX)
endif()

target_include_directories(mini_gpt_tensor
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(mini_gpt_tensor PUBLIC cxx_std_20)
set_target_properties(mini_gpt_tensor PROPERTIES CXX_EXTENSIONS OFF)

if(MINI_GPT_ENABLE_CUDA)
    add_library(mini_gpt_cuda STATIC
        src/cuda/matmul.cu
        src/cuda/engine.cu
        src/cuda/ops.cu
        src/cuda/backward.cu
        src/cuda/memory.cu
        src/cuda/registry.cu
    )

    target_include_directories(mini_gpt_cuda
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(mini_gpt_cuda PUBLIC CUDA::cublas CUDA::cudart)
    target_compile_definitions(mini_gpt_tensor PUBLIC MINI_GPT_ENABLE_CUDA)
    target_link_libraries(mini_gpt_tensor PUBLIC mini_gpt_cuda)
endif()

if(MSVC)
    target_compile_options(mini_gpt_tensor PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_tensor PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_tokenizer STATIC
    src/bpe_tokenizer.cpp
)

target_include_directories(mini_gpt_tokenizer
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(mini_gpt_tokenizer PUBLIC cxx_std_20)
set_target_properties(mini_gpt_tokenizer PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_tokenizer PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_embedding STATIC
    src/embedding.cpp
)

target_include_directories(mini_gpt_embedding
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_embedding PUBLIC mini_gpt_tensor)
target_compile_features(mini_gpt_embedding PUBLIC cxx_std_20)
set_target_properties(mini_gpt_embedding PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_embedding PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_embedding PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_attention STATIC
    src/causal_self_attention.cpp
)

target_include_directories(mini_gpt_attention
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_attention PUBLIC mini_gpt_tensor)
target_compile_features(mini_gpt_attention PUBLIC cxx_std_20)
set_target_properties(mini_gpt_attention PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_attention PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_attention PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_layer_norm STATIC
    src/layer_norm.cpp
)

target_include_directories(mini_gpt_layer_norm
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_layer_norm PUBLIC mini_gpt_tensor)
target_compile_features(mini_gpt_layer_norm PUBLIC cxx_std_20)
set_target_properties(mini_gpt_layer_norm PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_layer_norm PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_layer_norm PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_transformer_block STATIC
    src/transformer_block.cpp
)

target_include_directories(mini_gpt_transformer_block
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_transformer_block
    PUBLIC
        mini_gpt_attention
        mini_gpt_layer_norm
)
target_compile_features(mini_gpt_transformer_block PUBLIC cxx_std_20)
set_target_properties(mini_gpt_transformer_block PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_transformer_block PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_transformer_block PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_gpt STATIC
    src/gpt.cpp
)

target_include_directories(mini_gpt_gpt
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_gpt
    PUBLIC
        mini_gpt_embedding
        mini_gpt_transformer_block
        mini_gpt_tokenizer
)
target_compile_features(mini_gpt_gpt PUBLIC cxx_std_20)
set_target_properties(mini_gpt_gpt PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_gpt PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_gpt PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_loss STATIC
    src/cross_entropy.cpp
)

target_include_directories(mini_gpt_loss
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_loss PUBLIC mini_gpt_tensor)
target_compile_features(mini_gpt_loss PUBLIC cxx_std_20)
set_target_properties(mini_gpt_loss PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_loss PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_loss PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_inference STATIC
    src/inference.cpp
)

target_include_directories(mini_gpt_inference
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_inference PUBLIC mini_gpt_gpt)
target_compile_features(mini_gpt_inference PUBLIC cxx_std_20)
set_target_properties(mini_gpt_inference PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_inference PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_inference PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_backpropagation STATIC
    src/backpropagation.cpp
)

target_include_directories(mini_gpt_backpropagation
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_backpropagation
    PUBLIC
        mini_gpt_gpt
        mini_gpt_loss
)
target_compile_features(mini_gpt_backpropagation PUBLIC cxx_std_20)
set_target_properties(mini_gpt_backpropagation PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_backpropagation PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_backpropagation PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_optimizer STATIC
    src/adamw.cpp
)

target_include_directories(mini_gpt_optimizer
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_optimizer PUBLIC mini_gpt_backpropagation)
target_compile_features(mini_gpt_optimizer PUBLIC cxx_std_20)
set_target_properties(mini_gpt_optimizer PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_optimizer PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_optimizer PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_data STATIC
    src/validation.cpp
    src/parquet_dataset.cpp
    src/tsv_dataset.cpp
    src/data_loader.cpp
    src/training_batch.cpp
    src/json_reader.cpp
    src/conversation_dataset.cpp
    src/oasst2_reader.cpp
    src/conversation.cpp
)

target_include_directories(mini_gpt_data
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_data PUBLIC mini_gpt_tokenizer)
if(MINI_GPT_ENABLE_PARQUET)
    target_compile_definitions(mini_gpt_data PUBLIC MINI_GPT_ENABLE_PARQUET)
    target_link_libraries(mini_gpt_data PRIVATE mini_gpt_duckdb)
endif()
target_compile_features(mini_gpt_data PUBLIC cxx_std_20)
set_target_properties(mini_gpt_data PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_data PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_data PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_cli STATIC
    src/cli.cpp
    src/chat_mode.cpp
    src/dataset_cli.cpp
)

target_include_directories(mini_gpt_cli
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(mini_gpt_cli PUBLIC cxx_std_20)
target_link_libraries(mini_gpt_cli PUBLIC mini_gpt_data)
if(WIN32)
    target_link_libraries(mini_gpt_cli PRIVATE shell32)
endif()
set_target_properties(mini_gpt_cli PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_cli PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_cli PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(tokenizer_train
    apps/tokenizer_train.cpp
)

target_link_libraries(tokenizer_train PRIVATE mini_gpt_cli mini_gpt_data)
target_compile_features(tokenizer_train PRIVATE cxx_std_20)
set_target_properties(tokenizer_train PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(tokenizer_train PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(tokenizer_train PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_training_state STATIC
    src/training_state.cpp
)

target_include_directories(mini_gpt_training_state
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(mini_gpt_training_state PUBLIC mini_gpt_data)
target_compile_features(mini_gpt_training_state PUBLIC cxx_std_20)
set_target_properties(mini_gpt_training_state PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(mini_gpt_training_state PRIVATE /W4 /permissive-)
else()
    target_compile_options(mini_gpt_training_state PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(mini_gpt_training_step STATIC src/training_step.cpp)
target_link_libraries(mini_gpt_training_step PUBLIC mini_gpt_data mini_gpt_optimizer)
target_compile_features(mini_gpt_training_step PUBLIC cxx_std_20)

if(MINI_GPT_ENABLE_CUDA AND MINI_GPT_ENABLE_PARQUET)
    add_executable(engine_audit apps/engine_audit.cpp)
    target_include_directories(engine_audit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(engine_audit PRIVATE mini_gpt_training_step mini_gpt_cli mini_gpt_training_state)
    target_compile_options(engine_audit PRIVATE /W4 /permissive- /utf-8)
    target_sources(engine_audit PRIVATE apps/utf8.manifest)
endif()

add_executable(gpt_train
    apps/gpt_train.cpp
)

target_link_libraries(gpt_train
    PRIVATE
        mini_gpt_cli
        mini_gpt_training_state
        mini_gpt_training_step
        mini_gpt_optimizer
        mini_gpt_tokenizer
)
target_compile_features(gpt_train PRIVATE cxx_std_20)
set_target_properties(gpt_train PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(gpt_train PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(gpt_train PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(gpt_chat
    apps/gpt_chat.cpp
)

add_executable(conversation_audit apps/conversation_audit.cpp)
target_link_libraries(conversation_audit PRIVATE mini_gpt_cli mini_gpt_training_state mini_gpt_inference mini_gpt_loss)
if(MSVC)
    target_compile_options(conversation_audit PRIVATE /W4 /utf-8)
    target_sources(conversation_audit PRIVATE apps/utf8.manifest)
endif()

add_library(mini_gpt_tts STATIC src/tts.cpp src/tts_platform.cpp)
target_link_libraries(mini_gpt_tts PUBLIC mini_gpt_data)
if(WIN32)
    target_link_libraries(mini_gpt_tts PRIVATE winhttp winmm)
endif()
if(MSVC)
    target_compile_options(mini_gpt_tts PRIVATE /W4 /utf-8)
endif()

target_link_libraries(gpt_chat PRIVATE mini_gpt_cli mini_gpt_training_state mini_gpt_inference mini_gpt_gpt mini_gpt_tokenizer mini_gpt_tts)
if(WIN32)
    target_sources(tokenizer_train PRIVATE apps/utf8.manifest)
    target_sources(gpt_train PRIVATE apps/utf8.manifest)
    target_sources(gpt_chat PRIVATE apps/utf8.manifest)
endif()
target_compile_features(gpt_chat PRIVATE cxx_std_20)
set_target_properties(gpt_chat PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(gpt_chat PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(gpt_chat PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(corpus_prepare
    apps/corpus_prepare.cpp
)

target_link_libraries(corpus_prepare PRIVATE mini_gpt_data mini_gpt_gpt)
target_compile_features(corpus_prepare PRIVATE cxx_std_20)
set_target_properties(corpus_prepare PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(corpus_prepare PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(corpus_prepare PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CTest)

add_executable(training_audit apps/training_audit.cpp)
target_include_directories(training_audit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(training_audit PRIVATE mini_gpt_optimizer mini_gpt_inference mini_gpt_cli mini_gpt_training_state)
add_executable(offendes_audit apps/offendes_audit.cpp)
target_include_directories(offendes_audit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(offendes_audit PRIVATE mini_gpt_optimizer mini_gpt_cli mini_gpt_training_state)
if(MSVC)
    target_compile_options(offendes_audit PRIVATE /W4 /permissive- /utf-8)
endif()
if(MSVC)
    target_compile_options(training_audit PRIVATE /W4 /permissive- /utf-8)
endif()
if(WIN32)
    target_sources(training_audit PRIVATE apps/utf8.manifest)
endif()

if(BUILD_TESTING)
    add_executable(chat_audit_tests tests/chat_audit_tests.cpp)
    target_link_libraries(chat_audit_tests PRIVATE mini_gpt_tts mini_gpt_loss)
    if(MSVC)
        target_compile_options(chat_audit_tests PRIVATE /W4 /utf-8)
    endif()
    add_test(NAME chat_audit_tests COMMAND chat_audit_tests)
    add_executable(engine_tests tests/engine_tests.cpp)
    target_link_libraries(engine_tests PRIVATE mini_gpt_training_step)
    if(MSVC)
        target_compile_options(engine_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    add_test(NAME engine_tests COMMAND engine_tests)
    add_test(NAME engine_cli_pipeline COMMAND ${CMAKE_COMMAND}
        "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DTRAIN=$<TARGET_FILE:gpt_train>"
        "-DVERIFY=$<TARGET_FILE:finetune_tests>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/engine_cli_test.cmake")
    set_tests_properties(engine_cli_pipeline PROPERTIES TIMEOUT 180)
    add_executable(tsv_dataset_tests tests/tsv_dataset_tests.cpp)
    target_link_libraries(tsv_dataset_tests PRIVATE mini_gpt_cli)
    if(MSVC)
        target_compile_options(tsv_dataset_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    add_test(NAME tsv_dataset_tests COMMAND tsv_dataset_tests)
    add_test(NAME tsv_cli_pipeline COMMAND ${CMAKE_COMMAND}
        "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DTRAIN=$<TARGET_FILE:gpt_train>" "-DVERIFY=$<TARGET_FILE:finetune_tests>"
        "-DTOKENIZER=$<TARGET_FILE:tokenizer_train>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/tsv_cli_test.cmake")
    set_tests_properties(tsv_cli_pipeline PROPERTIES TIMEOUT 300)
    add_executable(finetune_tests tests/finetune_tests.cpp)
    target_link_libraries(finetune_tests PRIVATE mini_gpt_optimizer mini_gpt_training_state)
    if(MSVC)
        target_compile_options(finetune_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    if(WIN32)
        target_sources(finetune_tests PRIVATE apps/utf8.manifest)
    endif()
    add_test(NAME finetune_tests COMMAND finetune_tests)
    add_test(NAME finetune_cli_pipeline COMMAND ${CMAKE_COMMAND}
        "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DTRAIN=$<TARGET_FILE:gpt_train>" "-DVERIFY=$<TARGET_FILE:finetune_tests>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/finetune_cli_test.cmake")
    set_tests_properties(finetune_cli_pipeline PROPERTIES TIMEOUT 180)

    add_executable(oasst2_tests tests/oasst2_tests.cpp)
    target_link_libraries(oasst2_tests PRIVATE mini_gpt_cli)
    if(MSVC)
        target_compile_options(oasst2_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    if(WIN32)
        target_sources(oasst2_tests PRIVATE apps/utf8.manifest)
    endif()
    add_test(NAME oasst2_tests COMMAND oasst2_tests)

    add_executable(context_transition_tests tests/context_transition_tests.cpp)
    target_link_libraries(context_transition_tests PRIVATE mini_gpt_optimizer mini_gpt_training_state mini_gpt_cli)
    if(MSVC)
        target_compile_options(context_transition_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    if(WIN32)
        target_sources(context_transition_tests PRIVATE apps/utf8.manifest)
    endif()
    if(MINI_GPT_ENABLE_PARQUET)
        target_link_libraries(context_transition_tests PRIVATE mini_gpt_duckdb)
        if(WIN32)
            add_custom_command(TARGET context_transition_tests POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${DUCKDB_RUNTIME}" "$<TARGET_FILE_DIR:context_transition_tests>")
        endif()
    endif()
    add_test(NAME context_transition_tests COMMAND context_transition_tests)
    add_test(NAME context_transition_cli_pipeline COMMAND ${CMAKE_COMMAND}
        "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DTRAIN=$<TARGET_FILE:gpt_train>"
        "-DVERIFY=$<TARGET_FILE:context_transition_tests>" "-DPARQUET_ENABLED=${MINI_GPT_ENABLE_PARQUET}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/context_transition_cli_test.cmake")
    set_tests_properties(context_transition_cli_pipeline PROPERTIES TIMEOUT 180)

    add_executable(validation_tests tests/validation_tests.cpp)
    target_link_libraries(validation_tests PRIVATE mini_gpt_data mini_gpt_training_state mini_gpt_gpt mini_gpt_loss)
    if(MSVC)
        target_compile_options(validation_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    add_test(NAME validation_tests COMMAND validation_tests)
    if(MINI_GPT_ENABLE_PARQUET)
        add_test(NAME validation_cli_pipeline COMMAND ${CMAKE_COMMAND}
            "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DFIXTURE=$<TARGET_FILE:parquet_dataset_tests>"
            "-DTOKENIZER=$<TARGET_FILE:tokenizer_train>" "-DTRAIN=$<TARGET_FILE:gpt_train>"
            "-DVERIFY=$<TARGET_FILE:validation_tests>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/validation_cli_test.cmake")
        set_tests_properties(validation_cli_pipeline PROPERTIES TIMEOUT 180)
    endif()

    add_executable(resume_learning_rate_tests tests/resume_learning_rate_tests.cpp)
    target_link_libraries(resume_learning_rate_tests PRIVATE mini_gpt_optimizer mini_gpt_training_state)
    if(MSVC)
        target_compile_options(resume_learning_rate_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    add_test(NAME resume_learning_rate_tests COMMAND resume_learning_rate_tests)
    add_test(NAME resume_lr_cli_pipeline COMMAND ${CMAKE_COMMAND}
        "-DTOKENIZER=$<TARGET_FILE:tokenizer_train>" "-DTRAIN=$<TARGET_FILE:gpt_train>"
        "-DVERIFY=$<TARGET_FILE:resume_learning_rate_tests>" "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/resume_lr_cli_test.cmake")
    set_tests_properties(resume_lr_cli_pipeline PROPERTIES TIMEOUT 180)

    add_executable(training_audit_tests tests/training_audit_tests.cpp)
    target_include_directories(training_audit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(training_audit_tests PRIVATE mini_gpt_optimizer mini_gpt_inference mini_gpt_cli)
    if(MSVC)
        target_compile_options(training_audit_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    add_test(NAME training_audit_tests COMMAND training_audit_tests)
    if(MINI_GPT_ENABLE_CUDA)
        add_test(NAME training_audit_cuda_fp32 COMMAND training_audit_tests --fast-fp32 --offendes-shapes)
    endif()

    add_test(NAME conversation_cli_pipeline COMMAND ${CMAKE_COMMAND}
        "-DTOKENIZER=$<TARGET_FILE:tokenizer_train>"
        "-DTRAIN=$<TARGET_FILE:gpt_train>" "-DCHAT=$<TARGET_FILE:gpt_chat>"
        "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}" "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        "-DCUDA_ENABLED=${MINI_GPT_ENABLE_CUDA}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/conversation_cli_test.cmake")
    set_tests_properties(conversation_cli_pipeline PROPERTIES TIMEOUT 180)

    add_executable(conversation_pipeline_tests tests/conversation_pipeline_tests.cpp)
    target_link_libraries(conversation_pipeline_tests PRIVATE mini_gpt_data)
    if(MSVC)
        target_compile_options(conversation_pipeline_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    add_test(NAME conversation_pipeline_tests COMMAND conversation_pipeline_tests)

    add_executable(conversation_dataset_tests tests/conversation_dataset_tests.cpp)
    target_link_libraries(conversation_dataset_tests PRIVATE mini_gpt_data)
    if(MSVC)
        target_compile_options(conversation_dataset_tests PRIVATE /W4 /permissive- /utf-8)
    endif()
    add_test(NAME conversation_dataset_tests COMMAND conversation_dataset_tests)

    add_executable(tensor_tests
        tests/tensor_tests.cpp
    )

    target_link_libraries(tensor_tests PRIVATE mini_gpt_tensor)
    set_target_properties(tensor_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(tensor_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(tensor_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME tensor_tests COMMAND tensor_tests)

    add_executable(tokenizer_tests
        tests/tokenizer_tests.cpp
    )

    target_link_libraries(tokenizer_tests PRIVATE mini_gpt_tokenizer)
    target_compile_definitions(tokenizer_tests PRIVATE
        MINI_GPT_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
    )
    set_target_properties(tokenizer_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(tokenizer_tests PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(tokenizer_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME tokenizer_tests COMMAND tokenizer_tests)

    add_executable(embedding_tests
        tests/embedding_tests.cpp
    )

    target_link_libraries(embedding_tests PRIVATE mini_gpt_embedding)
    set_target_properties(embedding_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(embedding_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(embedding_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME embedding_tests COMMAND embedding_tests)

    add_executable(attention_tests
        tests/attention_tests.cpp
    )

    target_link_libraries(attention_tests PRIVATE mini_gpt_attention)
    set_target_properties(attention_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(attention_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(attention_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME attention_tests COMMAND attention_tests)

    add_executable(transformer_block_tests
        tests/transformer_block_tests.cpp
    )

    target_link_libraries(transformer_block_tests PRIVATE mini_gpt_transformer_block)
    set_target_properties(transformer_block_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(transformer_block_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(transformer_block_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME transformer_block_tests COMMAND transformer_block_tests)

    add_executable(gpt_tests
        tests/gpt_tests.cpp
    )

    target_link_libraries(gpt_tests PRIVATE mini_gpt_gpt)
    set_target_properties(gpt_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(gpt_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(gpt_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME gpt_tests COMMAND gpt_tests)

    add_executable(loss_tests
        tests/loss_tests.cpp
    )

    target_link_libraries(loss_tests PRIVATE mini_gpt_loss)
    set_target_properties(loss_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(loss_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(loss_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME loss_tests COMMAND loss_tests)

    add_executable(backpropagation_tests
        tests/backpropagation_tests.cpp
    )

    target_link_libraries(backpropagation_tests PRIVATE mini_gpt_backpropagation)
    set_target_properties(backpropagation_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(backpropagation_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(backpropagation_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME backpropagation_tests COMMAND backpropagation_tests)

    add_executable(optimizer_tests
        tests/optimizer_tests.cpp
    )

    target_link_libraries(optimizer_tests PRIVATE mini_gpt_optimizer)
    set_target_properties(optimizer_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(optimizer_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(optimizer_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME optimizer_tests COMMAND optimizer_tests)

    add_executable(data_loader_tests
        tests/data_loader_tests.cpp
    )

    target_link_libraries(data_loader_tests PRIVATE mini_gpt_data mini_gpt_optimizer)
    set_target_properties(data_loader_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(data_loader_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(data_loader_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME data_loader_tests COMMAND data_loader_tests)

    add_executable(cli_tests
        tests/cli_tests.cpp
    )

    target_link_libraries(cli_tests PRIVATE mini_gpt_cli mini_gpt_training_state)
    set_target_properties(cli_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(cli_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(cli_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME cli_tests COMMAND cli_tests)

    add_executable(inference_tests
        tests/inference_tests.cpp
    )

    target_link_libraries(inference_tests PRIVATE mini_gpt_inference)
    set_target_properties(inference_tests PROPERTIES CXX_EXTENSIONS OFF)

    if(MSVC)
        target_compile_options(inference_tests PRIVATE /W4 /permissive-)
    else()
        target_compile_options(inference_tests PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_test(NAME inference_tests COMMAND inference_tests)

    if(MINI_GPT_ENABLE_CUDA)
        add_executable(cuda_smoke_tests
            tests/cuda_smoke_tests.cu
        )

        target_link_libraries(cuda_smoke_tests PRIVATE CUDA::cudart)
        set_target_properties(cuda_smoke_tests PROPERTIES CUDA_STANDARD 20)
        add_test(NAME cuda_smoke_tests COMMAND cuda_smoke_tests)

        add_executable(cuda_matmul_tests
            tests/cuda_matmul_tests.cpp
        )

        target_link_libraries(cuda_matmul_tests PRIVATE mini_gpt_tensor)
        set_target_properties(cuda_matmul_tests PROPERTIES CXX_EXTENSIONS OFF)
        add_test(NAME cuda_matmul_tests COMMAND cuda_matmul_tests)

    endif()
endif()

# Native Parquet tests write their own small ZSTD fixtures; no downloaded data needed.
add_executable(parquet_inspect apps/parquet_inspect.cpp)
target_link_libraries(parquet_inspect PRIVATE mini_gpt_cli)
if(WIN32)
    target_sources(parquet_inspect PRIVATE apps/utf8.manifest)
endif()
if(BUILD_TESTING)
    add_executable(bpe_scaling_tests tests/bpe_scaling_tests.cpp)
    target_link_libraries(bpe_scaling_tests PRIVATE mini_gpt_tokenizer)
    if(MSVC)
        target_compile_options(bpe_scaling_tests PRIVATE /utf-8 /W4)
    endif()
    add_test(NAME bpe_scaling_tests COMMAND bpe_scaling_tests)
endif()
if(BUILD_TESTING AND MINI_GPT_ENABLE_PARQUET)
    add_executable(daily_dialog_checks tests/daily_dialog_checks.cpp)
    target_link_libraries(daily_dialog_checks PRIVATE mini_gpt_cli mini_gpt_optimizer)
    if(WIN32)
        target_sources(daily_dialog_checks PRIVATE apps/utf8.manifest)
    endif()
    if(MSVC)
        target_compile_options(daily_dialog_checks PRIVATE /utf-8 /W4)
    endif()
    add_executable(parquet_dataset_tests tests/parquet_dataset_tests.cpp)
    target_link_libraries(parquet_dataset_tests PRIVATE mini_gpt_data mini_gpt_duckdb)
    if(WIN32)
        target_sources(parquet_dataset_tests PRIVATE apps/utf8.manifest)
    endif()
    if(MSVC)
        target_compile_options(parquet_dataset_tests PRIVATE /utf-8 /W4)
    endif()
    add_test(NAME parquet_dataset_tests COMMAND parquet_dataset_tests)
    add_test(NAME parquet_cli_pipeline COMMAND ${CMAKE_COMMAND}
        -DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}
        -DFIXTURE=$<TARGET_FILE:parquet_dataset_tests>
        -DTOKENIZER=$<TARGET_FILE:tokenizer_train> -DTRAIN=$<TARGET_FILE:gpt_train>
        -DCHAT=$<TARGET_FILE:gpt_chat> -DCUDA_ENABLED=${MINI_GPT_ENABLE_CUDA}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/parquet_cli_test.cmake)
endif()

if(MINI_GPT_ENABLE_PARQUET AND WIN32)
    get_property(mini_gpt_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(mini_gpt_target IN LISTS mini_gpt_targets)
        get_target_property(mini_gpt_type ${mini_gpt_target} TYPE)
        if(mini_gpt_type STREQUAL "EXECUTABLE")
            add_custom_command(TARGET ${mini_gpt_target} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${DUCKDB_RUNTIME}" "$<TARGET_FILE_DIR:${mini_gpt_target}>/duckdb.dll")
        endif()
    endforeach()
endif()
