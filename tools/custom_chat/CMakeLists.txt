cmake_minimum_required(VERSION 3.20)
project(custom_chat_pipeline LANGUAGES CXX)

set(MINI_GPT_ENABLE_CUDA OFF CACHE BOOL "The dataset pipeline runs on CPU.")
set(MINI_GPT_ENABLE_PARQUET OFF CACHE BOOL "The dataset pipeline reads JSONL.")
set(BUILD_TESTING OFF CACHE BOOL "Build only the requested pipeline and its dependencies.")
add_subdirectory(../.. mini-gpt EXCLUDE_FROM_ALL)

add_executable(custom_chat_pipeline pipeline.cpp)
target_link_libraries(custom_chat_pipeline PRIVATE mini_gpt_data)
if(MSVC)
    target_compile_options(custom_chat_pipeline PRIVATE /W4 /permissive- /utf-8)
    target_sources(custom_chat_pipeline PRIVATE ../../apps/utf8.manifest)
endif()

enable_testing()
add_test(NAME custom_chat_pipeline_self_test COMMAND custom_chat_pipeline --self-test)
