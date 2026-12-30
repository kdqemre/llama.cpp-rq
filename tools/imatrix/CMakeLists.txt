set(TARGET llama-imatrix)
add_executable(${TARGET} imatrix.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# Full-K Hessian toplama (--rq-fullk-out) CUDA/cuBLAS gerektirir.
if (GGML_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(${TARGET} PRIVATE RQ_FULLK_ENABLE_CUDA)
    target_include_directories(${TARGET} PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(${TARGET} PRIVATE CUDA::cudart CUDA::cublas)
endif()

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

if (CMAKE_SYSTEM_NAME MATCHES "AIX")
    # AIX's flock() function comes from libbsd.a
    target_link_libraries(${TARGET} PRIVATE -lbsd)
endif()
