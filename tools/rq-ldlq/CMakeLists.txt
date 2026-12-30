# Offline Col-1 Full-K LDLQ block scale fitter (shared library, C ABI).
set(RQ_BLOCKFIT_TARGET rq_blockfit)
add_library(${RQ_BLOCKFIT_TARGET} SHARED blockfit_series.cpp)
set_target_properties(${RQ_BLOCKFIT_TARGET} PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)
target_compile_options(${RQ_BLOCKFIT_TARGET} PRIVATE -O3 -ffp-contract=off)
find_package(OpenMP)
if (OpenMP_CXX_FOUND)
    target_link_libraries(${RQ_BLOCKFIT_TARGET} PRIVATE OpenMP::OpenMP_CXX)
endif()
if (LLAMA_TOOLS_INSTALL)
    install(TARGETS ${RQ_BLOCKFIT_TARGET} LIBRARY)
endif()
