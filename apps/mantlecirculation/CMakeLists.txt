add_subdirectory(src)

add_executable(mantlecirculation mantlecirculation.cpp)
target_link_libraries(mantlecirculation terra MPI::MPI_CXX)
target_include_directories(mantlecirculation PRIVATE ${CMAKE_SOURCE_DIR}/src)


# Stokes solves on a temperature snapshot of a mantle circulation run, for a list of solver tolerances.
add_executable(stokes_snapshot stokes_snapshot.cpp)
target_link_libraries(stokes_snapshot terra MPI::MPI_CXX)
target_include_directories(stokes_snapshot PRIVATE ${CMAKE_SOURCE_DIR}/src)
