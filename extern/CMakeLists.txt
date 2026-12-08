add_subdirectory(kokkos-5.1.0)

set( tng_kokkos_build_targets "" )
foreach( _tgt IN ITEMS kokkoscore kokkoscontainers kokkosalgorithms kokkossimd )
  if(TARGET ${_tgt})
    list(APPEND tng_kokkos_build_targets ${_tgt})
  endif()
endforeach()

add_custom_target( install-kokkos
  COMMAND "${CMAKE_COMMAND}"
  -DCMAKE_INSTALL_PREFIX=${KOKKOS_INSTALL_PREFIX}
  -DBUILD_TYPE=$<CONFIG>
  -P "${CMAKE_CURRENT_BINARY_DIR}/kokkos-5.1.0/cmake_install.cmake"
#  DEPENDS Kokkos::kokkos
#  DEPENDS kokkoscore kokkoscontainers kokkossimd kokkosalgorithms
  DEPENDS ${tng_kokkos_build_targets}
  COMMENT "Installing Kokkos to ${KOKKOS_INSTALL_PREFIX}"
)
