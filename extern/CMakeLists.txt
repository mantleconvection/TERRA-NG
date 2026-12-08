add_subdirectory(kokkos-5.1.0)

add_custom_target( install-kokkos
  COMMAND "${CMAKE_COMMAND}"
  -DCMAKE_INSTALL_PREFIX=${KOKKOS_INSTALL_PREFIX}
  -P "${CMAKE_CURRENT_BINARY_DIR}/kokkos-5.1.0/cmake_install.cmake"
  DEPENDS Kokkos::kokkos
  COMMENT "Installing Kokkos to ${KOKKOS_INSTALL_PREFIX}"
)
