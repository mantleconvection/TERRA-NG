#pragma once

namespace terra::io {

/// @brief Used to specify the output type when writing floating point data.
///
/// Values are the number of bytes.
enum class OutputTypeFloat : int
{
    Float32 = 4,
    Float64 = 8,
};

/// @brief Used to specify the output type when writing (signed) integer data.
///
/// Values are the number of bytes.
enum class OutputTypeInt : int
{
    Int32 = 4,
    Int64 = 8,
};

} // namespace terra::io