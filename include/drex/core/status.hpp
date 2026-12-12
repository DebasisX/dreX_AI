#pragma once

#include <expected>
#include <string>
#include <utility>

namespace drex {

enum class ErrorCode {
    Ok = 0,
    InvalidArgument,
    InvalidDimension,
    IoError,
    ParseError,
    UnsupportedDtype,
    UnsupportedModel,
    OutOfMemory,
    NotInitialized,
    BackendUnavailable,
    DeviceLost,
    OutOfDeviceMemory,
    InternalError,
};

struct Error {
    ErrorCode code = ErrorCode::InternalError;
    std::string message;

    static Error make(ErrorCode c, std::string msg) {
        return Error{c, std::move(msg)};
    }
};

template <typename T>
using Result = std::expected<T, Error>;

using Status = std::expected<void, Error>;

inline std::unexpected<Error> fail(ErrorCode c, std::string msg) {
    return std::unexpected<Error>(Error{c, std::move(msg)});
}

} // namespace drex
