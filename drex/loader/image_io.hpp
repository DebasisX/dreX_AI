#pragma once

#include "drex/common/status.hpp"
#include "drex/common/types.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace drex {

// ============================================================================
// Planar Float Image Buffer: [channels (3=RGB or 4=RGBA), height, width] in [-1, 1]
// Supports:
//   - Native zero-dependency PPM (P6 RGB), PAM (P7 RGBA), and `.drexbin` float tensors
//   - Automatic Python Pillow bridge for `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`!
// ============================================================================
struct ImageBuffer {
    std::size_t channels = 4; // 3 (RGB) or 4 (RGBA)
    std::size_t height   = 0;
    std::size_t width    = 0;
    aligned_vector<float> data; // [channels, height, width] normalized in [-1.0, 1.0]

    bool valid() const noexcept { return height > 0 && width > 0 && data.size() == channels * height * width; }

    mdspan3d<float> view() noexcept { return mdspan3d<float>(data.data(), channels, height, width); }

    // Nearest/Bilinear resize to target (target_h, target_w)
    ImageBuffer resize(std::size_t target_h, std::size_t target_w) const {
        if (height == 0 || width == 0 || target_h == 0 || target_w == 0 || data.empty()) return {};
        if (height == target_h && width == target_w) return *this;
        ImageBuffer out;
        out.channels = channels;
        out.height   = target_h;
        out.width    = target_w;
        out.data.resize(channels * target_h * target_w);

        for (std::size_t c = 0; c < channels; ++c) {
            const float* src_c = data.data() + c * height * width;
            float*       dst_c = out.data.data() + c * target_h * target_w;
            for (std::size_t y = 0; y < target_h; ++y) {
                float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(height) / static_cast<float>(target_h) - 0.5f;
                fy = std::clamp(fy, 0.0f, static_cast<float>(height - 1));
                std::size_t y0 = static_cast<std::size_t>(fy);
                std::size_t y1 = std::min(y0 + 1, height - 1);
                float wy = fy - static_cast<float>(y0);
                for (std::size_t x = 0; x < target_w; ++x) {
                    float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(width) / static_cast<float>(target_w) - 0.5f;
                    fx = std::clamp(fx, 0.0f, static_cast<float>(width - 1));
                    std::size_t x0 = static_cast<std::size_t>(fx);
                    std::size_t x1 = std::min(x0 + 1, width - 1);
                    float wx = fx - static_cast<float>(x0);
                    float v00 = src_c[y0 * width + x0], v01 = src_c[y0 * width + x1];
                    float v10 = src_c[y1 * width + x0], v11 = src_c[y1 * width + x1];
                    float v0 = v00 * (1.0f - wx) + v01 * wx;
                    float v1 = v10 * (1.0f - wx) + v11 * wx;
                    dst_c[y * target_w + x] = v0 * (1.0f - wy) + v1 * wy;
                }
            }
        }
        return out;
    }

    static Result<ImageBuffer> load_ppm_or_pam(const std::filesystem::path& path, std::size_t want_channels = 4) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return fail(ErrorCode::IoError, "Cannot open image file: " + path.string());
        std::string magic;
        f >> magic;
        if (magic == "P6") {
            auto skip_comments = [&]() {
                while (f >> std::ws && f.peek() == '#') {
                    std::string line;
                    std::getline(f, line);
                }
            };
            std::size_t w = 0, h = 0, maxv = 255;
            skip_comments(); f >> w;
            skip_comments(); f >> h;
            skip_comments(); f >> maxv;
            f.get(); // single whitespace after maxv
            std::vector<std::uint8_t> raw(w * h * 3);
            f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            if (!f) return fail(ErrorCode::IoError, "Truncated PPM file: " + path.string());

            ImageBuffer img;
            img.channels = want_channels;
            img.height   = h;
            img.width    = w;
            img.data.assign(want_channels * h * w, 1.0f); // alpha = 1.0 (+1 in [-1,1])
            for (std::size_t i = 0; i < h * w; ++i) {
                for (std::size_t c = 0; c < std::min<std::size_t>(3, want_channels); ++c) {
                    img.data[c * h * w + i] = (static_cast<float>(raw[3 * i + c]) / 127.5f) - 1.0f;
                }
            }
            return img;
        }
        if (magic == "P7") {
            std::size_t w = 0, h = 0, d = 4;
            std::string tok;
            while (f >> tok && tok != "ENDHDR") {
                if (tok == "WIDTH")  f >> w;
                else if (tok == "HEIGHT") f >> h;
                else if (tok == "DEPTH")  f >> d;
            }
            f.get();
            std::vector<std::uint8_t> raw(w * h * d);
            f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            if (!f) return fail(ErrorCode::IoError, "Truncated PAM file: " + path.string());

            ImageBuffer img;
            img.channels = want_channels;
            img.height   = h;
            img.width    = w;
            img.data.assign(want_channels * h * w, 1.0f);
            for (std::size_t i = 0; i < h * w; ++i) {
                for (std::size_t c = 0; c < std::min(d, want_channels); ++c) {
                    img.data[c * h * w + i] = (static_cast<float>(raw[d * i + c]) / 127.5f) - 1.0f;
                }
            }
            return img;
        }
        return fail(ErrorCode::ParseError, "Unsupported native image format (expected PPM P6 or PAM P7)");
    }

    Status save_ppm_or_pam(const std::filesystem::path& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return fail(ErrorCode::IoError, "Cannot write image: " + path.string());
        if (channels == 4 && path.extension() == ".pam") {
            f << "P7\nWIDTH " << width << "\nHEIGHT " << height
              << "\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n";
            std::vector<std::uint8_t> raw(width * height * 4);
            for (std::size_t i = 0; i < width * height; ++i) {
                for (std::size_t c = 0; c < 4; ++c) {
                    float v = std::clamp((data[c * height * width + i] + 1.0f) * 127.5f, 0.0f, 255.0f);
                    raw[4 * i + c] = static_cast<std::uint8_t>(std::round(v));
                }
            }
            f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            if (!f) return fail(ErrorCode::IoError, "Failed writing PAM image: " + path.string());
            return {};
        }
        f << "P6\n" << width << " " << height << "\n255\n";
        std::vector<std::uint8_t> raw(width * height * 3);
        for (std::size_t i = 0; i < width * height; ++i) {
            for (std::size_t c = 0; c < 3; ++c) {
                float src_v = (c < channels) ? data[c * height * width + i] : -1.0f;
                float v = std::clamp((src_v + 1.0f) * 127.5f, 0.0f, 255.0f);
                raw[3 * i + c] = static_cast<std::uint8_t>(std::round(v));
            }
        }
        f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (!f) return fail(ErrorCode::IoError, "Failed writing PPM image: " + path.string());
        return {};
    }

    static std::string pid_suffix() {
#if defined(_WIN32)
        return std::to_string(::_getpid());
#else
        return std::to_string(::getpid());
#endif
    }

    // Load ANY image (.png, .jpg, .webp, .ppm, .pam) via native reader or Python Pillow fallback
    static Result<ImageBuffer> load_any(const std::filesystem::path& path,
                                        std::size_t want_channels = 4,
                                        const std::string& python_exe = "python3") {
        auto ext = path.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (ext == ".ppm" || ext == ".pam") {
            return load_ppm_or_pam(path, want_channels);
        }
        auto tmp_pam = std::filesystem::temp_directory_path() / ("drex_tmp_in_" + pid_suffix() + ".pam");
        std::ostringstream cmd;
        cmd << python_exe << " -c \""
            << "from PIL import Image; import sys; "
            << "im = Image.open(sys.argv[1]).convert('RGBA'); w, h = im.size; "
            << "open(sys.argv[2],'wb').write(f'P7\\nWIDTH {w}\\nHEIGHT {h}\\nDEPTH 4\\nMAXVAL 255\\nTUPLTYPE RGB_ALPHA\\nENDHDR\\n'.encode() + im.tobytes())"
            << "\" \"" << path.string() << "\" \"" << tmp_pam.string() << "\"";
        if (std::system(cmd.str().c_str()) != 0) {
            return fail(ErrorCode::IoError, "Pillow image decode failed (install pillow or pass .ppm/.pam): " + path.string());
        }
        auto res = load_ppm_or_pam(tmp_pam, want_channels);
        std::filesystem::remove(tmp_pam);
        return res;
    }

    // Save to ANY image (.png, .jpg, .webp, .ppm, .pam)
    Status save_any(const std::filesystem::path& path, const std::string& python_exe = "python3") const {
        auto ext = path.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (ext == ".ppm" || ext == ".pam") {
            return save_ppm_or_pam(path);
        }
        const bool is_rgba = (channels == 4);
        auto tmp_file = std::filesystem::temp_directory_path() /
            ("drex_tmp_out_" + pid_suffix() + (is_rgba ? ".pam" : ".ppm"));
        auto st = save_ppm_or_pam(tmp_file);
        if (!st) return st;

        std::ostringstream cmd;
        cmd << python_exe << " -c \""
            << "from PIL import Image; import sys; "
            << "raw = open(sys.argv[1],'rb').read(); "
            << "im = (lambda h, b: Image.frombytes('RGBA', (int(h['WIDTH']), int(h['HEIGHT'])), b))"
               "({k:v for l in raw.split(b'ENDHDR\\n',1)[0].decode().splitlines()[1:] for k,v in [l.split()]}, raw.split(b'ENDHDR\\n',1)[1]) "
               "if raw.startswith(b'P7') else Image.open(sys.argv[1]); "
            << "(im if (im.mode == 'RGBA' and sys.argv[2].lower().endswith(('.png','.webp'))) else im.convert('RGB')).save(sys.argv[2])"
            << "\" \"" << tmp_file.string() << "\" \"" << path.string() << "\"";
        int rc = std::system(cmd.str().c_str());
        std::filesystem::remove(tmp_file);
        if (rc != 0) {
            // Fallback: write lossless .ppm next to requested path so output is never lost!
            auto ppm_fallback = path;
            ppm_fallback.replace_extension(".ppm");
            return save_ppm_or_pam(ppm_fallback);
        }
        return {};
    }
};

} // namespace drex
