#!/usr/bin/env -S cxx_execute

import std;
import opencv4;
import pdfocr.ocr.noise;

namespace n = pdfocr::ocr::noise;

namespace {
constexpr auto usage =
    R"(Uso: ./noise/generate.cpp saida.png (--clean texto.png | --size largura altura)
    [--profile PO002|PO009|PO023 | --reference pagina.png]
    [--side left|right|none | --line] [--seed N]
    [--threshold N] [--wear N] [--blur N] [--fading N])";

template <class T> T number(std::string_view value) {
    T result{};
    auto [ptr, ec] =
        std::from_chars(value.data(), value.data() + value.size(), result);
    if (ec != std::errc{} || ptr != value.data() + value.size() ||
        !std::isfinite(result)) {
        throw std::invalid_argument("número inválido: " + std::string(value));
    }
    return result;
}

cv::Mat read_image(const std::string &path, int mode) {
    auto image = cv::imread(path, mode);
    if (image.empty()) {
        throw std::runtime_error("não foi possível ler " + path);
    }
    return image;
}

void write_png(const char *path, const cv::Mat3b &page) {
    std::vector<unsigned char> data;
    if (!cv::imencode(".png", page, data)) {
        throw std::runtime_error("falha ao codificar PNG");
    }
    std::ofstream out(path, std::ios::binary | std::ios::noreplace);
    if (!out) {
        throw std::runtime_error(
            std::string("não foi possível criar arquivo novo: ") + path);
    }
    out.write(reinterpret_cast<const char *>(data.data()), data.size());
    out.close();
    if (!out) {
        throw std::runtime_error("falha ao gravar PNG");
    }
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::println("{}", usage);
        return 0;
    }
    std::optional<std::string> clean, reference, profile, side;
    std::optional<cv::Size> size;
    std::optional<float> threshold, wear, blur, fading;
    n::Options opt;
    for (int i = 2; i < argc; ++i) {
        std::string_view key = argv[i];
        auto next = [&]() -> std::string_view {
            if (++i >= argc) {
                throw std::invalid_argument(
                    std::format("faltou argumento para {}", key));
            }
            return argv[i];
        };
        if (key == "--clean") {
            clean = next();
        } else if (key == "--size") {
            int w = number<int>(next());
            int h = number<int>(next());
            size = cv::Size(w, h);
        } else if (key == "--profile") {
            profile = next();
        } else if (key == "--reference") {
            reference = next();
        } else if (key == "--line") {
            opt.line = true;
        } else if (key == "--seed") {
            opt.seed = number<std::uint32_t>(next());
        } else if (key == "--side") {
            side = next();
        } else if (key == "--threshold") {
            threshold = number<float>(next());
        } else if (key == "--wear") {
            wear = number<float>(next());
        } else if (key == "--blur") {
            blur = number<float>(next());
        } else if (key == "--fading") {
            fading = number<float>(next());
        } else {
            throw std::invalid_argument(
                std::format("opção desconhecida: {}", key));
        }
    }
    if (size.has_value() == clean.has_value() || (profile && reference) ||
        (side && opt.line) || (size && (threshold || wear || blur || fading))) {
        throw std::invalid_argument("combinação de opções inválida");
    }
    if (side == "right") {
        opt.side = n::Side::right;
    } else if (side == "none") {
        opt.side = n::Side::none;
    } else if (side && side != "left") {
        throw std::invalid_argument("lado inválido");
    }
    auto p = reference
                 ? n::estimate_profile(read_image(*reference, cv::IMREAD_COLOR))
                 : n::preset(profile.value_or("PO002"));
    if (size) {
        write_png(argv[1], n::render_paper(*size, p.paper, opt));
    } else {
        p.ink.threshold = threshold.value_or(p.ink.threshold);
        p.ink.wear = wear.value_or(p.ink.wear);
        p.ink.blur = blur.value_or(p.ink.blur);
        p.ink.fading = fading.value_or(p.ink.fading);
        auto gray = read_image(*clean, cv::IMREAD_GRAYSCALE);
        auto mask = n::coverage_from_gray(gray);
        write_png(argv[1], n::render(mask, p, opt));
    }
} catch (const std::invalid_argument &e) {
    std::println(std::cerr, "{}\n{}", e.what(), usage);
    return 2;
} catch (const std::exception &e) {
    std::println(std::cerr, "{}", e.what());
    return 1;
}
