// Adaptador do ruído do treino V3. Reaproveita tools/train_v3/render.hpp sem alterá-lo.
module;
#include <pango/pangocairo.h>
#include <glib-object.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
export module migne.osd.capture;

import std;
import argparse;
import pdfocr.ocr.noise;
#include "../../tools/train_v3/render.hpp"

namespace migne::osd {

export struct Captured {
    cv::Mat1b gray;
    std::string profile;
    std::string effect;
};

export std::uint64_t mix(std::uint64_t value) { return ::mix_seed(value); }

// Impressão gasta: os traços finos do tipo Didot chegam ao scanner com pouca
// tinta e somem na binarização. `coverage` está em 2x; o limiar varia devagar
// na linha, então a mesma letra aparece íntegra e quebrada.
export cv::Mat1f wear(const cv::Mat1f &coverage, std::uint64_t seed) {
    ::Random random(::mix_seed(seed));
    const float sigma = random.uniform(.9f, 2.f), base = random.uniform(.2f, .5f);
    cv::Mat1f ink, field(3, std::max(3, coverage.cols / 90));
    for (auto &value : field) {
        value = std::clamp(base + random.uniform(-.14f, .14f), .1f, .6f);
    }
    cv::GaussianBlur(coverage, ink, {}, sigma);
    cv::resize(field, field, coverage.size(), 0, 0, cv::INTER_CUBIC);
    ink = (ink - field) * 3.f;
    cv::min(ink, 1.f, ink);
    cv::max(ink, 0.f, ink);
    return ink;
}

// Recebe cobertura [0, 1] em 2x e devolve a captura em 1x, em tons de cinza.
// "mixed" usa as proporções da V3 (limpo 10%, leve 20%, restante realista).
export Captured capture(const cv::Mat1f &coverage, std::string_view mode, std::uint64_t seed) {
    ::Random random(::mix_seed(seed));
    std::string profile = "clean";
    std::string effect = "clean";
    if (mode == "mixed") {
        const float u = random.uniform(0, 1);
        if (u < .10f) {
            // mantém clean
        } else if (u < .30f) {
            profile = effect = "light";
        } else {
            // Mesma mistura do V3, com a fração de papel da PO aumentada, pois
            // aqui o domínio de aplicação é a própria PO.
            static const ::Strings pool{"binary", "binary", "binary", "binary",
                                        "gray",   "fax",    "PO002",  "PO009", "PO023"};
            profile = random.choose(pool);
            effect = random.choose(::effects(profile));
        }
    } else if (mode != "clean") {
        throw std::invalid_argument("modo de captura desconhecido");
    }
    cv::Mat image = ::capture(coverage, profile, effect, random);
    return {::grayscale(image).clone(), std::move(profile), std::move(effect)};
}
} // namespace migne::osd
