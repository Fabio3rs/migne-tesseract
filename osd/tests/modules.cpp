#!/usr/bin/env -S cxx_execute
// Testes dos módulos de síntese do OSD. Requer osd/fonts (fetch-fonts.sh).
#include <opencv2/imgproc.hpp>
import std;
import migne.osd.capture;
import migne.osd.components;
import migne.osd.corpus;
import migne.osd.typeset;

namespace osd = migne::osd;

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

bool same(const cv::Mat &a, const cv::Mat &b) {
    return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0;
}

void corpus() {
    require(osd::label_script("ⲁⲃ") == "Coptic", "copta");
    require(osd::label_script("ϣ") == "Coptic", "copta no bloco grego");
    require(osd::label_script("ܫܠܡ") == "Syriac", "siríaco");
    require(osd::label_script("12") == "Common", "dígitos");
    require(osd::label_script("aα").empty(), "mistura recusada");
    require(osd::strip_marks("ἀρχή") == "αρχη", "diacríticos gregos");
    require(osd::strip_marks("ᾳ") == "α", "iota subscrito");

    const auto file = std::filesystem::temp_directory_path() / std::format("osd-{}.wordlist", std::random_device{}());
    std::ofstream(file) << "ἀρχή\nαρχη\nlogos\nἀρχή\nλόγος\n"; // o segundo ἀρχή vem em outra forma
    const auto words = osd::load_vocabulary({file}, "Greek", 100);
    std::filesystem::remove(file);
    require(words.words.size() == 3, "outra escrita e repetição ficam fora");

    osd::LineSampler a(words, {.script = "Greek", .strip_marks = .5, .capitals = .2, .numbers = .1}, 7);
    osd::LineSampler b(words, {.script = "Greek", .strip_marks = .5, .capitals = .2, .numbers = .1}, 7);
    osd::LineSampler c(words, {.script = "Greek", .strip_marks = .5, .capitals = .2, .numbers = .1}, 8);
    std::string la, lb, lc;
    for (int i = 0; i < 20; ++i) {
        la += a.next(30);
        lb += b.next(30);
        lc += c.next(30);
    }
    require(la == lb, "mesma semente, mesmo texto");
    require(la != lc, "semente nova, texto novo");
}

// O rótulo de cada componente precisa apontar para o glifo desenhado ali.
void labels() {
    const auto page = osd::typeset("AO", {.font = "Old Standard TT", .pixels = 90});
    const auto ink = osd::binarize(osd::capture(page.coverage, "clean", 1).gray);
    auto found = osd::components(ink, page.ids, page.clusters, page.areas);
    std::ranges::sort(found, {}, [](const auto &c) { return c.box.x; });
    require(found.size() == 2 && found[0].label == "A" && found[1].label == "O", "latim da esquerda à direita");

    const auto hebrew = osd::typeset("אם", {.font = "Frank Ruhl Libre", .pixels = 90});
    const auto dark = osd::binarize(osd::capture(hebrew.coverage, "clean", 1).gray);
    std::string first;
    int right = -1;
    for (const auto &c : osd::components(dark, hebrew.ids, hebrew.clusters, hebrew.areas)) {
        if (!c.label.empty() && c.box.x > right) {
            right = c.box.x;
            first = c.label;
        }
    }
    require(first == "א", "hebraico começa pela direita");

    // Letras árabes ligadas formam um só componente com todas elas no rótulo.
    const auto arabic = osd::typeset("لكم", {.font = "Amiri", .pixels = 90});
    const auto joined = osd::binarize(osd::capture(arabic.coverage, "clean", 1).gray);
    std::size_t longest = 0;
    for (const auto &c : osd::components(joined, arabic.ids, arabic.clusters, arabic.areas)) {
        longest = std::max(longest, osd::LineSampler::icu_letters(c.label).size());
    }
    require(longest == 3, std::format("palavra árabe ligada: {} de {} grupos", longest, arabic.clusters.size()));
}

void fonts() {
    require(osd::resolved_font("Fonte Que Nao Existe").empty(), "substituição silenciosa detectada");
    require(osd::covers("OSD CBCoptic", "ⲁϣϥ"), "boáirico convertido");
    require(osd::covers("OSD ArmTeX Cursive", "Եւ աստուած"), "armênio convertido");
    require(!osd::covers("Amiri", "ܫ"), "cobertura ausente detectada");
    bool refused = false;
    try {
        osd::typeset("ܫܠܡ", {.font = "Amiri", .pixels = 60});
    } catch (const std::runtime_error &) {
        refused = true;
    }
    require(refused, "glifo ausente recusado");
}

void capture() {
    const auto page = osd::typeset("Patrologia Orientalis", {.font = "Old Standard TT", .pixels = 60});
    for (const std::uint64_t seed : {1, 2, 3, 4}) {
        require(same(osd::capture(page.coverage, "mixed", seed).gray, osd::capture(page.coverage, "mixed", seed).gray),
                "captura reproduzível");
        require(same(osd::wear(page.coverage, seed), osd::wear(page.coverage, seed)), "desgaste reproduzível");
    }
    // O desgaste só tira tinta dos traços finos; a linha continua legível.
    double before = cv::sum(page.coverage)[0], after = 0;
    for (std::uint64_t seed = 0; seed < 16; ++seed) {
        after += cv::sum(osd::wear(page.coverage, seed))[0] / 16;
    }
    require(after < .95 * before && after > .3 * before, std::format("tinta restante {:.2f}", after / before));

    require(osd::visible_to_osd({0, 0, 10, 20}) && !osd::visible_to_osd({0, 0, 9, 20}), "razão máxima 2");
    require(!osd::visible_to_osd({0, 0, 9, 9}), "altura mínima 10");
}

int main() try {
    const char *root = std::getenv("OSD_ROOT");
    osd::add_font_directory(std::filesystem::path(root ? root : "osd") / "fonts");
    corpus();
    fonts();
    labels();
    capture();
    std::println("ok");
} catch (const std::exception &e) {
    std::println(std::cerr, "Falhou: {}", e.what());
    return 1;
}
