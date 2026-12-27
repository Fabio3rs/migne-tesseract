#!/usr/bin/env -S cxx_execute
// Desenha sobre as páginas sintéticas as caixas que entram no treino.
// boxes.cpp TREINO SAIDA. Uma imagem por fonte, com até seis linhas.
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
import std;

namespace fs = std::filesystem;

int main(int argc, char **argv) try {
    if (argc != 3) {
        std::println(std::cerr, "uso: boxes.cpp TREINO SAIDA");
        return 2;
    }
    const fs::path out = argv[2];
    fs::create_directories(out);
    int pages = 0;
    for (const auto &entry : fs::directory_iterator(fs::path(argv[1]) / "pages")) {
        const std::string name = entry.path().filename().string();
        if (!name.ends_with(".000.png")) {
            continue;
        }
        const cv::Mat page = cv::imread(entry.path().string(), cv::IMREAD_GRAYSCALE);
        if (page.empty()) {
            throw std::runtime_error("imagem inválida: " + name);
        }
        cv::Mat view;
        cv::cvtColor(page(cv::Rect(0, 0, page.cols, std::min(page.rows, 520))), view, cv::COLOR_GRAY2BGR);
        cv::resize(view, view, {}, 2, 2, cv::INTER_NEAREST);
        auto draw = [&](const char *extension, const cv::Scalar &color) {
            std::ifstream in(fs::path(entry.path()).replace_extension(extension));
            for (int x, y, w, h; in >> x >> y >> w >> h;) {
                in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                cv::rectangle(view, cv::Rect(2 * x - 1, 2 * y - 1, 2 * w + 2, 2 * h + 2), color);
            }
        };
        draw(".tsv", {200, 160, 80}); // rotulada, fora da cota da classe
        draw(".sel", {0, 0, 220});    // usada no treino
        cv::imwrite((out / name).string(), view);
        ++pages;
    }
    std::println("imagens {} em {}", pages, out.string());
    return pages ? 0 : 1;
} catch (const std::exception &e) {
    std::println(std::cerr, "Erro: {}", e.what());
    return 1;
}
