#!/usr/bin/env -S cxx_execute
// Gera páginas binárias e o rótulo de cada componente visível para o OSD.
// synth.cpp --out DIR [--profile clean] [--seed 42] [--jobs N] [--preview DIR]
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sys/wait.h>
#include <unistd.h>
import std;
import migne.osd.capture;
import migne.osd.components;
import migne.osd.corpus;
import migne.osd.typeset;

namespace fs = std::filesystem;
namespace osd = migne::osd;
using json = nlohmann::ordered_json;

constexpr auto generator = "osd-synth-3";

struct Task {
    std::string script;
    std::string font;
    std::string name;
    int shard = 0;
};

json read_json(const fs::path &path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("arquivo ausente: " + path.string());
    }
    return json::parse(in);
}

std::uint64_t stable_hash(std::string_view text) {
    std::uint64_t value = 0xcbf29ce484222325ULL;
    for (const unsigned char c : text) {
        value = (value ^ c) * 0x100000001b3ULL;
    }
    return osd::mix(value);
}

void write_atomic(const fs::path &path, const std::string &text) {
    const fs::path part = path.string() + ".part";
    std::ofstream(part, std::ios::binary) << text;
    fs::rename(part, path);
}

int main(int argc, char **argv) try {
    std::map<std::string, std::string> options{
        {"--profile", "clean"}, {"--seed", "42"}, {"--jobs", "8"}, {"--out", ""}, {"--preview", ""}};
    for (int i = 1; i < argc; i += 2) {
        if (!options.contains(argv[i]) || i + 1 == argc) {
            std::println(std::cerr, "uso: synth.cpp --out DIR [--profile P] [--seed N] [--jobs N] [--preview DIR]");
            return 2;
        }
        options[argv[i]] = argv[i + 1];
    }
    const fs::path root = fs::canonical(std::getenv("OSD_ROOT") ? std::getenv("OSD_ROOT") : "osd");
    const fs::path out = options["--out"];
    if (out.empty()) {
        throw std::invalid_argument("informe --out");
    }
    json scripts = read_json(root / "config/scripts.json");
    const json profile = read_json(root / "config/profiles.json").at(options["--profile"]);
    // Um perfil pode trocar o vocabulário sem mudar os treinos dos demais.
    if (profile.contains("words")) {
        for (const auto &[script, words] : profile["words"].items()) {
            scripts.at(script)["words"] = words;
        }
    }
    const std::uint64_t seed = std::stoull(options["--seed"]);
    const std::string mode = profile.at("capture");
    const double wear = profile.value("wear", 0.);
    const int shards = profile.at("shards");
    const int lines = profile.at("lines");
    fs::create_directories(out / "pages");
    if (!options["--preview"].empty()) {
        fs::create_directories(options["--preview"]);
    }

    cv::setNumThreads(1);
    std::map<std::string, osd::Vocabulary> vocabularies;
    std::vector<Task> tasks;
    for (const std::string script : profile.at("scripts")) {
        const json &entry = scripts.at(script);
        std::vector<fs::path> files;
        for (const std::string name : entry.at("words")) {
            const fs::path own = root / "corpus" / (name + ".wordlist");
            files.push_back(fs::exists(own) ? own
                                            : root.parent_path() / "langdata_lstm-main" / name /
                                                  (name + ".wordlist"));
        }
        vocabularies[script] = osd::load_vocabulary(files, script, 20000);
        for (const std::string font : entry.at("fonts")) {
            std::string label = script + "_" + font;
            std::ranges::replace(label, ' ', '_');
            for (int s = 0; s < shards; ++s) {
                tasks.push_back({script, font, std::format("{}.{:03}", label, s), s});
            }
        }
    }
    // O cache de fontes do Cairo não suporta threads com o mesmo arquivo de
    // fonte. Bifurque antes de qualquer chamada ao Pango. Cada processo tem
    // caches próprios e uma falha não corrompe os demais.
    const int jobs = std::clamp(std::stoi(options["--jobs"]), 1, int(tasks.size()));
    auto work = [&](int worker) {
        osd::add_font_directory(root / "fonts");
        std::size_t skipped = 0, reused = 0, total = 0;
        for (std::size_t i = worker; i < tasks.size(); i += jobs) {
            const Task &task = tasks[i];
            try {
                const std::string font_file = osd::resolved_font(task.font);
                if (font_file.empty()) {
                    throw std::runtime_error("fonte ausente ou substituída: " + task.font);
                }
                const json &entry = scripts.at(task.script);
                const json key{{"generator", generator}, {"seed", seed},   {"name", task.name},
                               {"mode", mode},           {"wear", wear},   {"lines", lines}, {"script", entry},
                               {"font_file", font_file}};
                const fs::path base = out / "pages" / task.name;
                if (std::ifstream old(base.string() + ".key"); old) {
                    if (std::string(std::istreambuf_iterator<char>(old), {}) == key.dump()) {
                        ++reused;
                        continue;
                    }
                }
                const std::uint64_t task_seed = osd::mix(seed) ^ stable_hash(task.name);
                std::mt19937_64 random(task_seed);
                std::uniform_real_distribution<double> unit;
                osd::LineSampler sampler(
                    vocabularies.at(task.script),
                    {.script = task.script,
                     .strip_marks = entry.value("strip_marks", 0.),
                     .capitals = entry.value("capitals", 0.),
                     .numbers = entry.value("numbers", 0.)},
                    task_seed + 1);
                std::vector<cv::Mat1b> strips;
                std::string table;
                int top = 30, width = 0;
                for (int n = 0; n < lines; ++n) {
                    // Corpo em 2x: 15 a 38 px na captura, a faixa medida na PO.
                    osd::Style style{.font = task.font, .pixels = 30 + 46 * unit(random)};
                    const bool worn = unit(random) < (wear > 0 ? entry.value("wear", wear) : 0.);
                    if (mode != "clean" || worn) {
                        // Reforço do traço semelhante ao da impressão, calibrado no
                        // V3. `weight` corrige fontes mais leves que o tipo da PO.
                        const double weight = entry.value("weight", 0.);
                        style.stroke = style.pixels * (weight + (worn && weight == 0 ? 0. : .045 * unit(random)));
                    }
                    const std::string text = sampler.next(34);
                    osd::Typeset set;
                    try {
                        set = osd::typeset(text, style);
                    } catch (const std::runtime_error &) {
                        ++skipped; // glifo ausente nesta fonte
                        continue;
                    }
                    auto captured = osd::capture(worn ? osd::wear(set.coverage, task_seed + 5000 + n) : set.coverage, mode, task_seed + 100 + n);
                    if (n < 6 && task.shard == 0 && !options["--preview"].empty()) {
                        cv::imwrite((fs::path(options["--preview"]) /
                                     std::format("{}-{}-{}-{}.png", task.name, n, captured.profile,
                                                 captured.effect))
                                        .string(),
                                    captured.gray);
                    }
                    cv::Mat1b ink = osd::binarize(captured.gray);
                    for (const auto &c : osd::components(ink, set.ids, set.clusters, set.areas)) {
                        if (c.label.empty()) {
                            continue;
                        }
                        table += std::format("{}\t{}\t{}\t{}\t{}\n", c.box.x + 30, c.box.y + top,
                                             c.box.width, c.box.height, c.label);
                        ++total;
                    }
                    top += ink.rows + 12;
                    width = std::max(width, ink.cols);
                    strips.push_back(ink);
                }
                cv::Mat1b page(top + 30, width + 60, uchar(255));
                int y = 30;
                for (const auto &strip : strips) {
                    cv::Mat1b target = page(cv::Rect(30, y, strip.cols, strip.rows));
                    cv::bitwise_not(strip, target);
                    y += strip.rows + 12;
                }
                cv::imwrite(base.string() + ".png", page, {cv::IMWRITE_PNG_BILEVEL, 1});
                write_atomic(base.string() + ".tsv", table);
                write_atomic(base.string() + ".key", key.dump());
            } catch (const std::exception &e) {
                throw std::runtime_error(task.name + ": " + e.what());
            }
        }
        std::println(std::cerr, "processo {:2} | reutilizadas {} | componentes {} | linhas sem glifo {}",
                     worker, reused, total, skipped);
    };
    std::vector<pid_t> children;
    for (int worker = 0; worker < jobs; ++worker) {
        const pid_t pid = fork();
        if (pid < 0) {
            throw std::runtime_error("fork falhou");
        }
        if (pid == 0) {
            try {
                work(worker);
                _exit(0);
            } catch (const std::exception &e) {
                std::println(std::cerr, "Erro: {}", e.what());
                _exit(1);
            }
        }
        children.push_back(pid);
    }
    int failures = 0;
    for (const pid_t pid : children) {
        int status = 0;
        if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status)) {
            ++failures;
        }
    }
    if (failures) {
        throw std::runtime_error(std::format("{} processos falharam", failures));
    }
    std::println(std::cerr, "páginas {}", tasks.size());
    return 0;
} catch (const std::exception &e) {
    std::println(std::cerr, "Erro: {}", e.what());
    return 1;
}
