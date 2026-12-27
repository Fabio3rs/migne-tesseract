#!/usr/bin/env -S cxx_execute
// Escolhe as classes a partir dos componentes rotulados e balanceia amostras.
// classes.cpp --out DIR --profile P. Grava unicharset, font_properties e pages/*.sel
#include <nlohmann/json.hpp>
import std;
import migne.osd.corpus;

namespace fs = std::filesystem;
namespace osd = migne::osd;
using json = nlohmann::ordered_json;

struct Sample {
    std::string row;
    std::string page;
    std::uint64_t order;
};

json read_json(const fs::path &path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("arquivo ausente: " + path.string());
    }
    return json::parse(in);
}

int main(int argc, char **argv) try {
    if (argc != 5 || std::string_view(argv[1]) != "--out" || std::string_view(argv[3]) != "--profile") {
        std::println(std::cerr, "uso: classes.cpp --out DIR --profile P");
        return 2;
    }
    const fs::path root = fs::canonical(std::getenv("OSD_ROOT") ? std::getenv("OSD_ROOT") : "osd");
    const fs::path out = argv[2];
    const json scripts = read_json(root / "config/scripts.json");
    const json profile = read_json(root / "config/profiles.json").at(argv[4]);
    const std::size_t per_font = profile.at("per_font");
    const std::size_t min_count = profile.at("min_count");
    std::set<std::string> enabled;
    for (const std::string script : profile.at("scripts")) {
        enabled.insert(script);
    }

    std::map<std::string, std::string> script_of;
    std::map<std::string, std::map<std::string, std::vector<Sample>>> samples; // classe -> fonte
    std::set<std::string> fonts;
    std::set<fs::path> pages;
    for (const auto &entry : fs::directory_iterator(out / "pages")) {
        if (entry.path().extension() == ".tsv") {
            pages.insert(entry.path());
        }
    }
    std::size_t rejected = 0;
    for (const auto &path : pages) {
        const std::string page = path.stem().string();
        const std::string font = page.substr(0, page.rfind('.'));
        if (!enabled.contains(font.substr(0, font.find('_')))) {
            continue;
        }
        fonts.insert(font);
        std::ifstream in(path);
        for (std::string row; std::getline(in, row);) {
            const std::string label = row.substr(row.rfind('\t') + 1);
            auto known = script_of.find(label);
            if (known == script_of.end()) {
                // UNICHAR_LEN limita o rótulo a 30 bytes. "|" introduz fragmentos.
                const bool valid = label.size() <= 24 && !label.contains('|') && !label.contains(' ');
                known = script_of.emplace(label, valid ? osd::label_script(label) : "").first;
            }
            if (known->second.empty()) {
                ++rejected;
                continue;
            }
            const std::uint64_t order = osd::order_key(page + row);
            samples[label][font].push_back({std::move(row), page, order});
        }
    }

    std::map<std::string, std::vector<std::pair<std::size_t, std::string>>> ranking;
    for (const auto &[label, by_font] : samples) {
        std::size_t count = 0;
        for (const auto &[font, list] : by_font) {
            count += list.size();
        }
        if (count >= min_count) {
            ranking[script_of[label]].push_back({count, label});
        }
    }
    std::map<std::string, std::string> selections;
    std::string unicharset;
    std::string summary = "script\tclasses\tavailable\tsamples\n";
    std::size_t id = 1;
    for (auto &[script, list] : ranking) {
        std::ranges::sort(list, [](const auto &a, const auto &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        const std::size_t limit =
            std::min(scripts.contains(script) ? scripts[script].at("classes").get<std::size_t>() : 60,
                     profile.value("max_classes", std::size_t{1000}));
        const std::size_t available = list.size();
        std::size_t used = 0;
        list.resize(std::min(limit, available));
        for (const auto &[count, label] : list) {
            unicharset += std::format("{} {} 0,255,0,255,0,0,0,0,0,0 {} {} 0 {} {}\n", label,
                                      script == "Common" ? 0 : 1, script, id, id, label);
            ++id;
            for (auto &[font, items] : samples[label]) {
                std::ranges::sort(items, {}, &Sample::order);
                for (std::size_t k = 0; k < std::min(per_font, items.size()); ++k) {
                    selections[items[k].page] += items[k].row + "\n";
                    ++used;
                }
            }
        }
        summary += std::format("{}\t{}\t{}\t{}\n", script, list.size(), available, used);
    }
    // A primeira linha fixa Common no índice 0, ignorado por update_best_script().
    std::ofstream(out / "unicharset") << id << "\nNULL 0 Common 0\n" << unicharset;
    std::ofstream properties(out / "font_properties");
    for (const auto &font : fonts) {
        properties << font << " 0 0 0 0 0\n";
    }
    for (const auto &path : pages) {
        fs::path target = path;
        target.replace_extension(".sel");
        const auto found = selections.find(path.stem().string());
        if (found == selections.end()) {
            fs::remove(target);
        } else {
            std::ofstream(target) << found->second;
        }
    }
    std::ofstream(out / "classes.tsv") << summary;
    std::print(std::cerr, "{}rótulos mistos ou longos descartados: {}\n", summary, rejected);
    return 0;
} catch (const std::exception &e) {
    std::println(std::cerr, "Erro: {}", e.what());
    return 1;
}
