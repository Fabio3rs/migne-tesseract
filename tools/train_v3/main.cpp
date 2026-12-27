#include <cairo.h>
#include <fcntl.h>
#include <glib-object.h>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp> // Operadores de MatExpr ausentes na interface do módulo.
#include <sys/wait.h>
#include <tiffio.h>
#include <unistd.h>
import std;
import openssl;
import icu_uc;
import pdfocr.ocr.noise;
import argparse;
import opencv4;
import pangocairo;
#include "bundle.hpp"

void generate(const Options &o, int total, const fs::path &model_dir) {
    const int chunk_size = *o.chunk_lines;
    const int chunks = 1 + (total - 1) / chunk_size;
    const int workers = min(chunks, *o.jobs);
    report(
        format("Linhas {} | chunks {} | processos {} | 1 thread por processo",
               total, chunks, workers));
    auto start = Clock::now();
    Corpus source(o);
    map<pid_t, pair<int, int>> active;
    int done = 0, completed = 0, reused = 0;
    bool failed = false;
    auto collect = [&] {
        int status;
        pid_t pid;
        do {
            pid = waitpid(-1, &status, 0);
        } while (pid < 0 && errno == EINTR);
        if (pid < 0)
            throw runtime_error("erro aguardando chunk");
        auto [index, size] = active.at(pid);
        active.erase(pid);
        if (!WIFEXITED(status) || WEXITSTATUS(status)) {
            failed = true;
            report(format("Falha no chunk {}. Aguardando processos ativos.",
                          index));
            return;
        }
        done++;
        completed += size;
        double elapsed = chrono::duration<double>(Clock::now() - start).count();
        double speed = (completed - reused) / elapsed;
        int eta = int((total - completed) / speed);
        report(format("Total {}/{} chunks | {}/{} linhas ({:.1f}%) | {:.1f} "
                      "linhas/s | restam ~{:02}:{:02}:{:02}",
                      done, chunks, completed, total, 100. * completed / total,
                      speed, eta / 3600, eta / 60 % 60, eta % 60));
    };
    fs::path out = *o.out_root;
    string list;
    try {
        for (int i = 1; i <= chunks; i++) {
            if (int(active.size()) >= workers)
                collect();
            if (failed)
                break;
            vector<Line> records(min(chunk_size, total - (i - 1) * chunk_size));
            for (auto &line : records)
                if (!source.next(line))
                    throw runtime_error("corpus alterado durante execução");
            auto path = out / format("synth_{:06}.lstmf", i);
            list += path.string() + "\n";
            if (*o.resume && reusable(path, records)) {
                completed += records.size();
                reused += records.size();
                done++;
                report(format("chunk {}/{} | reutilizado {}", i, chunks,
                              path.filename().string()));
                continue;
            }
            pid_t pid = fork();
            if (pid < 0)
                throw runtime_error("erro criando processo de renderização");
            // Inicialize o mapa de fontes só no filho. O Pango pode criar
            // threads durante a descoberta das famílias e deixar locks herdados
            // após fork().
            if (!pid) {
                try {
                    check_fonts(o);
                    bundle(o, records, i, chunks, model_dir);
                    _exit(0);
                } catch (const exception &e) {
                    report(format("chunk {}: {}", i, e.what()));
                    _exit(1);
                }
            }
            active.emplace(pid, pair{i, int(records.size())});
        }
    } catch (...) {
        while (!active.empty())
            collect();
        throw;
    }
    while (!active.empty())
        collect();
    if (failed || completed != total)
        throw runtime_error("geração incompleta, use --resume após a correção");
    TempDir tmp(out);
    write_file(tmp.path / "list.train", list);
    fs::rename(tmp.path / "list.train", out / "list.train");
    report("Concluído | " + (out / "list.train").string());
}

int main(int argc, char **argv) try {
    auto o = parse_options(argc, argv);
    cv::setNumThreads(1);
    fs::path out = *o.out_root;
    if (!o.render_text->empty()) {
        check_fonts(o);
        if (fs::exists(out))
            throw runtime_error("arquivo de comparação já existe");
        auto m = render(o, {1, normalize(*o.render_text)}, labels(o, 1, 1)[0]);
        if (!cv::imwrite(out.string(), m.pixels))
            throw runtime_error("falha gravando PNG");
        println("{}", m.meta.dump());
        return 0;
    }
    if (!getenv("V3_INSPECTOR"))
        throw runtime_error("execute por make_train_v3.sh");
    auto config = settings(o);
    auto config_file = out / "config.json";
    json old;
    bool legacy = false;
    if (*o.resume) {
        if (!fs::exists(config_file) || fs::exists(out / "list.train"))
            throw runtime_error(
                "--resume requer config.json e ausência de list.train");
        old = read_json(config_file);
        legacy = !old.contains("generator");
        for (auto &[key, value] : config.items()) {
            if (key == "jobs" || key.ends_with("_prob") ||
                (legacy && key == "generator"))
                continue;
            if (key == "shares" &&
                ranges::all_of(categories, [&](const string &cat) {
                    return abs(old.at(key).at(cat).get<double>() -
                               value.at(cat).get<double>()) < 1e-12;
                }))
                continue;
            if (!old.contains(key) || old.at(key) != value)
                throw runtime_error("configuração divergente: " + key);
        }
        if (legacy)
            report(
                "Retomada da V3 Python. Os novos chunks usam a sequência C++.");
    }
    fs::path model_dir = root;
    auto pdfocr = getenv("PDFOCR_ROOT") ? fs::path(getenv("PDFOCR_ROOT"))
                                        : root.parent_path() / "pdfocr";
    if (legacy || (!fs::exists(root / (*o.lang + ".traineddata")) &&
                   *o.lang != "migne512"))
        model_dir = pdfocr;
    auto model = model_dir / (*o.lang + ".traineddata");
    config["model_sha256"] = sha256(model);
    if (*o.resume && !legacy &&
        old.at("model_sha256") != config.at("model_sha256"))
        throw runtime_error("modelo de captura divergente");
    if (!*o.resume) {
        if (!fs::create_directories(out))
            throw runtime_error("diretório já existe: " + out.string());
        TempDir tmp(out);
        write_file(tmp.path / "config.json", config.dump(2) + "\n");
        fs::rename(tmp.path / "config.json", config_file);
    }
    report("Modelo de captura | " + model.string());
    optional<Alphabet> alphabet;
    if (!o.traineddata->empty()) {
        auto charset = out / "model.lstm-unicharset";
        run({(tess / "build/bin/combine_tessdata").string(), "-e",
             *o.traineddata, charset.string()},
            out / "combine_tessdata.log");
        alphabet.emplace(charset);
    } else if (!o.unicharset->empty())
        alphabet.emplace(*o.unicharset);
    int total = 0;
    Corpus source(o);
    Line line;
    while (source.next(line)) {
        if (alphabet && !alphabet->covers(line.text))
            throw runtime_error(
                format("linha {} fora do unicharset: {}", line.id, line.text));
        if (++total % 500000 == 0)
            report(format("Entrada | {} linhas verificadas", total));
    }
    if (!total)
        throw runtime_error("texto sem linhas utilizáveis");
    generate(o, total, model_dir);
    return 0;
} catch (const exception &e) {
    println(stderr, "Erro: {}", e.what());
    return 1;
}
