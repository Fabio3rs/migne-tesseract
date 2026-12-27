#pragma once
#include "corpus.hpp"
#include "pages.hpp"
void report(const string &message) {
    time_t now = time(nullptr);
    tm local{};
    localtime_r(&now, &local);
    auto s = format("[{:02}:{:02}:{:02}] {}\n", local.tm_hour, local.tm_min,
                    local.tm_sec, message);
    fputs(s.c_str(), stderr);
    fflush(stderr);
}
string sha256(const fs::path &path) {
    ifstream in(path, ios::binary);
    if (!in)
        throw runtime_error("arquivo ausente: " + path.string());
    Handle<EVP_MD_CTX, EVP_MD_CTX_free> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr))
        throw runtime_error("SHA-256 indisponível");
    array<char, 65536> buffer;
    while (in) {
        in.read(buffer.data(), buffer.size());
        if (!EVP_DigestUpdate(ctx.get(), buffer.data(), in.gcount()))
            throw runtime_error("erro no SHA-256");
    }
    unsigned char digest[32];
    if (!in.eof() || !EVP_DigestFinal_ex(ctx.get(), digest, nullptr))
        throw runtime_error("erro na leitura de " + path.string());
    string result;
    for (auto c : digest)
        result += format("{:02x}", c);
    return result;
}
struct TempDir {
    fs::path path;
    explicit TempDir(const fs::path &out) {
        string pattern = (out / ".v3-XXXXXX").string();
        if (!mkdtemp(pattern.data()))
            throw runtime_error("erro criando temporário");
        path = pattern;
    }
    ~TempDir() {
        error_code ec;
        fs::remove_all(path, ec);
    }
};
void write_file(const fs::path &path, const string &content) {
    ofstream stream(path);
    stream.exceptions(ios::failbit | ios::badbit);
    stream << content;
    stream.close();
}
json read_json(const fs::path &path) {
    ifstream input(path);
    if (!input)
        throw runtime_error("arquivo ausente: " + path.string());
    return json::parse(input);
}
void run(Strings args, const fs::path &log, bool merge = true) {
    vector<char *> argv;
    for (auto &arg : args)
        argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t child = fork();
    if (child < 0)
        throw runtime_error("erro criando processo");
    if (!child) {
        int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0 ||
            (merge && dup2(fd, STDERR_FILENO) < 0))
            _exit(126);
        close(fd);
        alarm(1800);
        execv(argv[0], argv.data());
        _exit(127);
    }
    int status;
    while (waitpid(child, &status, 0) < 0)
        if (errno != EINTR)
            throw runtime_error("erro aguardando processo");
    if (!WIFEXITED(status) || WEXITSTATUS(status))
        throw runtime_error("falha executando " + args[0] +
                            (merge ? ". Veja " + log.string() : ""));
}
bool reusable(const fs::path &target, const vector<Line> &records) {
    if (!fs::exists(target))
        return false;
    auto manifest = read_json(fs::path(target).replace_extension(".json"));
    auto &rows = manifest.at("lines");
    if (rows.size() != records.size())
        throw runtime_error("tamanho divergente em " + target.string());
    for (size_t i = 0; i < records.size(); i++)
        if (rows[i].at("line") != records[i].id ||
            rows[i].at("text") != records[i].text)
            throw runtime_error("entrada divergente em " + target.string());
    if (manifest.at("sha256") != sha256(target))
        throw runtime_error("SHA-256 divergente em " + target.string());
    return true;
}
void bundle(const Options &o, const vector<Line> &records, int index,
            int chunks, const fs::path &model_dir) {
    auto start = Clock::now();
    auto seconds = [&] {
        return chrono::duration<double>(Clock::now() - start).count();
    };
    auto prefix = format("chunk {}/{} | PID {} | ", index, chunks, getpid());
    auto name = format("synth_{:06}", index);
    fs::path out = *o.out_root;
    report(prefix + format("renderizando {} linhas", records.size()));
    auto cats = labels(o, records.size(), index);
    vector<Raster> rasters;
    rasters.reserve(records.size());
    for (auto &line : records) {
        try {
            auto raster = render(o, line, cats[rasters.size()]);
            if (line.id <= *o.preview) {
                auto png =
                    out / format("{:06}-{}.png", line.id,
                                 raster.meta.at("profile").get<string>());
                if (!cv::imwrite(png.string(), raster.pixels))
                    throw runtime_error("falha gravando PNG");
            }
            rasters.push_back(std::move(raster));
        } catch (const exception &e) {
            throw runtime_error(format("linha {}: {}", line.id, e.what()));
        }
        if (rasters.size() % 500 == 0 && rasters.size() < records.size())
            report(prefix + format("{}/{} linhas | {:.1f} linhas/s",
                                   rasters.size(), records.size(),
                                   rasters.size() / seconds()));
    }
    auto pages = plan_pages(rasters);
    TempDir tmp(out);
    string base = (tmp.path / name).string(), target = (out / name).string();
    report(prefix + format("gravando TIFF e BOX de {} páginas", pages.size()));
    write_pages(base, pages, rasters);
    report(prefix + "gerando " + name + ".lstmf");
    run({(tess / "build/bin/tesseract").string(), base + ".tif", base, "-l",
         *o.lang, "--tessdata-dir", model_dir.string(), "--psm", "6",
         (tess / "tessdata/configs/lstm.train").string()},
        target + ".log");
    report(prefix + "validando transcrições");
    auto info = tmp.path / "samples.json";
    run({getenv("V3_INSPECTOR"), base + ".lstmf"}, info, false);
    auto actual = read_json(info);
    // TrainFromBoxes embaralha as páginas. Compare o multiconjunto completo.
    unordered_map<string, int> counts;
    for (auto &line : records)
        counts[line.text]++;
    for (auto &value : actual.at("texts"))
        --counts[value.get<string>()];
    if (actual.at("samples") != records.size() ||
        ranges::any_of(counts, [](auto &pair) { return pair.second != 0; }))
        throw runtime_error("transcrições divergentes em " + name + ". Veja " +
                            target + ".log");
    json manifest = {{"generator", generator_version},
                     {"sha256", sha256(base + ".lstmf")},
                     {"pages", pages.size()},
                     {"lines", json::array()}};
    for (auto &r : rasters)
        manifest["lines"].push_back(std::move(r.meta));
    write_file(base + ".json", manifest.dump(2) + "\n");
    fs::rename(base + ".json", target + ".json");
    if (*o.keep_pages)
        for (string ext : {".tif", ".box"})
            fs::rename(base + ext, target + ext);
    fs::rename(base + ".lstmf", target + ".lstmf");
    report(prefix + format("{}.lstmf validado em {:.1f}s", name, seconds()));
}
