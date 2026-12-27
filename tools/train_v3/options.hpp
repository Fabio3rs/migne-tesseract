#pragma once
#include "common.hpp"
constexpr auto generator_version = "v3-cpp-1";

template <class T> using Option = argparse::option<T>;
struct Options {
    static constexpr argparse::info argparse_info{
        .description =
            "Gera TIFF, BOX e LSTMF para o treinamento do Migne512."};
    Option<string> training_text{
        .value = (root / "teste2.selected-20pct.training_text").string(),
        .short_name = 't',
        .help = "Corpus UTF-8"};
    Option<string> out_root{
        .short_name = 'o', .help = "Diretório de saída", .required = true};
    Option<int> chunk_lines{
        .value = 5000, .short_name = 'c', .help = "Linhas por LSTMF"};
    Option<int> jobs{.value =
                         int(clamp(thread::hardware_concurrency(), 1u, 4u)),
                     .short_name = 'j',
                     .help = "Chunks simultâneos"};
    Option<optional<int>> limit{.help = "Limite de linhas físicas"};
    Option<string> unicharset{.help = "Validar o alfabeto"};
    Option<string> traineddata{.help = "Extrair o alfabeto para validação"};
    Option<int> preview{.help = "Guardar os primeiros N rasters"};
    Option<uint64_t> seed{.value = 42, .help = "Semente reproduzível"};
    Option<Strings> profiles{.help = "binary fax gray PO002 PO009 PO023"};
    Option<string> noise{.value = "mixed",
                         .help =
                             "mixed ou uma variante compatível com os perfis"};
    Option<optional<double>> stack_prob{.help =
                                            "Fração com efeitos extras (0.15)"};
    Option<optional<double>> light_prob{.help = "Fração com ruído leve (0.20)"};
    Option<optional<double>> clean_prob{.help = "Fração limpa (0.10)"};
    Option<string> po_mode{.value = "rgb", .help = "rgb ou adaptive"};
    Option<Strings> fonts{.short_name = 'f', .help = "Famílias Pango"};
    Option<string> lang{.short_name = 'l',
                        .help = "Modelo de captura (migne512)"};
    argparse::flag keep_pages{.help = "Manter TIFF e BOX"};
    argparse::flag resume{.help = "Retomar chunks validados"};
    Option<string> render_text{.help =
                                   "Renderizar uma linha de comparação em PNG"};
};
const map<string, Strings> variants{
    {"binary", {"classic", "classic", "pressed", "worn", "rough"}},
    {"fax", {"classic", "stepped"}},
    {"gray", {"classic", "screen", "faded"}},
    {"paper", {"fine", "fine", "showthrough", "classic"}}};
const Strings profiles = {"binary", "fax", "gray", "PO002", "PO009", "PO023"};
const Strings categories = {"clean", "light", "stacked", "realistic"};
const Strings &effects(const string &p) {
    return variants.at(p.starts_with("PO") ? "paper" : p);
}

array<double, 4> proportions(const Options &o) {
    array<optional<double>, 3> requested{*o.clean_prob, *o.light_prob,
                                         *o.stack_prob};
    array<double, 4> shares{.1, .2, .15, 0};
    double fixed = 0, implicit = 0;
    for (int i = 0; i < 3; i++) {
        if (requested[i]) {
            double p = *requested[i];
            if (!(p >= 0 && p <= 1))
                throw invalid_argument("fração fora de [0,1]");
            fixed += p;
        } else
            implicit += shares[i];
    }
    if (fixed > 1 + 1e-12)
        throw invalid_argument("frações somam mais de 1");
    double scale = *o.noise == "mixed" && implicit > 0
                       ? clamp((1 - fixed) / implicit, 0., 1.)
                       : 0;
    for (int i = 0; i < 3; i++)
        shares[i] = requested[i].value_or(shares[i] * scale);
    shares[3] = max(0., 1 - (shares[0] + shares[1] + shares[2]));
    return shares;
}

// SplitMix64 separa a sequência por linha da usada para embaralhar o lote.
uint64_t mix_seed(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
Strings labels(const Options &o, int n, int index) {
    auto shares = proportions(o);
    array<int, 4> count{}, order{0, 1, 2, 3};
    int left = n;
    for (int i : order) {
        double target = round(n * shares[i] * 1e10) / 1e10;
        count[i] = int(target);
        left -= count[i];
        shares[i] = target - count[i];
    }
    stable_sort(order.begin(), order.end(),
                [&](int a, int b) { return shares[a] > shares[b]; });
    for (int j = 0; j < left; j++)
        count[order[j]]++;
    Strings result;
    for (int i = 0; i < 4; i++)
        result.insert(result.end(), count[i], categories[i]);
    shuffle(result.begin(), result.end(),
            mt19937_64(mix_seed(*o.seed) ^ mix_seed(index + 0x100000000ULL)));
    return result;
}
json settings(const Options &o) {
    auto shares = proportions(o);
    json quota;
    for (int i = 0; i < 4; i++)
        quota[categories[i]] = shares[i];
    auto nullable = [](auto x) { return x ? json(*x) : json(nullptr); };
    return {{"training_text", *o.training_text},
            {"out_root", *o.out_root},
            {"chunk_lines", *o.chunk_lines},
            {"jobs", *o.jobs},
            {"limit", nullable(*o.limit)},
            {"keep_pages", *o.keep_pages},
            {"preview", *o.preview},
            {"seed", *o.seed},
            {"profiles", *o.profiles},
            {"fonts", *o.fonts},
            {"po_mode", *o.po_mode},
            {"noise", *o.noise},
            {"lang", *o.lang},
            {"shares", quota},
            {"clean_prob", nullable(*o.clean_prob)},
            {"light_prob", nullable(*o.light_prob)},
            {"stack_prob", nullable(*o.stack_prob)},
            {"traineddata",
             o.traineddata->empty() ? json(nullptr) : json(*o.traineddata)},
            {"unicharset",
             o.unicharset->empty() ? json(nullptr) : json(*o.unicharset)},
            {"generator", generator_version}};
}
Options parse_options(int argc, char **argv) {
    // O argparse do SDK acumula opções repetidas. Aceite também listas da V3.
    vector<char *> args{argv[0]};
    for (int i = 1; i < argc; i++) {
        string_view key = argv[i];
        args.push_back(argv[i]);
        if (key == "--profiles" || key == "--fonts" || key == "-f") {
            char *flag = argv[i];
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                if (args.back() != flag)
                    args.push_back(flag);
                args.push_back(argv[++i]);
            }
        }
    }
    int n = args.size();
    args.push_back(nullptr);
    auto o = argparse::parse_or_exit<Options>(n, args.data());
    if (*o.jobs < 1 || *o.chunk_lines < 1 || o.limit->value_or(1) < 1 ||
        *o.preview < 0)
        throw invalid_argument(
            "jobs, chunk e limite devem ser positivos, preview não negativo");
    if (!o.unicharset->empty() && !o.traineddata->empty())
        throw invalid_argument("escolha --traineddata ou --unicharset");
    if (*o.po_mode != "rgb" && *o.po_mode != "adaptive")
        throw invalid_argument("modo PO inválido");
    if (o.fonts->empty())
        *o.fonts = {"New Athena Unicode", "Old Standard TT", "GFS Didot"};
    if (o.profiles->empty()) {
        o.profiles->assign(12, "binary");
        o.profiles->insert(o.profiles->end(), profiles.begin(), profiles.end());
    }
    for (auto &p : *o.profiles) {
        if (!ranges::contains(profiles, p))
            throw invalid_argument("perfil inválido: " + p);
        if (*o.noise != "mixed" && !ranges::contains(effects(p), *o.noise))
            throw invalid_argument("efeito incompatível com " + p);
    }
    proportions(o);
    *o.out_root = fs::weakly_canonical(fs::absolute(*o.out_root)).string();
    if (o.lang->empty()) {
        *o.lang = "migne512";
        if (*o.resume) {
            ifstream in(fs::path(*o.out_root) / "config.json");
            if (in)
                *o.lang = json::parse(in).at("lang").get<string>();
        }
    }
    return o;
}
