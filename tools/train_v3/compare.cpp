#include <cairo.h>
#include <glib-object.h>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp> // Operadores de MatExpr ausentes na interface do módulo.
import std;
import opencv4;
import pangocairo;
import argparse;
import pdfocr.ocr.noise;
import sqlite3;
import xml2;
#include "common.hpp"
#include "corpus.hpp"

struct Case {
    int id;
    string profile, effect, font, title;
    vector<int> audit;
    string number;
};
// IDs da amostra original de noise/lines.parquet (nchars >= 20, ordem por id).
// Fixar o conjunto permite repetir a auditoria sem carregar o parquet no
// treino.
const vector<Case> cases{
    {39418,
     "binary",
     "worn",
     "New Athena Unicode",
     "Desgaste",
     {39532, 39558, 39560, 39641, 39660, 39727, 39737, 39822, 39880, 39912,
      39931, 39947, 39956, 39987, 40063}},
    {151704,
     "binary",
     "rough",
     "Old Standard TT",
     "Bordas",
     {151396, 151527, 151570, 151610, 151795, 151821, 151832, 151845, 151932,
      151980, 152013, 152083, 152103, 152107, 152116}},
    {335377,
     "binary",
     "pressed",
     "Old Standard TT",
     "Pressão",
     {334888, 334904, 334936, 334968, 335014, 335168, 335269, 335315, 335381,
      335489, 335509, 335531, 335599, 335614, 335714}},
    {218315,
     "fax",
     "stepped",
     "Old Standard TT",
     "Serrilhado",
     {217136, 217138, 217196, 217233, 217236, 217261, 217299, 217384, 217463,
      217590, 217669, 217718, 217729, 217777, 217787}},
    {403835,
     "gray",
     "screen",
     "New Athena Unicode",
     "Trama",
     {325, 363432, 365920, 370131, 378696, 378811, 382358, 383416, 385444,
      391562, 395860, 396975, 397698, 404058, 405022}},
    {627020,
     "gray",
     "faded",
     "New Athena Unicode",
     "Tinta clara",
     {3914, 4026, 4066, 577744, 577973, 581833, 584089, 588255, 589981, 590823,
      598687, 600358, 600729, 607900, 609169}},
    {20, "PO002", "fine", "Old Standard TT", "Traço fino", {}, "486"},
    {9, "PO009", "fine", "Old Standard TT", "Traço fino", {}, "071"},
    {15, "PO023", "showthrough", "Old Standard TT", "Verso", {}, "270"}};
struct Sample {
    string page, text;
    cv::Mat image;
};
const fs::path reference_root =
    getenv("PDFOCR_ROOT") ? getenv("PDFOCR_ROOT") : "../pdfocr";
cv::Mat load_image(const string &page, int mode) {
    auto path = reference_root / "teste" / page.substr(0, page.find('-')) /
                "images" / (page + ".png");
    auto im = cv::imread(path.string(), mode);
    if (im.empty())
        throw runtime_error("imagem ausente: " + path.string());
    return im;
}
Sample original(sqlite3_db_ptr &db, int id) {
    auto q = sqlite3_prepare_v2(
        db, "SELECT page_id,bbox,coalesce(reviewed_text,qwen_text) FROM lines "
            "WHERE id=?");
    if (sqlite3_bind_int(q, 1, id) != SQLITE_OK ||
        sqlite3_step(q) != SQLITE_ROW)
        throw runtime_error(format("id ausente: {}", id));
    auto page = sqlite3_column_string(q, 0);
    auto b = json::parse(sqlite3_column_string(q, 1));
    auto image = load_image(page, cv::IMREAD_GRAYSCALE);
    auto rect = cv::Rect(b.at("x").get<int>(), b.at("y").get<int>() - 2,
                         b.at("w").get<int>(), b.at("h").get<int>() + 4);
    return {page, sqlite3_column_string(q, 2),
            image(rect & cv::Rect(0, 0, image.cols, image.rows)).clone()};
}
vector<cv::Rect> line_boxes(const Gray &gray) {
    Gray mask = gray < 160;
    int edge = gray.cols / 50;
    mask.colRange(0, edge).setTo(0);
    mask.colRange(gray.cols - edge, gray.cols).setTo(0);
    cv::Mat1i labels, stats;
    cv::Mat centroids;
    int count =
        cv::connectedComponentsWithStats(mask, labels, stats, centroids);
    vector<bool> valid(count);
    for (int i = 1; i < count; i++)
        valid[i] = stats(i, cv::CC_STAT_AREA) >= 12 &&
                   stats(i, cv::CC_STAT_HEIGHT) >= 4;
    vector<cv::Rect> boxes;
    cv::Rect box;
    int rows = 0;
    auto flush = [&] {
        if (rows >= 10)
            boxes.push_back(box);
        rows = 0;
        box = {};
    };
    for (int y = 0; y < gray.rows; y++) {
        int n = 0, left = gray.cols, right = 0;
        for (int x = 0; x < gray.cols; x++)
            if (valid[labels(y, x)]) {
                left = min(x, left);
                right = x;
                n++;
            }
        if (n <= 6)
            continue;
        if (rows && y - box.br().y >= 8)
            flush();
        box |= cv::Rect(left, y, right - left + 1, 1);
        rows++;
    }
    flush();
    return boxes;
}
vector<Sample> read_po(const Case &c) {
    string page = c.profile + "-" + c.number;
    auto im = load_image(page, cv::IMREAD_COLOR);
    auto boxes = line_boxes(grayscale(im));
    Strings lines;
    for (auto &entry : fs::directory_iterator(reference_root / "teste" /
                                              c.profile / "text")) {
        if (!entry.path().filename().string().ends_with("-" + c.number +
                                                        ".txt"))
            continue;
        Handle<xmlDoc, xmlFreeDoc> doc(
            xmlReadFile(entry.path().c_str(), nullptr, XML_PARSE_NONET),
            xmlFreeDoc);
        if (!doc || !xmlDocGetRootElement(doc.get()))
            throw runtime_error("XML inválido: " + page);
        for (auto node = xmlDocGetRootElement(doc.get())->children; node;
             node = node->next) {
            if (string_view(reinterpret_cast<const char *>(node->name)) !=
                "bloco")
                continue;
            auto text = xmlNodeGetContent(node);
            if (!text)
                continue;
            istringstream content(reinterpret_cast<char *>(text));
            xmlFree(text);
            string line;
            while (getline(content, line)) {
                line = normalize(line);
                if (!line.empty())
                    lines.push_back(line);
            }
        }
        break;
    }
    if (boxes.size() != lines.size())
        throw runtime_error("alinhamento ambíguo: " + page);
    vector<Sample> result;
    for (size_t i = 0; i < lines.size(); i++) {
        auto b = boxes[i];
        auto roi = cv::Rect(b.x - 2, b.y - 4, b.width + 4, b.height + 8) &
                   cv::Rect(0, 0, im.cols, im.rows);
        result.push_back({page, lines[i], im(roi).clone()});
    }
    return result;
}
cv::Mat at48(const cv::Mat &im) {
    cv::Mat out;
    cv::resize(im, out, {cvRound(48. * im.cols / im.rows), 48}, 0, 0,
               im.rows > 48 ? cv::INTER_AREA : cv::INTER_LINEAR);
    return out;
}
using Metrics = array<double, 4>;
Metrics measure(const cv::Mat &im) {
    auto gray = grayscale(im);
    Gray ink = gray < 128;
    double n = cv::countNonZero(ink);
    array<int, 256> hist{};
    for (auto v : gray)
        hist[v]++;
    auto quantile = [&](double p) {
        double pos = p * (gray.total() - 1);
        auto value = [&](int rank) {
            int i = 0;
            while (rank >= hist[i])
                rank -= hist[i++];
            return i;
        };
        return lerp(double(value(floor(pos))), double(value(ceil(pos))),
                    pos - floor(pos));
    };
    return {n / max(1, skeleton_length(ink)), 100 * n / gray.total(),
            quantile(.05), quantile(.90)};
}
Raster synthetic(const Case &c, const Sample &s, int seed, string version) {
    Options o;
    *o.seed = seed;
    *o.profiles = {c.profile};
    *o.fonts = {c.font};
    *o.noise = version == "classic" ? "classic" : c.effect;
    return render(o, {1, s.text},
                  version == "stacked" ? "stacked" : "realistic");
}
bool eligible(const string &s) {
    if (g_utf8_strlen(s.c_str(), -1) < 30)
        return false;
    for (auto p = s.c_str(); *p; p = g_utf8_next_char(p)) {
        auto c = g_utf8_get_char(p);
        if (c >= 0x590 && !(c >= 0x2000 && c < 0x2070))
            return false;
    }
    return true;
}
void audit(ostream &csv, const Case &c, const vector<Sample> &samples) {
    if (samples.size() != 15)
        throw runtime_error("amostra insuficiente para " + c.profile);
    int seed = 1000;
    for (auto &s : samples) {
        auto real = measure(at48(s.image));
        for (string version : {"classic", "adjusted"}) {
            auto stats = measure(at48(synthetic(c, s, seed, version).pixels));
            csv << s.page.substr(0, s.page.find('-')) << ',' << s.page << ','
                << version << ','
                << (version == "classic" ? "classic" : c.effect);
            for (size_t j = 0; j < stats.size(); j++)
                csv << format(",{:.3f}", abs(real[j] - stats[j]));
            csv << '\n';
        }
        ++seed;
    }
}
cv::Mat label(const string &text, int w, bool header = false) {
    int h = header ? 38 : 48;
    cv::Mat4b tile(h, w);
    Handle<cairo_surface_t, cairo_surface_destroy> surface(
        cairo_image_surface_create_for_data(tile.data, CAIRO_FORMAT_RGB24, w, h,
                                            w * 4),
        cairo_surface_destroy);
    Handle<cairo_t, cairo_destroy> ctx(cairo_create(surface.get()),
                                       cairo_destroy);
    auto cr = ctx.get();
    auto color = [&](int hex) {
        cairo_set_source_rgb(cr, ((hex >> 16) & 255) / 255.,
                             ((hex >> 8) & 255) / 255., (hex & 255) / 255.);
    };
    color(header ? 0x20324a : 0xe2e9f0);
    cairo_paint(cr);
    Handle<PangoLayout, g_object_unref> layout(pango_cairo_create_layout(cr),
                                               g_object_unref);
    Handle<PangoFontDescription, pango_font_description_free> font(
        pango_font_description_from_string(header ? "DejaVu Sans Bold 17px"
                                                  : "DejaVu Sans 13px"),
        pango_font_description_free);
    pango_layout_set_font_description(layout.get(), font.get());
    pango_layout_set_alignment(layout.get(), PANGO_ALIGN_CENTER);
    pango_layout_set_text(layout.get(), text.c_str(), -1);
    int width, height;
    pango_layout_get_pixel_size(layout.get(), &width, &height);
    color(header ? 0xffffff : 0x20324a);
    cairo_move_to(cr, (w - width) / 2, (h - height) / 2);
    pango_cairo_show_layout(cr, layout.get());
    cairo_surface_flush(surface.get());
    cv::Mat out;
    cv::cvtColor(tile, out, cv::COLOR_BGRA2BGR);
    return out;
}
void save(const fs::path &file, const cv::Mat &im) {
    if (!cv::imwrite(file.string(), im))
        throw runtime_error("erro gravando " + file.string());
}
struct Sheet {
    cv::Mat3b canvas;
    vector<int> offsets;
    explicit Sheet(const Strings &names) {
        int w = 3;
        for (auto &name : names) {
            offsets.push_back(w);
            w += (name == "Referência" || name == "Ruídos extras" ? 160 : 480) +
                 6;
        }
        canvas =
            cv::Mat3b(46 + 56 * cases.size(), w - 3, cv::Vec3b(255, 255, 255));
        for (size_t i = 0; i < names.size(); i++) {
            int width =
                (i + 1 < names.size() ? offsets[i + 1] : w) - offsets[i] - 6;
            put(i, 0, label(names[i], width, true));
        }
    }
    void put(int col, int row, const cv::Mat &im) {
        auto roi = canvas(cv::Rect(offsets[col], row ? 46 + 56 * (row - 1) : 4,
                                   im.cols, im.rows));
        if (im.channels() == 1)
            cv::cvtColor(im, roi, cv::COLOR_GRAY2BGR);
        else
            im.copyTo(roi);
    }
};
struct CompareArgs {
    argparse::positional<string> out{.help = "Diretório de saída"};
    argparse::flag audit{.help =
                             "Medir também 15 linhas adicionais por volume"};
};
int main(int argc, char **argv) try {
    auto args = argparse::parse_or_exit<CompareArgs>(argc, argv);
    cv::setNumThreads(1);
    auto db = sqlite3_open_v2((reference_root / "ocr.db").string(),
                              SQLITE_OPEN_READONLY);
    fs::path out = *args.out;
    if (!fs::create_directories(out))
        throw runtime_error("diretório existente: " + out.string());
    ofstream csv(out / "metrics.csv"), errors;
    csv.exceptions(ios::badbit | ios::failbit);
    csv << "page,version,profile,effect,seed,font,extras,stroke,ink_pct,p05,"
           "p90\n";
    if (*args.audit) {
        errors.open(out / "errors.csv");
        errors.exceptions(ios::badbit | ios::failbit);
        errors << "volume,page,version,variant,stroke,ink_pct,p05,p90\n";
    }
    Sheet originals(
        {"Referência", "Scan original", "V3 anterior", "V3 ajustada"});
    Sheet stacked({"Referência", "Scan original", "V3 ajustada",
                   "Ruídos extras", "V3 combinada"});
    map<string, string> names{{"drag", "arrasto"},
                              {"shadow", "sombra"},
                              {"dust", "poeira"},
                              {"streak", "risco"},
                              {"mottle", "manchas"}};
    int row = 0;
    for (auto &c : cases) {
        vector<Sample> more;
        Sample ref;
        if (c.number.empty()) {
            ref = original(db, c.id);
            if (*args.audit)
                for (int id : c.audit)
                    more.push_back(original(db, id));
        } else {
            auto lines = read_po(c);
            ref = lines.at(c.id);
            if (*args.audit)
                for (int i = 0; i < int(lines.size()) && more.size() < 15; i++)
                    if (i != c.id && eligible(lines[i].text))
                        more.push_back(lines[i]);
        }
        int seed = 42 + row++;
        auto title = label(ref.page + "\n" + c.title, 160);
        originals.put(0, row, title);
        stacked.put(0, row, title);
        save(out / (ref.page + "-title.png"), title);
        int col = 0;
        for (string version : {"original", "classic", "adjusted", "stacked"}) {
            cv::Mat image = ref.image;
            string extras, translated;
            if (version != "original") {
                auto raster = synthetic(c, ref, seed, version);
                image = raster.pixels;
                for (string name :
                     raster.meta.at("extra_noise").get<Strings>()) {
                    if (!extras.empty()) {
                        extras += ',';
                        translated += '\n';
                    }
                    extras += name;
                    translated += names.at(name);
                }
            }
            auto stem = ref.page + "-" + version;
            auto resized = at48(image);
            auto crop = resized.colRange(0, min(480, resized.cols));
            save(out / (stem + ".png"), image);
            save(out / (stem + "-crop.png"), crop);
            auto m = measure(resized);
            csv << format(
                "{},{},{},{},{},{},\"{}\",{:.3f},{:.2f},{:.1f},{:.1f}\n",
                ref.page, version, c.profile, c.effect, seed, c.font, extras,
                m[0], m[1], m[2], m[3]);
            col++;
            if (col <= 3)
                originals.put(col, row, crop);
            if (col == 1 || col == 3)
                stacked.put(col == 1 ? 1 : 2, row, crop);
            if (col == 4) {
                auto tile = label(translated, 160);
                save(out / (ref.page + "-extras.png"), tile);
                stacked.put(3, row, tile);
                stacked.put(4, row, crop);
            }
        }
        if (*args.audit)
            audit(errors, c, more);
        println(stderr, "{} | {} linhas adicionais", ref.page, more.size());
    }
    save(out / "originals.png", originals.canvas);
    save(out / "stacked.png", stacked.canvas);
    return 0;
} catch (const exception &e) {
    println(stderr, "Erro: {}", e.what());
    return 1;
}
