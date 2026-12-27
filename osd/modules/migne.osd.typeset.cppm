// Composição com Pango. Desenha cada cluster separadamente para saber a que
// texto pertence cada pixel de tinta, inclusive em escritas cursivas RTL.
module;
#include <cairo.h>
#include <fontconfig/fontconfig.h>
#include <glib-object.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <pango/pangocairo.h>
#include <pango/pangofc-font.h>
export module migne.osd.typeset;

import std;

namespace migne::osd {

template <class T, auto Release> using Handle = std::unique_ptr<T, decltype(Release)>;

export struct Typeset {
    cv::Mat1f coverage;             // 2x, 1 = tinta
    cv::Mat1i ids;                  // 0 = fundo, i + 1 = clusters[i]
    std::vector<std::string> clusters;
    std::vector<int> areas;         // pixels de cada cluster em ids
};

export struct Style {
    std::string font;    // descrição Pango
    double pixels = 80;  // corpo em 2x
    double stroke = 0;   // reforço do traço em pixels
    double tracking = 0; // espaço extra, só para escritas não cursivas
};

export void add_font_directory(const std::filesystem::path &path) {
    if (!FcConfigAppFontAddDir(nullptr, reinterpret_cast<const FcChar8 *>(path.c_str()))) {
        throw std::runtime_error("fontes indisponíveis: " + path.string());
    }
}

struct Layout {
    Handle<PangoContext, g_object_unref> context{
        pango_font_map_create_context(pango_cairo_font_map_get_default()), g_object_unref};
    Handle<PangoLayout, g_object_unref> layout{pango_layout_new(context.get()), g_object_unref};

    Layout(const std::string &text, const Style &style) {
        Handle<PangoFontDescription, pango_font_description_free> font(
            pango_font_description_from_string(style.font.c_str()), pango_font_description_free);
        pango_font_description_set_absolute_size(font.get(), style.pixels * PANGO_SCALE);
        pango_layout_set_font_description(layout.get(), font.get());
        Handle<PangoAttrList, pango_attr_list_unref> attributes(pango_attr_list_new(),
                                                               pango_attr_list_unref);
        pango_attr_list_insert(attributes.get(), pango_attr_fallback_new(FALSE));
        if (style.tracking > 0) {
            pango_attr_list_insert(attributes.get(),
                                   pango_attr_letter_spacing_new(int(style.tracking * PANGO_SCALE)));
        }
        pango_layout_set_attributes(layout.get(), attributes.get());
        pango_layout_set_single_paragraph_mode(layout.get(), TRUE);
        pango_layout_set_text(layout.get(), text.data(), int(text.size()));
    }
};

// Família e estilo efetivos. Detecta substituições silenciosas do fontconfig.
export std::string resolved_font(const std::string &font) {
    Layout probe("x", {.font = font});
    Handle<PangoFontDescription, pango_font_description_free> request(
        pango_font_description_from_string(font.c_str()), pango_font_description_free);
    Handle<PangoFont, g_object_unref> loaded(
        pango_context_load_font(probe.context.get(), request.get()), g_object_unref);
    if (!loaded) {
        return {};
    }
    FcPattern *pattern = pango_fc_font_get_pattern(PANGO_FC_FONT(loaded.get()));
    FcChar8 *file = nullptr;
    FcPatternGetString(pattern, FC_FILE, 0, &file);
    Handle<PangoFontDescription, pango_font_description_free> actual(
        pango_font_describe(loaded.get()), pango_font_description_free);
    const std::string wanted = pango_font_description_get_family(request.get());
    const std::string found = pango_font_description_get_family(actual.get());
    return wanted == found && file ? reinterpret_cast<const char *>(file) : std::string{};
}

export bool covers(const std::string &font, const std::string &text) {
    Layout probe(text, {.font = font});
    return pango_layout_get_unknown_glyphs_count(probe.layout.get()) == 0;
}

export Typeset typeset(const std::string &text, const Style &style) {
    Layout page(text, style);
    if (pango_layout_get_unknown_glyphs_count(page.layout.get())) {
        throw std::runtime_error("glifo ausente em " + style.font);
    }
    PangoRectangle ink;
    pango_layout_get_pixel_extents(page.layout.get(), &ink, nullptr);
    if (ink.width <= 0 || ink.height <= 0 || ink.width > 12000) {
        throw std::runtime_error("dimensões de tinta inválidas");
    }
    // Mesma folga vertical do V3, exigida por warp().
    const int width = (ink.width + 43) / 4 * 4;
    const int height = (ink.height + 81 + 2 * int(width * .006)) / 2 * 2;
    cv::Mat1b mask(height, width, uchar(0));
    Typeset out;
    out.ids = cv::Mat1i(height, width, 0);
    cv::Mat1i best(height, width, 0);
    cv::Mat1b scratch(height, width, uchar(0));
    Handle<cairo_surface_t, cairo_surface_destroy> surface(
        cairo_image_surface_create_for_data(scratch.data, CAIRO_FORMAT_A8, width, height,
                                            int(scratch.step)),
        cairo_surface_destroy);
    Handle<cairo_t, cairo_destroy> context(cairo_create(surface.get()), cairo_destroy);
    cairo_t *cr = context.get();
    cairo_set_line_join(cr, CAIRO_LINE_JOIN_ROUND);
    const double left = 20 - ink.x;
    const double top = (height - ink.height) / 2 - ink.y;

    Handle<PangoLayoutIter, pango_layout_iter_free> iter(
        pango_layout_get_iter(page.layout.get()), pango_layout_iter_free);
    const double baseline = top + double(pango_layout_iter_get_baseline(iter.get())) / PANGO_SCALE;
    do {
        PangoLayoutRun *run = pango_layout_iter_get_run_readonly(iter.get());
        if (!run) {
            continue;
        }
        PangoRectangle logical;
        pango_layout_iter_get_run_extents(iter.get(), nullptr, &logical);
        double x = left + double(logical.x) / PANGO_SCALE;
        PangoGlyphItemIter cluster;
        for (gboolean more = pango_glyph_item_iter_init_start(&cluster, run, text.c_str()); more;
             more = pango_glyph_item_iter_next_cluster(&cluster)) {
            const auto [first, last] = std::minmax(cluster.start_index, cluster.end_index);
            const std::string piece = text.substr(first, last - first);
            // Em RTL o iterador anda em ordem lógica, com glifos decrescentes.
            const bool forward = cluster.start_glyph < cluster.end_glyph;
            const int begin = forward ? cluster.start_glyph : cluster.end_glyph + 1;
            const int end = forward ? cluster.end_glyph : cluster.start_glyph + 1;
            double offset = 0;
            for (int g = 0; g < begin; ++g) {
                offset += run->glyphs->glyphs[g].geometry.width;
            }
            PangoGlyphString part{end - begin, run->glyphs->glyphs + begin,
                                  run->glyphs->log_clusters + begin, 0};
            PangoRectangle box;
            pango_glyph_string_extents(&part, run->item->analysis.font, &box, nullptr);
            if (box.width <= 0 || box.height <= 0) {
                continue;
            }
            const double gx = x + offset / PANGO_SCALE;
            cairo_new_path(cr);
            cairo_move_to(cr, gx, baseline);
            pango_cairo_glyph_string_path(cr, run->item->analysis.font, &part);
            if (style.stroke > 0) {
                cairo_set_line_width(cr, style.stroke);
                cairo_stroke_preserve(cr);
            }
            cairo_fill(cr);
            cairo_surface_flush(surface.get());

            const int id = int(out.clusters.size()) + 1;
            cv::Rect area(int(gx + double(box.x) / PANGO_SCALE) - 4,
                          int(baseline + double(box.y) / PANGO_SCALE) - 4,
                          box.width / PANGO_SCALE + 9, box.height / PANGO_SCALE + 9);
            area &= cv::Rect(0, 0, width, height);
            int count = 0;
            for (int row = area.y; row < area.br().y; ++row) {
                for (int col = area.x; col < area.br().x; ++col) {
                    const int value = scratch(row, col);
                    if (value == 0) {
                        continue;
                    }
                    mask(row, col) = uchar(std::max<int>(mask(row, col), value));
                    if (value > best(row, col)) {
                        best(row, col) = value;
                        if (value > 127) {
                            out.ids(row, col) = id;
                            ++count;
                        }
                    }
                }
            }
            scratch(area).setTo(0);
            cairo_surface_mark_dirty(surface.get());
            out.clusters.push_back(piece);
            out.areas.push_back(count);
        }
    } while (pango_layout_iter_next_run(iter.get()));
    if (cairo_status(cr) != CAIRO_STATUS_SUCCESS) {
        throw std::runtime_error(cairo_status_to_string(cairo_status(cr)));
    }
    mask.convertTo(out.coverage, CV_32F, 1. / 255);
    return out;
}
} // namespace migne::osd
