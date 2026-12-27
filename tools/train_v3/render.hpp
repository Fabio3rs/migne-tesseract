#pragma once
#include "options.hpp"
#include "stroke.hpp"

struct Random {
    cv::RNG rng;
    explicit Random(uint64_t seed) : rng(seed) {}
    float uniform(float a, float b) { return rng.uniform(a, b); }
    int integer(int a, int b) { return rng.uniform(a, b); }
    string choose(const Strings &v) { return v[integer(0, v.size())]; }
    Float normal(cv::Size size, float sigma = 1) {
        Float m(size);
        rng.fill(m, cv::RNG::NORMAL, 0, sigma);
        return m;
    }
    Float field(cv::Size size, float scale) {
        auto grid = normal({max(2, cvRound(size.width / scale)),
                            max(2, cvRound(size.height / scale))});
        Float m;
        cv::resize(grid, m, size, 0, 0, cv::INTER_CUBIC);
        return m;
    }
};
template <class T, auto release>
using Handle = unique_ptr<T, decltype(release)>;
void check_fonts(const Options &o) {
    PangoFontFamily **families = nullptr;
    int count = 0;
    pango_font_map_list_families(pango_cairo_font_map_get_default(), &families,
                                 &count);
    set<string> names;
    for (int i = 0; i < count; i++)
        names.insert(pango_font_family_get_name(families[i]));
    g_free(families);
    for (auto &font : *o.fonts) {
        Handle<PangoFontDescription, pango_font_description_free> fd(
            pango_font_description_from_string(font.c_str()),
            pango_font_description_free);
        auto family = pango_font_description_get_family(fd.get());
        if (!family || !names.contains(family))
            throw invalid_argument("fonte indisponível: " + font);
    }
}

// Rasterização a 2x. A caixa de tinta do Pango inclui acentos e descendentes.
Float coverage(const string &text, const string &font, const string &e,
               Random &r) {
    Handle<PangoContext, g_object_unref> pc(
        pango_font_map_create_context(pango_cairo_font_map_get_default()),
        g_object_unref);
    Handle<PangoLayout, g_object_unref> layout(pango_layout_new(pc.get()),
                                               g_object_unref);
    Handle<PangoFontDescription, pango_font_description_free> fd(
        pango_font_description_from_string(font.c_str()),
        pango_font_description_free);
    double px = r.uniform(69, 78);
    pango_font_description_set_absolute_size(fd.get(), px * PANGO_SCALE);
    pango_layout_set_font_description(layout.get(), fd.get());
    pango_layout_set_text(layout.get(), text.c_str(), -1);
    Handle<PangoAttrList, pango_attr_list_unref> attrs(pango_attr_list_new(),
                                                       pango_attr_list_unref);
    pango_attr_list_insert(
        attrs.get(), pango_attr_font_features_new("liga=0, clig=0, dlig=0"));
    if (e != "clean")
        pango_attr_list_insert(
            attrs.get(), pango_attr_letter_spacing_new(
                             int(r.uniform(.025, .075) * px * PANGO_SCALE)));
    pango_layout_set_attributes(layout.get(), attrs.get());
    if (pango_layout_get_unknown_glyphs_count(layout.get()))
        throw runtime_error("glifo ausente em " + font);
    PangoRectangle rect;
    pango_layout_get_pixel_extents(layout.get(), &rect, nullptr);
    if (rect.width <= 0 || rect.height <= 0 || rect.width > 30000)
        throw runtime_error("dimensões de tinta inválidas");
    int w = (rect.width + 43) / 4 * 4,
        h = (rect.height + 81 + 2 * int(w * .006)) / 2 * 2;
    Gray m(h, w, uchar(0));
    Handle<cairo_surface_t, cairo_surface_destroy> surface(
        cairo_image_surface_create_for_data(m.data, CAIRO_FORMAT_A8, w, h, w),
        cairo_surface_destroy);
    Handle<cairo_t, cairo_destroy> ctx(cairo_create(surface.get()),
                                       cairo_destroy);
    auto cr = ctx.get();
    cairo_move_to(cr, 20 - rect.x, (h - rect.height) / 2 - rect.y);
    pango_cairo_layout_path(cr, layout.get());
    if (e != "clean" && e != "light") {
        double weight =
            font == "GFS Didot" ? r.uniform(2.1, 3.6) : r.uniform(3, 4.6);
        if (e == "fine" || e == "showthrough")
            weight *= .34;
        if (e == "stepped")
            weight *= .47;
        if (e == "faded")
            weight *= .68;
        if (e == "worn")
            weight *= .85;
        cairo_set_line_width(cr, weight);
        cairo_set_line_join(cr, CAIRO_LINE_JOIN_ROUND);
        cairo_stroke_preserve(cr);
    }
    cairo_fill(cr);
    cairo_surface_flush(surface.get());
    if (cairo_status(cr) != CAIRO_STATUS_SUCCESS)
        throw runtime_error(cairo_status_to_string(cairo_status(cr)));
    Float result;
    m.convertTo(result, CV_32F, 1. / 255);
    return result;
}
Float resize_mask(const Float &m, cv::Size size, int mode = cv::INTER_AREA) {
    Float out;
    cv::resize(m, out, size, 0, 0, mode);
    return out;
}
Float scaled(const Float &m, double scale) {
    return resize_mask(
        m, {max(1, cvRound(m.cols * scale)), max(1, cvRound(m.rows * scale))});
}
Float blur(const Float &m, double sigma) {
    Float out;
    cv::GaussianBlur(m, out, {}, sigma);
    return out;
}
Gray bytes(const Float &m, double factor = 1, double offset = 0) {
    Gray out;
    m.convertTo(out, CV_8U, factor, offset);
    return out;
}
Float correlated(Float m, double sigma) {
    m = blur(m, sigma);
    cv::Scalar avg, sd;
    cv::meanStdDev(m, avg, sd);
    // Centralizar evita deslocamentos extremos nos recortes estreitos.
    m -= avg[0];
    m /= max(1e-6, sd[0]);
    return m;
}
Float smooth(Random &r, cv::Size size, double scale) {
    cv::Size small(int(size.width * 4 / scale) + 2,
                   int(size.height * 4 / scale) + 2);
    return resize_mask(correlated(r.normal(small), 2), size, cv::INTER_CUBIC);
}
Float warp(const Float &cov, Random &r) {
    int w = cov.cols, h = cov.rows;
    double skew =
        tan(clamp(r.rng.gaussian(.22), -.55, .55) * numbers::pi / 180);
    float curl = r.uniform(0, 4);
    bool right = r.integer(0, 2);
    float jitter = r.uniform(.2, 1.2);
    auto jit = resize_mask(smooth(r, {w / 8, h / 8}, 260. / 8), cov.size(),
                           cv::INTER_LINEAR);
    cv::Mat2f map(h, w);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float u = float(x) / w;
            if (!right)
                u = 1 - u;
            map(y, x) = {float(x),
                         float(y + curl * u * u + skew * (x - w * .5) +
                               jit(y, x) * jitter)};
        }
    Float out;
    cv::remap(cov, out, map, cv::noArray(), cv::INTER_LINEAR);
    if (!cv::countNonZero(out) || cv::countNonZero(out.rowRange(0, 12)) ||
        cv::countNonZero(out.rowRange(h - 12, h)))
        return cov;
    return out;
}
Float relief(const Float &cov, const string &e, Random &r) {
    Float pressure = r.field(cov.size(), 65), spread, inner;
    cv::dilate(cov, spread,
               cv::getStructuringElement(cv::MORPH_ELLIPSE, {3, 3}));
    if (e == "rough")
        cv::erode(cov, inner, cv::Mat());
    Float field;
    if (e == "rough")
        field = r.field(cov.size(), 3);
    if (e == "worn")
        field = r.field(cov.size(), r.uniform(2.1, 3.8));
    float base = r.uniform(.48, .86);
    Float out(cov.size());
    for (int y = 0; y < cov.rows; y++)
        for (int x = 0; x < cov.cols; x++) {
            float c = cov(y, x), p = pressure(y, x);
            if (e == "worn")
                out(y, x) =
                    c * (1 - clamp((field(y, x) + .32f * p - .92f) * .65f, 0.f,
                                   .86f));
            else {
                float amount = e == "pressed"
                                   ? clamp(base + .24f * p, 0.f, 1.f)
                                   : clamp(.24f + .45f * field(y, x) + .18f * p,
                                           -1.f, 1.f);
                out(y, x) = c + amount * (amount >= 0 ? spread(y, x) - c
                                                      : c - inner(y, x));
            }
        }
    return out;
}
Gray baird(const Float &cov, const string &p, const string &e, Random &r) {
    float sigma = r.uniform(1.4, 2.4), threshold = r.uniform(.31, .405),
          sensor = r.uniform(.04, .064);
    float density = r.uniform(.04, .12), wear = r.uniform(0, .13);
    if (e == "pressed") {
        threshold = r.uniform(.29, .34);
        wear = 0;
        sensor = .045;
    }
    if (e == "rough") {
        sigma = r.uniform(1.85, 2.45);
        threshold = .32;
    }
    auto value = blur(cov, sigma);
    auto paper = smooth(r, cov.size(), 50);
    auto noise = correlated(r.normal(cov.size()), .9);
    Float pits;
    if (wear)
        pits = correlated(r.normal(cov.size()), 2.5);
    Float near;
    cv::dilate(cov, near, cv::Mat::ones(11, 11, CV_8U));
    // Limitar o ruído à vizinhança dos glifos inclusive em classic.
    for (int y = 0; y < cov.rows; y++)
        for (int x = 0; x < cov.cols; x++) {
            float ink = (1 + density * paper(y, x)) * value(y, x);
            if (wear)
                ink *= clamp(1 - wear * max(0.f, pits(y, x)), 0.f, 1.f);
            value(y, x) =
                near(y, x) > 0 && ink + sensor * noise(y, x) > threshold ? 1
                                                                         : 0;
        }
    auto size = cv::Size(cov.cols / 2, cov.rows / 2);
    if (p == "fax") {
        Gray low = scaled(value, .33) < .5, out;
        cv::resize(low, out, size, 0, 0, cv::INTER_CUBIC);
        return out;
    }
    return bytes(resize_mask(value, size), -255, 255);
}
Gray monochrome(const Float &cov, const string &e, Random &r) {
    auto size = cv::Size(cov.cols / 2, cov.rows / 2);
    if (e == "stepped") {
        auto low = scaled(cov, r.uniform(.24, .30));
        Gray ink = low <= (.43 + .055 * r.field(low.size(), 2)), out;
        cv::resize(ink, out, cov.size(), 0, 0, cv::INTER_CUBIC);
        return out;
    }
    if (e == "screen") {
        auto low = blur(scaled(cov, r.uniform(.20, .29)), .47);
        float phase = r.uniform(0, 2 * numbers::pi);
        auto noise = r.normal(low.size(), 9);
        for (int y = 0; y < low.rows; y++)
            for (int x = 0; x < low.cols; x++)
                low(y, x) =
                    244 - 231 * low(y, x) + noise(y, x) +
                    24 * cos(2.8 * x + .35 * y + phase) * cos(2.9 * y - .4 * x);
        return bytes(blur(resize_mask(low, size, cv::INTER_CUBIC), .58));
    }
    Float paper, ink, mask;
    if (e == "faded") {
        mask = resize_mask(cov, size);
        ink = r.uniform(82, 105) + 24 * r.field(size, 7);
        paper = r.uniform(232, 250) + 2 * r.field(size, 13);
    } else {
        mask = resize_mask(blur(scaled(cov, r.uniform(.21, .325)), .55), size,
                           cv::INTER_CUBIC);
        paper = r.uniform(230, 251) + 3 * smooth(r, size, 36);
        ink = Float(size, r.uniform(0, 40));
        paper += r.normal(size, 2);
    }
    return bytes(paper + mask.mul(ink - paper));
}
cv::Mat capture(Float cov, const string &p, const string &e, Random &r) {
    auto size = cv::Size(cov.cols / 2, cov.rows / 2);
    if (e == "clean")
        return bytes(resize_mask(cov, size), -255, 255);
    if (e == "light") {
        auto mask = blur(resize_mask(cov, size), r.uniform(.35, .55));
        Float paper = r.uniform(245, 252) + 1.5 * r.field(size, 30);
        Float gray = paper + mask.mul(r.uniform(8, 26) - paper);
        return bytes(gray + r.normal(size, 1.5));
    }
    cov = warp(cov, r);
    if (p == "gray" || e == "stepped")
        return monochrome(cov, e, r);
    if (e == "worn" || e == "pressed" || e == "rough")
        cov = relief(cov, e, r);
    if (!p.starts_with("PO"))
        return baird(cov, p, e, r);
    auto profile = po::preset(p);
    profile.ink.wear = r.uniform(.075, .16);
    profile.ink.blur = r.uniform(.5, .85);
    if (e == "fine" || e == "showthrough") {
        profile.ink.threshold = r.uniform(.455, .535);
        profile.ink.fading = r.uniform(.04, .17);
    }
    auto mask = resize_mask(cov, size);
    auto out = po::render(mask, profile, {.seed = r.rng.next(), .line = true});
    if (e == "showthrough") {
        Float ghost;
        cv::flip(mask, ghost, 1);
        auto shift = cv::Matx23f(1, 0, size.width / 3, 0, 1, size.height / 4);
        cv::warpAffine(ghost, mask, shift, size, cv::INTER_NEAREST,
                       cv::BORDER_WRAP);
        ghost = blur(mask, 1.6);
        auto opacity = r.field(size, 45);
        for (int y = 0; y < out.rows; y++)
            for (int x = 0; x < out.cols; x++)
                out(y, x) *=
                    1 - ghost(y, x) *
                            clamp(.06f + .025f * opacity(y, x), .015f, .11f);
    }
    return out;
}
Strings stack_effects(cv::Mat &image, uint64_t seed) {
    Strings extra{"streak", "shadow", "dust", "drag", "mottle"};
    mt19937_64 gen(seed);
    shuffle(extra.begin(), extra.end(), gen);
    Random r(gen());
    extra.resize(r.integer(2, 4));
    int h = image.rows, w = image.cols;
    cv::Mat pixels;
    image.convertTo(pixels, CV_32F);
    for (auto &e : extra) {
        if (e == "drag") {
            int dx = max(1, cvRound(h * r.uniform(.04, .09)));
            cv::Mat echo;
            cv::warpAffine(pixels, echo, cv::Matx23f(1, 0, dx, 0, 1, 1),
                           image.size(), cv::INTER_LINEAR,
                           cv::BORDER_REPLICATE);
            cv::addWeighted(pixels, .76, echo, .24, 0, pixels);
            continue;
        }
        Float delta(h, w, 0.f);
        if (e == "dust") {
            int n = 1 + poisson_distribution<int>(w / 110.)(gen);
            for (int i = 0; i < n; i++) {
                int x = r.integer(0, w), y = r.integer(0, h),
                    radius = r.integer(0, 3) ? 1 : 2;
                cv::circle(delta, {x, y}, radius, -r.uniform(95, 195), -1);
            }
            delta = blur(delta, .55);
        } else if (e == "mottle") {
            delta = 13 * r.field(image.size(), 3);
            cv::max(delta, -34, delta);
            cv::min(delta, 34, delta);
        } else if (e == "shadow") {
            float center = r.uniform(0, w), width = h * r.uniform(.7, 1.8),
                  amp = -r.uniform(30, 64);
            for (int x = 0; x < w; x++)
                delta.col(x).setTo(amp *
                                   exp(-.5 * pow((x - center) / width, 2)));
        } else {
            float center = h * r.uniform(.12, .88), amp = r.uniform(38, 78);
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    delta(y, x) = amp * exp(-.5 * pow((y - center - 1 +
                                                       2. * x / max(1, w - 1)) /
                                                          (h * .018),
                                                      2));
        }
        if (pixels.channels() == 1)
            pixels += delta;
        else {
            cv::Mat rgb;
            cv::cvtColor(delta, rgb, cv::COLOR_GRAY2BGR);
            pixels += rgb;
        }
    }
    pixels.convertTo(image, CV_8U);
    return extra;
}
Gray grayscale(const cv::Mat &im) {
    if (im.channels() == 1)
        return im;
    Gray gray;
    cv::cvtColor(im, gray, cv::COLOR_BGR2GRAY);
    return gray;
}
Gray adaptive_gray(const cv::Mat &im) {
    Float gray, paper;
    grayscale(im).convertTo(gray, CV_32F);
    cv::morphologyEx(gray, paper, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, {21, 21}));
    Float contrast = blur(paper, 7) - gray;
    auto values = contrast.clone();
    auto q = values.begin() + ptrdiff_t((values.total() - 1) * .995);
    nth_element(values.begin(), q, values.end());
    return bytes(contrast, -225. / max(100.f, *q), 248);
}
struct Line {
    int id;
    string text;
};
struct Raster {
    cv::Mat pixels;
    json meta;
};
Raster render(const Options &o, const Line &line, const string &category) {
    uint64_t seed =
        mix_seed(*o.seed + uint64_t(line.id) * 0x9e3779b97f4a7c15ULL);
    Random r(seed);
    string profile = r.choose(*o.profiles), font = r.choose(*o.fonts);
    string effect = *o.noise;
    if (category == "clean" || category == "light")
        profile = effect = category;
    else if (effect == "mixed")
        effect = Random(mix_seed(seed)).choose(effects(profile));
    auto cov = coverage(line.text, font, effect, r);
    auto im = capture(cov, profile, effect, r);
    int threshold =
        effect == "fine" || effect == "faded" || effect == "showthrough" ? 175
                                                                         : 128;
    auto box = cv::boundingRect(grayscale(im) < threshold);
    if (box.empty())
        throw runtime_error("linha vazia");
    if (!box.x || !box.y || box.br().x == im.cols || box.br().y == im.rows)
        throw runtime_error("tinta na borda");
    int pad = effect == "stepped"   ? 8
              : profile == "binary" ? r.integer(1, 3)
                                    : 4;
    if (box.height + 2 * pad < 12)
        pad += 6;
    box =
        cv::Rect(box.x - 5, box.y - pad, box.width + 10, box.height + 2 * pad) &
        cv::Rect(0, 0, im.cols, im.rows);
    if (box.width > 128 * box.height)
        throw runtime_error("largura excede 128 vezes a altura");
    im = im(box).clone();
    Strings extras;
    if (category == "stacked")
        extras = stack_effects(im, mix_seed(seed + 8));
    if (im.channels() == 3 && *o.po_mode == "adaptive")
        im = adaptive_gray(im);
    auto gray = grayscale(im);
    Gray ink = gray < 128;
    double count = cv::countNonZero(ink);
    if (!count)
        throw runtime_error("sem tinta após degradação");

    double stroke = count / max(1, skeleton_length(ink));
    json meta = {
        {"line", line.id},
        {"text", line.text},
        {"category", category},
        {"profile", profile},
        {"font", font},
        {"effect", effect},
        {"extra_noise", extras},
        {"seed", seed},
        {"h", im.rows},
        {"w", im.cols},
        {"mode", im.channels() == 3 ? "RGB" : "L"},
        {"ink_frac", count / im.total()},
        {"stroke_w", stroke},
        {"stroke_at_48_estimate", stroke * 48 / im.rows},
        {"gray_frac", cv::countNonZero((gray > 40) & (gray < 215)) / count}};
    return {im, std::move(meta)};
}
