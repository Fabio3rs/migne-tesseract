#pragma once
#include "render.hpp"
constexpr int margin = 32, gap = 16;
struct Page {
    int w = 0, h = 0;
    vector<size_t> rows;
};
vector<Page> plan_pages(vector<Raster> &rasters) {
    vector<Page> pages;
    for (int channels : {1, 3}) {
        Page page;
        auto flush = [&] {
            if (!page.rows.empty()) {
                pages.push_back(std::move(page));
                page = Page{};
            }
        };
        for (size_t i = 0; i < rasters.size(); ++i) {
            auto &[im, meta] = rasters[i];
            if (im.channels() != channels)
                continue;
            bool dedicated =
                im.cols + 2 * margin > 3600 || im.rows + 2 * margin > 4096;
            if (dedicated || page.h + gap + im.rows > 4096)
                flush();
            int y = page.rows.empty() ? margin : page.h - margin + gap;
            meta["page"] = pages.size();
            meta["x"] = margin;
            meta["y"] = y;
            page.w = max(page.w, im.cols + 2 * margin);
            page.h = y + im.rows + margin;
            page.rows.push_back(i);
            if (dedicated)
                flush();
        }
        flush();
    }
    return pages;
}
void write_box(ostream &out, UBreakIterator *iter, const string &text, int page,
               int y, int w, int h, int height) {
    // GetRectImage expande quatro pixels ao redor do BOX.
    constexpr int pad = 4;
    if (w <= 2 * pad || h <= 2 * pad)
        throw runtime_error("raster pequeno demais para o BOX");
    auto suffix =
        format(" {} {} {} {} {}\n", margin + pad, height - y - h + pad,
               margin + w - pad, height - y - pad, page);
    UErrorCode status = U_ZERO_ERROR;
    Handle<UText, utext_close> input(
        utext_openUTF8(nullptr, text.data(), text.size(), &status),
        utext_close);
    ubrk_setUText(iter, input.get(), &status);
    if (status > U_ZERO_ERROR)
        throw runtime_error("falha segmentando grafemas");
    for (int begin = ubrk_first(iter), end = ubrk_next(iter); end != UBRK_DONE;
         begin = end, end = ubrk_next(iter))
        out << string_view(text).substr(begin, end - begin) << suffix;
    out << '\t' << suffix;
}
void write_tiff(TIFF *file, const cv::Mat &image) {
    auto set = [&](auto tag, auto value) {
        if (!TIFFSetField(file, tag, value))
            throw runtime_error("falha em campo TIFF");
    };
    set(TIFFTAG_IMAGEWIDTH, image.cols);
    set(TIFFTAG_IMAGELENGTH, image.rows);
    set(TIFFTAG_SAMPLESPERPIXEL, image.channels());
    set(TIFFTAG_BITSPERSAMPLE, 8);
    set(TIFFTAG_PHOTOMETRIC,
        image.channels() == 1 ? PHOTOMETRIC_MINISBLACK : PHOTOMETRIC_RGB);
    set(TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    set(TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
    set(TIFFTAG_ZIPQUALITY, 1);
    set(TIFFTAG_ROWSPERSTRIP, 64);
    set(TIFFTAG_RESOLUTIONUNIT, RESUNIT_INCH);
    set(TIFFTAG_XRESOLUTION, 300.);
    set(TIFFTAG_YRESOLUTION, 300.);
    for (int y = 0; y < image.rows; y++)
        if (TIFFWriteScanline(file, const_cast<uchar *>(image.ptr(y)), y, 0) <
            0)
            throw runtime_error("falha gravando TIFF");
    if (!TIFFWriteDirectory(file))
        throw runtime_error("falha finalizando página");
}
void write_pages(const string &base, const vector<Page> &pages,
                 vector<Raster> &rasters) {
    Handle<TIFF, TIFFClose> file(TIFFOpen((base + ".tif").c_str(), "w"),
                                 TIFFClose);
    if (!file)
        throw runtime_error("falha abrindo TIFF");
    ofstream box(base + ".box");
    box.exceptions(ios::badbit | ios::failbit);
    UErrorCode status = U_ZERO_ERROR;
    Handle<UBreakIterator, ubrk_close> iter(
        ubrk_open(UBRK_CHARACTER, "root", nullptr, 0, &status), ubrk_close);
    if (status > U_ZERO_ERROR)
        throw runtime_error("falha iniciando ICU");
    for (const Page &page : pages) {
        cv::Mat canvas(page.h, page.w, rasters[page.rows.front()].pixels.type(),
                       cv::Scalar::all(255));
        for (auto index : page.rows) {
            auto &[im, m] = rasters[index];
            int y = m.at("y").get<int>();
            auto roi = canvas(cv::Rect(margin, y, im.cols, im.rows));
            if (im.channels() == 1)
                im.copyTo(roi);
            else
                cv::cvtColor(im, roi, cv::COLOR_BGR2RGB);
            write_box(box, iter.get(), m.at("text").get_ref<const string &>(),
                      m.at("page").get<int>(), y, im.cols, im.rows, page.h);
            im.release();
        }
        write_tiff(file.get(), canvas);
    }
    box.close();
}
