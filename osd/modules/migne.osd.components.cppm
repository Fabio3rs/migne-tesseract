// Componentes conexos da imagem capturada, rotulados pelos clusters cobertos.
module;
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
export module migne.osd.components;

import std;

namespace migne::osd {

export struct Component {
    cv::Rect box;
    std::string label;
};

// Os mesmos filtros de os_detect(). Um componente recusado lá nunca é visto
// pelo classificador, portanto treiná-lo só gastaria classes.
export constexpr double max_ratio = 2.0;
export constexpr int min_height = 10;

export bool visible_to_osd(cv::Rect box) {
    const double ratio = double(box.height) / box.width;
    return std::max(ratio, 1 / ratio) <= max_ratio && box.height >= min_height;
}

export cv::Mat1b binarize(const cv::Mat1b &gray) {
    cv::Mat1b ink;
    cv::threshold(gray, ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    return ink;
}

export std::vector<Component> components(const cv::Mat1b &ink, const cv::Mat1i &ids,
                                         const std::vector<std::string> &clusters,
                                         const std::vector<int> &areas) {
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(ink, labels, stats, centers, 8, CV_32S);
    std::vector<Component> result;
    for (int c = 1; c < count; ++c) {
        const cv::Rect box(stats.at<int>(c, cv::CC_STAT_LEFT), stats.at<int>(c, cv::CC_STAT_TOP),
                           stats.at<int>(c, cv::CC_STAT_WIDTH),
                           stats.at<int>(c, cv::CC_STAT_HEIGHT));
        if (!visible_to_osd(box)) {
            continue;
        }
        // Votos em 2x sobre o mapa original. A captura desloca poucos pixels.
        std::map<int, int> votes;
        for (int y = box.y; y < box.br().y; ++y) {
            for (int x = box.x; x < box.br().x; ++x) {
                if (labels.at<int>(y, x) != c) {
                    continue;
                }
                for (int k = 0; k < 4; ++k) {
                    const int row = std::min(2 * y + k / 2, ids.rows - 1);
                    const int col = std::min(2 * x + k % 2, ids.cols - 1);
                    if (const int id = ids(row, col)) {
                        ++votes[id];
                    }
                }
            }
        }
        // Só entram clusters cuja maior parte da tinta está neste componente.
        // Pontos soltos e fragmentos ficam sem rótulo.
        std::string label;
        for (const auto &[id, pixels] : votes) {
            if (pixels * 2 >= areas[id - 1]) {
                label += clusters[id - 1];
            }
        }
        result.push_back({box, std::move(label)});
    }
    return result;
}
} // namespace migne::osd
