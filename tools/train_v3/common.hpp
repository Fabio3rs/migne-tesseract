#pragma once
namespace fs = std::filesystem;
using namespace std;
using json = nlohmann::json;
using Strings = vector<string>;
using Float = cv::Mat1f;
using Gray = cv::Mat1b;
using Clock = chrono::steady_clock;
namespace po = pdfocr::ocr::noise;
const fs::path root = getenv("TESSTRAIN_ROOT") ? getenv("TESSTRAIN_ROOT") : ".";
const auto tess = root / "tesseract";
