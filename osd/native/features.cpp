// Extrai .tr pelo mesmo caminho do OSD em tempo de execução.
// Cada componente passa por Textord::find_components, pelos filtros de os_detect
// e pela normalização de os_detect_blob: altura própria = kBlnXHeight, base na
// linha de base. O fluxo box.train normaliza pela linha e desloca o normproto.
// Uso: osd_features TESSDATA SAIDA.tr FONTE PAGINA.png SELECAO.sel [...]
#include <tesseract/baseapi.h>
#include "blobbox.h"
#include "blread.h"
#include "blobs.h"
#include "normalis.h"
#include "ocrblock.h"
#include "tesseractclass.h"
#include "textord.h"

#include <allheaders.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>

using namespace tesseract;

struct Api : TessBaseAPI {
  Tesseract* engine() { return tesseract_; }
};

int main(int argc, char** argv) {
  if (argc < 6 || argc % 2 != 0) {
    std::cerr << "uso: osd_features TESSDATA SAIDA.tr FONTE PAGINA.png SELECAO.sel [...]\n";
    return 2;
  }
  Api api;
  if (api.Init(argv[1], "osd", OEM_TESSERACT_ONLY) != 0) {
    std::cerr << "OSD de captura indisponível\n";
    return 1;
  }
  const std::string target = argv[2];
  const std::string font = argv[3];
  Tesseract* tess = api.engine();
  size_t wanted = 0;
  size_t learned = 0;
  for (int arg = 4; arg < argc; arg += 2) {
    std::ifstream in(argv[arg + 1]);
    if (!in) {
      continue;  // página sem amostras selecionadas
    }
    std::map<std::tuple<int, int, int, int>, std::string> labels;
    for (std::string row; std::getline(in, row);) {
      std::istringstream fields(row);
      int x, y, w, h;
      std::string label;
      if (fields >> x >> y >> w >> h >> label) {
        labels[{x, y, w, h}] = label;
      }
    }
    wanted += labels.size();
    Pix* raw = pixRead(argv[arg]);
    if (raw == nullptr) {
      std::cerr << "imagem ilegível: " << argv[arg] << '\n';
      return 1;
    }
    Pix* image = pixConvertTo1(raw, 128);
    pixDestroy(&raw);
    const int width = pixGetWidth(image);
    const int height = pixGetHeight(image);
    BLOCK_LIST blocks;
    TO_BLOCK_LIST to_blocks;
    FullPageBlock(width, height, &blocks);
    tess->mutable_textord()->find_components(image, &blocks, &to_blocks);
    TO_BLOCK_IT it(&to_blocks);
    for (it.mark_cycle_pt(); !it.cycled_list(); it.forward()) {
      // A página sintética mistura corpos. Textord separa os extremos em listas
      // próprias, mas todos são amostras válidas.
      TO_BLOCK* block = it.data();
      for (BLOBNBOX_LIST* list :
           {&block->blobs, &block->large_blobs, &block->small_blobs, &block->noise_blobs}) {
        BLOBNBOX_IT blobs(list);
        for (blobs.mark_cycle_pt(); !blobs.cycled_list(); blobs.forward()) {
          C_BLOB* blob = blobs.data()->cblob();
          const TBOX box = blob->bounding_box();
          const auto found =
              labels.find({box.left(), height - box.top(), box.width(), box.height()});
          if (found == labels.end()) {
            continue;
          }
          std::unique_ptr<TBLOB> polygon(TBLOB::PolygonalCopy(tess->poly_allow_detailed_fx, blob));
          const TBOX outline = polygon->bounding_box();
          if (outline.height() <= 0) {
            continue;
          }
          const float scaling = static_cast<float>(kBlnXHeight) / outline.height();
          const float x_origin = (outline.left() + outline.right()) / 2.0f;
          FCOORD rotation(1.0f, 0.0f);
          polygon->Normalize(nullptr, &rotation, nullptr, x_origin, outline.bottom(), scaling,
                             scaling, 0.0f, static_cast<float>(kBlnBaselineOffset), false, nullptr);
          DENORM bl_denorm;
          DENORM cn_denorm;
          INT_FX_RESULT_STRUCT fx_info;
          Classify::SetupBLCNDenorms(*polygon, false, &bl_denorm, &cn_denorm, &fx_info);
          std::ostringstream text;
          text << found->second << ' ' << box.left() << ' ' << box.bottom() << ' ' << box.right()
               << ' ' << box.top() << " 0";
          tess->LearnBlob(font, polygon.get(), cn_denorm, fx_info, text.str().c_str());
          ++learned;
          labels.erase(found);
        }
      }
    }
    pixDestroy(&image);
  }
  // WriteTRFile acrescenta ".tr". Grave ao lado e troque de forma atômica.
  if (learned != 0) {
    const std::string part = target + ".part";
    if (!tess->WriteTRFile(part.c_str()) || std::rename((part + ".tr").c_str(), target.c_str())) {
      std::cerr << "falha gravando " << target << '\n';
      return 1;
    }
  }
  std::cout << font << '\t' << wanted << '\t' << learned << '\n';
  return 0;
}
