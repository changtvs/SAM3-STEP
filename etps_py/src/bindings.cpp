#include <cstring>
#include <stdexcept>

#include <opencv2/opencv.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "segengine.h"

namespace py = pybind11;

static cv::Mat numpy_u8_to_mat_bgr_clone(const py::array_t<uint8_t>& arr) {
    py::buffer_info b = arr.request();
    if (b.ndim != 3 || b.shape[2] != 3) {
        throw std::runtime_error("Expected uint8 BGR image with shape (H, W, 3)");
    }
    const int H = static_cast<int>(b.shape[0]);
    const int W = static_cast<int>(b.shape[1]);

    // Input array is expected in BGR channel order.
    cv::Mat m(H, W, CV_8UC3, b.ptr);
    return m.clone();
}

py::array_t<uint16_t> superpixels(const py::array_t<uint8_t>& image_bgr_u8,
                                  int target_superpixels) {
    if (target_superpixels <= 0) {
        throw std::runtime_error("target_superpixels must be > 0");
    }

    cv::Mat img = numpy_u8_to_mat_bgr_clone(image_bgr_u8);

    SPSegmentationParameters p;
    p.superpixelNum = target_superpixels;

    SPSegmentationEngine engine(p, img);
    engine.ProcessImage();

    cv::Mat seg = engine.GetSegmentation();
    if (seg.empty()) {
        throw std::runtime_error("ETPS returned an empty segmentation");
    }
    if (seg.type() != CV_16U) {
        cv::Mat tmp;
        seg.convertTo(tmp, CV_16U);
        seg = tmp;
    }

    py::array_t<uint16_t> out({seg.rows, seg.cols});
    py::buffer_info out_b = out.request();
    auto* out_ptr = static_cast<uint16_t*>(out_b.ptr);

    for (int y = 0; y < seg.rows; ++y) {
        const uint16_t* row = seg.ptr<uint16_t>(y);
        std::memcpy(
            out_ptr + static_cast<size_t>(y) * static_cast<size_t>(seg.cols),
            row,
            static_cast<size_t>(seg.cols) * sizeof(uint16_t)
        );
    }

    return out;
}

PYBIND11_MODULE(_etps, m) {
    m.doc() = "ETPS (CVPR 2015) superpixel Python bindings";
    m.def("superpixels", &superpixels,
          py::arg("image_bgr_u8"),
          py::arg("target_superpixels"),
          "Compute ETPS superpixels from a BGR uint8 image. Returns a uint16 label map (H, W).");
}
