#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "hhts/hhts.h"

namespace py = pybind11;

static void check_frame(const py::array& arr) {
    if (arr.ndim() != 3) throw std::runtime_error("frame must be HxWx3");
    if (arr.shape(2) != 3) throw std::runtime_error("frame last dim must be 3");
    if (!py::isinstance<py::array_t<uint8_t>>(arr))
        throw std::runtime_error("frame dtype must be uint8");
    if (!(arr.flags() & py::array::c_style))
        throw std::runtime_error("frame must be C-contiguous (use np.ascontiguousarray)");
}

static std::vector<int> parse_superpixel_list(const py::handle& obj) {
    std::vector<int> out;

    if (!py::isinstance<py::sequence>(obj) || py::isinstance<py::str>(obj)) {
        throw std::runtime_error("superpixels must be an int or a sequence of ints");
    }

    py::sequence seq = py::reinterpret_borrow<py::sequence>(obj);
    for (auto item : seq) {
        int v = py::cast<int>(item);
        // Allow -1 (auto-termination) and positive target counts
        if (v == -1 || v > 0) out.push_back(v);
    }
    if (out.empty()) throw std::runtime_error("superpixels list contains no valid (-1 or >0) values");
    return out;
}

py::object compute_with_params_any(
    py::array frame_bgr_u8,
    py::object superpixels_any,  // int or sequence of ints
    double splitThreshold,
    int histogramBins,
    int minSegmentSize,
    int colorChannels,
    bool applyBlur,
    int numThreads
) {
    check_frame(frame_bgr_u8);

    const int H = static_cast<int>(frame_bgr_u8.shape(0));
    const int W = static_cast<int>(frame_bgr_u8.shape(1));

    auto in = frame_bgr_u8.request();
    const uint8_t* in_ptr = static_cast<const uint8_t*>(in.ptr);
    const int stride_bytes = static_cast<int>(in.strides[0]);

    cv::Mat img(H, W, CV_8UC3, const_cast<uint8_t*>(in_ptr), stride_bytes);

    // Single superpixel target count -> return 2D array (H, W)
    if (py::isinstance<py::int_>(superpixels_any)) {
        int superpixels = py::cast<int>(superpixels_any);

        py::array_t<int32_t> out({H, W});
        auto out_buf = out.request();
        int32_t* out_ptr = static_cast<int32_t*>(out_buf.ptr);
        cv::Mat labels(H, W, CV_32S, out_ptr);

        py::gil_scoped_release release;
        HHTS::hhts(
            img,
            labels,
            superpixels,
            splitThreshold,
            histogramBins,
            minSegmentSize,
            colorChannels,
            applyBlur,
            cv::noArray(),
            numThreads
        );
        return out;
    }

    // Multiple hierarchy levels -> return 3D array (L, H, W)
    std::vector<int> superpixels = parse_superpixel_list(superpixels_any);
    const int L = static_cast<int>(superpixels.size());

    py::array_t<int32_t> out({L, H, W});
    auto out_buf = out.request();
    int32_t* out_ptr = static_cast<int32_t*>(out_buf.ptr);

    std::vector<cv::Mat> labels_vec;
    labels_vec.reserve(L);
    for (int i = 0; i < L; ++i) {
        int32_t* level_ptr = out_ptr + static_cast<int64_t>(i) * static_cast<int64_t>(H) * static_cast<int64_t>(W);
        labels_vec.emplace_back(H, W, CV_32S, level_ptr);
    }

    py::gil_scoped_release release;
    HHTS::hhts(
        img,
        labels_vec,
        superpixels,
        splitThreshold,
        histogramBins,
        minSegmentSize,
        colorChannels,
        applyBlur,
        cv::noArray(),
        numThreads
    );

    return out;
}

PYBIND11_MODULE(_hhts_py, m) {
    m.doc() = "HHTS (CVPR 2024) accelerated superpixel bindings: BGR uint8 (H, W, 3) -> int32 labels (H, W)";

    m.attr("RGB") = static_cast<int>(HHTS::ColorChannel::RGB);
    m.attr("HSV") = static_cast<int>(HHTS::ColorChannel::HSV);
    m.attr("LAB") = static_cast<int>(HHTS::ColorChannel::LAB);

    m.def(
        "compute_with_params",
        &compute_with_params_any,
        py::arg("frame_bgr_u8"),
        py::arg("superpixels") = 500,
        py::arg("splitThreshold") = 0.0,
        py::arg("histogramBins") = 32,
        py::arg("minSegmentSize") = 64,
        py::arg("colorChannels") = static_cast<int>(
            HHTS::ColorChannel::RGB | HHTS::ColorChannel::HSV | HHTS::ColorChannel::LAB
        ),
        py::arg("applyBlur") = false,
        py::arg("numThreads") = 0
    );

    m.def(
        "compute",
        [](py::array frame_bgr_u8) {
            return compute_with_params_any(
                frame_bgr_u8,
                py::int_(500),
                0.0,
                32,
                64,
                static_cast<int>(
                    HHTS::ColorChannel::RGB | HHTS::ColorChannel::HSV | HHTS::ColorChannel::LAB
                ),
                false,
                0
            );
        },
        py::arg("frame_bgr_u8")
    );
}
