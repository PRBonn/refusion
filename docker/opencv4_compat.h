// Force-included when building upstream sources against OpenCV 4 (CV_LOAD_IMAGE_* were removed).
// Values equal cv::IMREAD_COLOR / cv::IMREAD_ANYDEPTH; no include so CMake's compiler checks still pass.
#pragma once
#ifndef CV_LOAD_IMAGE_COLOR
#define CV_LOAD_IMAGE_COLOR 1
#endif
#ifndef CV_LOAD_IMAGE_ANYDEPTH
#define CV_LOAD_IMAGE_ANYDEPTH 2
#endif
