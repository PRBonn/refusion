// Headless variant of src/example/example.cpp (OSRR replication, not upstream).
// Same TSDF/tracker/sensor options as the upstream example; no cv::imshow.
// Usage: refusion_headless <dataset_path> [max_frames] [out_dir]
// Writes <out_dir>/result.txt (TUM pose format), mesh.obj, virtual_rgb_last.png
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include "example/fr_parser.h"
#include "tracker/tracker.h"

int main(int argc, char const *argv[]) {
  if (argc < 2) {
    std::cerr << "Usage: refusion_headless <dataset_path> [max_frames] [out_dir]" << std::endl;
    return -1;
  }
  int max_frames = argc > 2 ? std::atoi(argv[2]) : -1;
  std::string out_dir = argc > 3 ? argv[3] : argv[1];

  refusion::tsdfvh::TsdfVolumeOptions tsdf_options;
  tsdf_options.voxel_size = 0.01;
  tsdf_options.num_buckets = 50000;
  tsdf_options.bucket_size = 10;
  tsdf_options.num_blocks = 500000;
  tsdf_options.block_size = 8;
  tsdf_options.max_sdf_weight = 64;
  tsdf_options.truncation_distance = 0.1;
  tsdf_options.max_sensor_depth = 5;
  tsdf_options.min_sensor_depth = 0.1;

  refusion::TrackerOptions tracker_options;
  tracker_options.max_iterations_per_level[0] = 6;
  tracker_options.max_iterations_per_level[1] = 3;
  tracker_options.max_iterations_per_level[2] = 2;
  tracker_options.downsample[0] = 4;
  tracker_options.downsample[1] = 2;
  tracker_options.downsample[2] = 1;
  tracker_options.min_increment = 0.0001;
  tracker_options.regularization = 0.002;
  tracker_options.huber_constant = 0.02;

  refusion::RgbdSensor sensor;
  sensor.cx = 319.5f;
  sensor.cy = 239.5f;
  sensor.fx = 525.0;
  sensor.fy = 525.0;
  sensor.rows = 480;
  sensor.cols = 640;
  sensor.depth_factor = 5000;

  refusion::Tracker tracker(tsdf_options, tracker_options, sensor);

  std::string filebase(argv[1]);
  filebase += '/';
  std::ofstream result(out_dir + "/result.txt");

  FrParser parser(0, max_frames, 1);
  if (!parser.OpenFile(filebase)) {
    std::cerr << "Error while opening file associated.txt" << std::endl;
    return -1;
  }
  int n = 0;
  auto t0 = std::chrono::steady_clock::now();
  while (parser.ReadNext()) {
    tracker.AddScan(parser.GetRgb(), parser.GetDepth());
    Eigen::Matrix4d pose = tracker.GetCurrentPose();
    Eigen::Quaterniond rotation(pose.block<3, 3>(0, 0));
    result << std::fixed << std::setprecision(6) << parser.GetTimestampDepth()
           << " " << pose.block<3, 1>(0, 3).transpose() << " "
           << rotation.vec().transpose() << " " << rotation.w() << std::endl;
    n++;
    if (n % 50 == 0)
      std::cout << "[refusion] frame " << parser.GetIndex() << " t = "
                << pose.block<3, 1>(0, 3).transpose() << std::endl;
  }
  auto t1 = std::chrono::steady_clock::now();
  result.close();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  std::cout << "[refusion] frames=" << n << " time=" << sec << " s ("
            << (n > 0 ? 1000.0 * sec / n : 0) << " ms/frame incl. image loading)"
            << std::endl;

  cv::Mat virtual_rgb = tracker.GenerateRgb(640, 480);
  cv::imwrite(out_dir + "/virtual_rgb_last.png", virtual_rgb);

  std::cout << "[refusion] Creating mesh..." << std::endl;
  float3 low_limits = make_float3(-3, -3, 0);
  float3 high_limits = make_float3(3, 3, 4);
  refusion::tsdfvh::Mesh *mesh;
  cudaMallocManaged(&mesh, sizeof(refusion::tsdfvh::Mesh));
  *mesh = tracker.ExtractMesh(low_limits, high_limits);
  mesh->SaveToFile(out_dir + "/mesh.obj");
  std::cout << "[refusion] mesh written to " << out_dir << "/mesh.obj" << std::endl;
  return 0;
}
