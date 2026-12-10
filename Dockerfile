# ReFusion (IROS 2019, PRBonn) - OSRR replication image.
# CUDA 11.1 (supports sm_86 / RTX 30xx) + Ubuntu 20.04 (Eigen 3.3.7, OpenCV 4.2) + catkin (cmake only).
# Upstream CMakeLists builds with -arch=sm_50; the compute_50 PTX is JIT-compiled on newer GPUs.
#
# Build:
#   docker build --progress=plain -t osrr/prbonn__refusion:demo .
# Run the GPU demo (downloads rgbd_bonn_balloon2, 267 MB, into the /data mount if missing):
#   docker run --rm --gpus all --name osrr_refusion -v <data>:/data -v <out>:/out \
#       osrr/prbonn__refusion:demo [SEQ_NAME|/data/<seq>] [MAX_FRAMES]
# Upstream example (needs X display for cv::imshow): /opt/refusion/bin/refusion_example <seq_dir>
FROM nvidia/cuda:11.1.1-devel-ubuntu20.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git curl unzip ca-certificates \
      libeigen3-dev libopencv-dev catkin python3 python3-numpy \
    && rm -rf /var/lib/apt/lists/*
COPY . /opt/refusion
WORKDIR /opt/refusion
# Plain cmake build of the upstream CMakeLists (catkin only provides catkin_package()).
RUN mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release \
      -DCUDA_PROPAGATE_HOST_FLAGS=OFF \
      -DCMAKE_CXX_FLAGS="-include /opt/refusion/docker/opencv4_compat.h" \
    && make -j3 \
    && g++ -O3 -std=c++11 -include /opt/refusion/docker/opencv4_compat.h \
         -I/opt/refusion/src -I/usr/include/eigen3 -I/usr/include/opencv4 -I/usr/local/cuda/include \
         /opt/refusion/docker/headless_example.cpp /opt/refusion/src/example/fr_parser.cpp \
         -o /opt/refusion/bin/refusion_headless \
         -L/opt/refusion/build/devel/lib \
         -lrefusion -leigen_wrapper -Wl,-rpath,/opt/refusion/build/devel/lib \
         -L/usr/local/cuda/lib64 -lcudart -lopencv_imgcodecs -lopencv_imgproc -lopencv_core \
    && ls -l /opt/refusion/bin
ENTRYPOINT ["/opt/refusion/docker/run_demo.sh"]
