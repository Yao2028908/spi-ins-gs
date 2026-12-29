# instantgs-native Makefile — torch-free C++/CUDA 3DGS trainer (v0.2)
CXX       ?= g++
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXXFLAGS  ?= -O2 -std=c++17 -Wall -Wextra -Isrc
CUDA_ARCH ?= sm_89
# Release kernels: Ampere (sm_80/sm_86) + Ada (sm_89) SASS, plus compute_89 PTX so
# newer GPUs (sm_90, sm_100, sm_120 ...) JIT-compile at load time.
# GPU coverage: sm_80 (A100) / sm_86 (RTX 30) / sm_89 (RTX 40) / sm_90 (H100) /
# sm_100 (B100/B200/GB200 datacenter Blackwell) / sm_120 (RTX 50); plus compute_100 and
# compute_120 PTX so newer chips (sm_103/sm_121+, future Blackwell/Rubin) JIT at load time.
CUDA_GENCODE ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
                -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 \
                -gencode arch=compute_100,code=sm_100 -gencode arch=compute_120,code=sm_120 \
                -gencode arch=compute_100,code=compute_100 -gencode arch=compute_120,code=compute_120
# rpath: look next to the binary first (the studio bundle ships libcudart.so.12 there),
# then the usual CUDA install locations.
CUDA_LDFLAGS = -L$(CUDA_HOME)/lib64 -lcudart -Xlinker -rpath -Xlinker '$$ORIGIN' \
               -Xlinker -rpath -Xlinker /usr/local/cuda/lib64 -Xlinker -rpath -Xlinker $(CUDA_HOME)/lib64

CORE_SRC := src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp src/densify.cpp src/colmap_io.cpp src/image_io.cpp \
            src/ply_io.cpp src/train_core.cpp src/upstream.cpp src/structure.cpp src/structure_densify.cpp
TEST_SRC := src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp src/densify.cpp src/train_core.cpp src/image_io.cpp \
            src/upstream.cpp src/structure.cpp src/structure_densify.cpp
CUDA_OBJ  = $(patsubst src/%.cpp,bin/%_cuda.o,$(CORE_SRC)) bin/main_cuda.o
HDRS      := $(wildcard src/*.h) $(wildcard src/*.cuh)   # every .cuh: new kernels must retrigger builds

.PHONY: all check cpu cuda bench_ops windows-cross sh_check gradcheck_loss gradcheck_loss_up upstream_check structure_check structure_gpu_check gradcheck smoke densify threads kernel_sim tile_check tile_kernel_sim ply_check bench clean

all: cuda

cpu: bin/igs-native

bin:
	mkdir -p bin

bin/igs-native: $(CORE_SRC) src/main.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ src/main.cpp $(CORE_SRC)

# ---- tests ----
bin/sh_check: tests/sh_check.cpp src/sh.h | bin
	$(CXX) $(CXXFLAGS) -o $@ tests/sh_check.cpp

bin/gradcheck_loss: tests/gradcheck_loss.cpp src/loss.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -o $@ tests/gradcheck_loss.cpp src/loss.cpp

bin/gradcheck: tests/gradcheck.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/gradcheck.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp

bin/smoke_train: tests/smoke_train.cpp $(TEST_SRC) $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/smoke_train.cpp $(TEST_SRC)

bin/densify_check: tests/densify_check.cpp $(TEST_SRC) $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/densify_check.cpp $(TEST_SRC)

bin/threads_equiv: tests/threads_equiv.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/threads_equiv.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp

bin/cuda_kernel_sim: tests/cuda_kernel_sim.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp src/raster_kernel.cuh $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/cuda_kernel_sim.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp

bin/bench: tests/bench.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/bench.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp

bin/tile_check: tests/tile_check.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/tile_check.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp

bin/tile_kernel_sim: tests/tile_kernel_sim.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/tile_kernel_sim.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp

bin/ply_check: tests/ply_check.cpp src/ply_io.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -o $@ tests/ply_check.cpp src/ply_io.cpp

bin/gradcheck_loss_up: tests/gradcheck_loss_up.cpp src/loss.cpp $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -o $@ tests/gradcheck_loss_up.cpp src/loss.cpp

bin/upstream_check: tests/upstream_check.cpp $(TEST_SRC) $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/upstream_check.cpp $(TEST_SRC)

bin/structure_check: tests/structure_check.cpp $(TEST_SRC) $(HDRS) | bin
	$(CXX) $(CXXFLAGS) -pthread -o $@ tests/structure_check.cpp $(TEST_SRC)

sh_check: bin/sh_check
	./bin/sh_check

gradcheck_loss: bin/gradcheck_loss
	./bin/gradcheck_loss

gradcheck: bin/gradcheck
	./bin/gradcheck

smoke: bin/smoke_train
	./bin/smoke_train

densify: bin/densify_check
	./bin/densify_check

threads: bin/threads_equiv
	./bin/threads_equiv

kernel_sim: bin/cuda_kernel_sim
	./bin/cuda_kernel_sim

bench: bin/bench
	./bin/bench 0 320 240 5000

tile_check: bin/tile_check
	./bin/tile_check

tile_kernel_sim: bin/tile_kernel_sim
	./bin/tile_kernel_sim

ply_check: bin/ply_check
	./bin/ply_check

gradcheck_loss_up: bin/gradcheck_loss_up
	./bin/gradcheck_loss_up

upstream_check: bin/upstream_check
	./bin/upstream_check

structure_check: bin/structure_check
	./bin/structure_check

structure_gpu_check: bin/structure_gpu_check
	./bin/structure_gpu_check

bin/structure_gpu_check: tests/structure_gpu_check.cu src/structure.cpp src/structure_cuda.cu src/structure.h | bin
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc,-pthread -c tests/structure_gpu_check.cu -o bin/structure_gpu_check.o
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc,-pthread -c src/structure_cuda.cu -o bin/structure_cuda_test.o
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Isrc -DIGS_WITH_CUDA -c src/structure.cpp -o bin/structure_gpu_cpu.o
	$(NVCC) -O2 $(CUDA_GENCODE) -cudart shared -Xcompiler -pthread -o $@ bin/structure_gpu_check.o bin/structure_cuda_test.o bin/structure_gpu_cpu.o -L$(CUDA_HOME)/lib64 -lcudart

check: sh_check gradcheck_loss gradcheck_loss_up upstream_check structure_check gradcheck smoke densify threads kernel_sim tile_check tile_kernel_sim ply_check

# ---- CUDA build: raster_cuda.cu via nvcc, everything else with -DIGS_WITH_CUDA ----
bin/igs-native-cuda: $(CORE_SRC) src/main.cpp $(HDRS) src/raster_cuda.cu src/structure_cuda.cu src/train_cuda.cu src/loss_cuda.cu src/freq_cuda.cu src/event_cuda.cu | bin
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc -c src/raster_cuda.cu -o bin/raster_cuda.o
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc -c src/loss_cuda.cu -o bin/loss_cuda_kernel.o
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc -c src/structure_cuda.cu -o bin/structure_cuda_kernel.o
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc -c src/freq_cuda.cu -o bin/freq_cuda_kernel.o
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc -c src/event_cuda.cu -o bin/event_cuda_kernel.o
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc -c src/train_cuda.cu -o bin/train_cuda.o
	@for f in $(CORE_SRC) src/main.cpp; do \
		$(CXX) $(CXXFLAGS) -pthread -DIGS_WITH_CUDA -ffunction-sections -fdata-sections \
			-c $$f -o bin/$$(basename $$f .cpp)_cuda.o || exit 1; \
	done
	$(NVCC) -O2 $(CUDA_GENCODE) -cudart shared -Xcompiler -pthread -Xlinker --gc-sections -o $@ \
		bin/raster_cuda.o bin/structure_cuda_kernel.o bin/train_cuda.o bin/loss_cuda_kernel.o \
		bin/freq_cuda_kernel.o bin/event_cuda_kernel.o $(CUDA_OBJ) $(CUDA_LDFLAGS)

# ---- per-operator CUDA benchmark (tools/bench_ops.cpp) ----
bin/bwd_ab: tools/bwd_ab.cu $(HDRS) | bin
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Isrc -o $@ tools/bwd_ab.cu $(CUDA_LDFLAGS)

bin/loss_check: tools/loss_check.cpp src/loss_cuda.cu $(HDRS) | bin
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Isrc -o $@ tools/loss_check.cpp src/loss_cuda.cu $(CUDA_LDFLAGS)

bin/bench_ops: tools/bench_ops.cpp src/train_cuda.cu src/raster_cuda.cu src/structure_cuda.cu src/loss_cuda.cu $(CORE_SRC) $(HDRS) | bin
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc -c src/train_cuda.cu -o bin/bench_train_cuda.o
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc -c tools/bench_ops.cpp -o bin/bench_ops.o
	$(NVCC) -O2 -std=c++17 $(CUDA_GENCODE) -DIGS_WITH_CUDA -Xcompiler -Wall,-Wextra,-Isrc -c src/loss_cuda.cu -o bin/bench_loss_cuda.o
	@for f in $(CORE_SRC); do \
		$(CXX) $(CXXFLAGS) -pthread -DIGS_WITH_CUDA -c $$f -o bin/bench_$$(basename $$f .cpp).o || exit 1; \
	done
	$(NVCC) -O2 $(CUDA_GENCODE) -cudart shared -Xcompiler -pthread -o $@ bin/bench_ops.o bin/bench_train_cuda.o bin/bench_loss_cuda.o bin/raster_cuda.o bin/structure_cuda_kernel.o \
		bin/bench_raster_cpu.o bin/bench_loss.o bin/bench_pipeline.o bin/bench_densify.o bin/bench_colmap_io.o \
		bin/bench_image_io.o bin/bench_ply_io.o bin/bench_train_core.o bin/bench_upstream.o bin/bench_structure.o \
		bin/bench_structure_densify.o $(CUDA_LDFLAGS)

bench_ops: bin/bench_ops
	./bin/bench_ops

cuda: bin/igs-native-cuda

# ---- Windows x64 cross build (CPU backend, fully static, no CUDA runtime needed) ----
# Needs: g++-mingw-w64-x86-64 (posix threads variant: x86_64-w64-mingw32-g++-posix)
MINGW_CXX ?= x86_64-w64-mingw32-g++-posix
WIN_SRC := src/main.cpp src/raster_cpu.cpp src/loss.cpp src/pipeline.cpp src/densify.cpp src/colmap_io.cpp \
           src/image_io.cpp src/ply_io.cpp src/train_core.cpp src/upstream.cpp src/structure.cpp src/structure_densify.cpp
bin/igs-native.exe: $(WIN_SRC) $(HDRS) src/win_utf8.h | bin
	$(MINGW_CXX) -O2 -std=c++17 -Wall -Wextra -Isrc -pthread -static -static-libgcc -static-libstdc++ -o $@ $(WIN_SRC) -lshell32

windows-cross: bin/igs-native.exe

clean:
	rm -rf bin