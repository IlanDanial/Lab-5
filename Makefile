# Lab 5. On HiPerGator: module load cuda gcc, then make.
# Precision: the GPU kernels are FP32, the CPU reference is FP64. No fast-math unless EXTRA adds it.
NVCC    ?= nvcc
ARCH    ?= sm_89
NVFLAGS  = -O3 -std=c++17 -arch=$(ARCH) -Iinclude
EXTRA   ?=
OUT     ?= asteroid

SRC     = src/main.cu src/load.cpp src/ref_cpu.cpp
HEADERS = include/params.h include/hapke.h include/problem.h

all: $(OUT)

$(OUT): $(SRC) $(HEADERS)
	$(NVCC) $(NVFLAGS) $(EXTRA) $(SRC) -o $@

clean:
	rm -f asteroid asteroid_*
