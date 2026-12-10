# Lab 5. On HiPerGator: module load cuda gcc, then make.
# No fast-math unless EXTRA adds it.
NVCC    ?= nvcc
ARCH    ?= sm_89
NVFLAGS  = -O3 -std=c++17 -arch=$(ARCH) -Iinclude
EXTRA   ?=
OUT     ?= asteroid
MPICXX  ?= mpicxx

SRC     = src/main.cu src/catmip.cu src/load.cpp src/ref_cpu.cpp src/ref_catmip.cpp
HEADERS = include/params.h include/hapke.h include/problem.h include/catmip.h include/catmip_host.h include/gpu_util.h

all: $(OUT)

$(OUT): $(SRC) $(HEADERS)
	$(NVCC) $(NVFLAGS) $(EXTRA) $(SRC) -o $@

# X GPUs, one MPI rank each: module load openmpi, then mpirun -np X ./asteroid_mpi ... --cversion 4
mpi: asteroid_mpi

asteroid_mpi: $(SRC) $(HEADERS)
	$(NVCC) $(NVFLAGS) $(EXTRA) -DUSE_MPI -ccbin $(MPICXX) $(SRC) -o $@

clean:
	rm -f asteroid asteroid_*
