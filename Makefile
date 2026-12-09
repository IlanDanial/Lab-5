# Lab 5. `make ref` needs only g++. The GPU targets (added later) need nvcc.
CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Iinclude

REF_SRC = src/main_ref.cpp src/gen.cpp src/ref_cpu.cpp
HEADERS = include/params.h include/hapke.h include/problem.h

all: ref

ref: $(REF_SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(REF_SRC) -o $@

clean:
	rm -f ref
