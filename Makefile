CXX ?= g++
NVCC ?= nvcc
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -pedantic

.PHONY: all cpu cuda test-cpu clean

all: cpu

cpu: fit

fit: fit.cu
	$(CXX) -x c++ $(CXXFLAGS) $< -o $@

cuda: fit_gpu

fit_gpu: fit.cu
	$(NVCC) -std=c++17 -O2 $< -o $@

test-cpu: fit
	./fit
	python3 preview.py

clean:
	rm -f fit fit_gpu checked columns.csv materials.raw
