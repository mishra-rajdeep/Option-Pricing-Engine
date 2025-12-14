NVCC=nvcc
NVCCFLAGS=-O3 -m64 -gencode arch=compute_89,code=sm_89

CPPFLAGS=-O3

SRCS = $(wildcard *.cu)
PROGS = $(patsubst %.cu,%,$(SRCS))

%: %.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<
%: %.cpp
	g++ $(CPPFLAGS) -o $@ $<

clean: 
	rm $(PROGS)