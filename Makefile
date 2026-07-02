# SpMV optimization study — build with GCC (O3 / Ofast), OpenMP and AVX2/FMA.
CC      ?= gcc
STD      = -std=c11
WARN     = -Wall -Wextra
ARCH     = -mavx2 -mfma
OMP      = -fopenmp
INCLUDE  = -Iinclude
OPT     ?= -O3

CFLAGS   = $(STD) $(WARN) $(OPT) $(ARCH) $(OMP) $(INCLUDE)
LDFLAGS  = $(OMP) -lm

SRC      = src/matrix.c src/spmv.c src/benchmark.c src/main.c
OBJ      = $(SRC:.c=.o)
BIN      = spmv

.PHONY: all ofast clean run
all: $(BIN)

$(BIN): $(OBJ)
	$(CC) $(OBJ) -o $@ $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# Aggressive floating-point build (adds -ffast-math), as compared in the study.
ofast:
	$(MAKE) clean
	$(MAKE) OPT="-Ofast" all
	mv $(BIN) $(BIN)-ofast

run: all
	./$(BIN)

clean:
	rm -f $(OBJ) $(BIN) $(BIN)-ofast
