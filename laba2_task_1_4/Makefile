CC = gcc
CFLAGS = -O2 -std=c11 -Wall -Wextra -fopenmp
LDLIBS = -lm

all: pi_openmp option_openmp

pi_openmp: pi_openmp.c
	$(CC) $(CFLAGS) $< $(LDLIBS) -o $@

option_openmp: option_openmp.c
	$(CC) $(CFLAGS) $< $(LDLIBS) -o $@

check: all
	./pi_openmp 100000 1
	./pi_openmp 100000 4
	./option_openmp 100000 1 mcg59
	./option_openmp 100000 4 sobol

clean:
	rm -f pi_openmp option_openmp

.PHONY: all check clean
