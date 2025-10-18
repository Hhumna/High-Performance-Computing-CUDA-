# Makefile for CUDA program

# Compiler
NVCC = nvcc

# Flags (adjust arch if needed)
ARCH = -arch=sm_86

# Target executable
TARGET = a.out

# Source file
SRC = i230580.cu

# Default rule
all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(ARCH) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
