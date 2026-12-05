
NVCC = nvcc
TARGET = batch_processor
SOURCE = src/gaussian_blur.cu

NVCC_FLAGS = -std=c++17

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) $(NVCC_FLAGS) $(SOURCE) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: all run clean
