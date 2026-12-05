
# CUDA Batch Image Smoothing Using Gaussian Blur

## Project Overview

This project demonstrates GPU-accelerated batch image smoothing using NVIDIA CUDA.

The application processes multiple RGB images using a custom CUDA kernel that applies a 5×5 Gaussian Blur filter. By distributing pixel-level calculations across GPU threads, the project demonstrates parallel image processing using GPU acceleration.

The program processes 100 images in a single execution using an NVIDIA GPU.

The main objective is to understand CUDA kernel programming, GPU memory management, parallel computation, and batch image processing.

## Features

- CUDA kernel-based image smoothing.
- Batch processing of 100 RGB images.
- 5×5 Gaussian Blur filter implementation.
- Parallel pixel processing using CUDA threads.
- GPU memory allocation and data transfer.
- RGB channel-wise image processing.
- CUDA event-based kernel execution time measurement.
- Automatic blurred image generation.
- Command-line input and output directory support.
- Execution statistics displaying successful and failed images.

## Hardware and Software Requirements

### Hardware

- NVIDIA CUDA-capable GPU.
- Tested using NVIDIA Tesla T4 GPU.

### Software

- CUDA Toolkit 13.0.
- NVIDIA CUDA Compiler (nvcc).
- C++17.
- GNU Make.
- Google Colab GPU environment.

## Project Structure

```text
cuda-gaussian-blur/
│
├── data/
│   ├── input/       # Original JPG images
│   └── ppm/
│       ├── image_1.ppm
│       ├── image_2.ppm
│       └── image_100.ppm
│
├── output/
│   ├── blurred_image_1.ppm
│   ├── blurred_image_2.ppm
│   └── blurred_image_100.ppm
│
├── logs/
│   └── execution_log.txt
│
├── proof/
│   ├── gpu_info.txt
│   ├── cuda_version.txt
│   ├── build_result.txt
│   ├── execution_result.txt
│   └── timing_result.txt
│
├── proof-screenshots/
│
├── src/
│   └── gaussian_blur.cu
│
├── Makefile
├── run.sh
├── batch_processor
└── README.md
```
## CUDA Implementation

The application uses a custom CUDA kernel to perform Gaussian image smoothing.

The processing workflow is:

1. Load RGB images in PPM format.
2. Read image dimensions and pixel data.
3. Allocate memory on the GPU.
4. Transfer image data from CPU memory to GPU memory.
5. Execute the Gaussian Blur CUDA kernel.
6. Process image pixels in parallel.
7. Copy processed image data back to CPU memory.
8. Save the blurred images in the output directory.
9. Display execution statistics.

## CUDA Kernel Description

The project implements a 5×5 Gaussian Blur filter.

The Gaussian kernel uses the following weight matrix:

```text
1   4   6   4   1
4  16  24  16   4
6  24  36  24   6
4  16  24  16   4
1   4   6   4   1
```

The sum of all weights is 256.

Each output pixel is calculated using its surrounding 5×5 neighbourhood. The weighted average is calculated separately for the red, green, and blue channels.

The kernel also handles image boundaries by clamping pixel coordinates at image boundaries.

### Parallel Processing

- Each CUDA thread processes one pixel.
- Threads calculate pixel positions using CUDA thread and block indices.
- Each thread applies the Gaussian filter to all three RGB channels.
- Multiple pixels are processed simultaneously by the GPU.

This approach enables parallel image smoothing using CUDA.

## Compilation

The project uses NVIDIA CUDA Compiler (nvcc) with C++17.

Build the application using:

```bash
make
```

Clean the compiled executable using:

```bash
make clean
```

## Run Application

Execute the batch processing script:

```bash
./run.sh
```

The script automatically builds the application and processes the images.

### Command-Line Execution

The application also supports custom input and output directories:

```bash
./batch_processor data/ppm output
```

Arguments:

- First argument: Input image directory.
- Second argument: Output image directory.

## Dataset

The project uses a dataset containing:

- 100 RGB input images based on variations of four sample photographs.
- Image dimensions: 512 × 512 pixels.
- Image format: PPM.
- All images are processed in a single execution.

## Performance Results

The application was successfully tested using an NVIDIA Tesla T4 GPU.

Example execution results:

| Parameter | Result |
|---|---:|
| Total Images Processed | 100 |
| Failed Images | 0 |
| GPU | NVIDIA Tesla T4 |
| Total GPU Kernel Time | 10.3367 ms |
| Total Execution Time | 461.723 ms |

Execution times may vary between runs.

**Note:** GPU Kernel Time measures CUDA kernel execution, whereas Total Execution Time includes the overall processing workflow.

## Output

The generated Gaussian-blurred images are stored in the output directory.

Example:

```text
output/
├── blurred_image_1.ppm
├── blurred_image_2.ppm
├── blurred_image_3.ppm
│       ...
└── blurred_image_100.ppm
```

## Execution Log

The application generates an execution log:

```text
logs/execution_log.txt
```

The log contains:

- GPU information.
- Total images processed.
- Number of failed images.
- Total GPU kernel execution time.
- Total execution time.

## Challenges Faced

During development, the major challenges included:

- Understanding CUDA kernel execution.
- Managing GPU memory allocation and deallocation.
- Transferring image data between CPU and GPU.
- Implementing Gaussian Blur using CUDA.
- Handling RGB image channels.
- Processing multiple images efficiently.
- Measuring GPU kernel execution time.

## Learning Outcomes

Through this project, I learned:

- CUDA kernel programming.
- GPU memory management.
- Parallel image processing.
- Gaussian image smoothing.
- CUDA thread and block execution.
- GPU performance measurement.
- Batch image processing using GPU acceleration.

## Author

**Mohit N**

B.E. Computer Science and Engineering Student

GitHub: https://github.com/MohitN2912

## Conclusion

This project demonstrates GPU-accelerated batch image smoothing using NVIDIA CUDA.

By implementing a custom Gaussian Blur kernel, the application processes 100 RGB images in a single execution. It provides practical experience in CUDA programming, GPU memory management, parallel computation, and image processing.
