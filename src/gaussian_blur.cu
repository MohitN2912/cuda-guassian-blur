
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <filesystem>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <cuda_runtime.h>

using namespace std;
namespace fs = std::filesystem;

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            cerr << "CUDA Error: " << cudaGetErrorString(error) << endl; \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// 5x5 Gaussian Blur CUDA Kernel
__global__ void gaussianBlur(
    unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    const float kernel[5][5] = {
        {1, 4, 6, 4, 1},
        {4, 16, 24, 16, 4},
        {6, 24, 36, 24, 6},
        {4, 16, 24, 16, 4},
        {1, 4, 6, 4, 1}
    };

    for (int c = 0; c < 3; c++) {

        float sum = 0.0f;

        for (int ky = -2; ky <= 2; ky++) {
            for (int kx = -2; kx <= 2; kx++) {

                int px = max(0, min(x + kx, width - 1));
                int py = max(0, min(y + ky, height - 1));

                int index = (py * width + px) * 3 + c;

                sum += input[index] *
                       kernel[ky + 2][kx + 2];
            }
        }

        int outputIndex = (y * width + x) * 3 + c;

        output[outputIndex] =
            static_cast<unsigned char>(sum / 256.0f);
    }
}

// Read PPM Image
bool readPPM(
    const string& filename,
    vector<unsigned char>& image,
    int& width,
    int& height
) {
    ifstream file(filename, ios::binary);

    if (!file)
        return false;

    string magic;
    file >> magic >> width >> height;

    int maxValue;
    file >> maxValue;
    file.get();

    if (magic != "P6" || maxValue != 255 ||
        width <= 0 || height <= 0)
        return false;

    size_t size = static_cast<size_t>(width) * height * 3;

    image.resize(size);

    file.read(
        reinterpret_cast<char*>(image.data()),
        static_cast<streamsize>(size)
    );

    return file.gcount() == static_cast<streamsize>(size);
}

// Save PPM Image
bool savePPM(
    const string& filename,
    const vector<unsigned char>& image,
    int width,
    int height
) {
    ofstream file(filename, ios::binary);

    if (!file)
        return false;

    file << "P6\n" << width << " " << height << "\n255\n";

    file.write(
        reinterpret_cast<const char*>(image.data()),
        static_cast<streamsize>(image.size())
    );

    return file.good();
}

// Main Function
int main(int argc, char* argv[]) {

    string inputDir = argc > 1
        ? argv[1] : "cuda-gaussian-blur/data/ppm";

    string outputDir = argc > 2
        ? argv[2] : "cuda-gaussian-blur/output";

    fs::create_directories(outputDir);

    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    if (deviceCount == 0) {
        cerr << "No CUDA GPU available!" << endl;
        return EXIT_FAILURE;
    }

    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));

    cout << "CUDA Batch Image Smoothing - 5x5 Gaussian Blur" << endl;
    cout << "GPU: " << properties.name << endl;

    int processed = 0;
    int failed = 0;

    double totalGpuTime = 0.0;

    auto totalStart = chrono::high_resolution_clock::now();

    for (const auto& entry : fs::directory_iterator(inputDir)) {

        if (!entry.is_regular_file() ||
            entry.path().extension() != ".ppm")
            continue;

        string inputPath = entry.path().string();

        string outputPath =
            (fs::path(outputDir) /
             ("blurred_" + entry.path().filename().string())).string();

        vector<unsigned char> hostInput;

        int width, height;

        if (!readPPM(inputPath, hostInput, width, height)) {
            cout << "Failed to read: " << inputPath << endl;
            failed++;
            continue;
        }

        size_t imageSize = hostInput.size();

        unsigned char *deviceInput, *deviceOutput;

        CUDA_CHECK(cudaMalloc(&deviceInput, imageSize));
        CUDA_CHECK(cudaMalloc(&deviceOutput, imageSize));

        CUDA_CHECK(cudaMemcpy(
            deviceInput,
            hostInput.data(),
            imageSize,
            cudaMemcpyHostToDevice
        ));

        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        dim3 block(16, 16);

        dim3 grid(
            (width + block.x - 1) / block.x,
            (height + block.y - 1) / block.y
        );

        CUDA_CHECK(cudaEventRecord(start));

        gaussianBlur<<<grid, block>>>(
            deviceInput,
            deviceOutput,
            width,
            height
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float gpuMilliseconds = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(
            &gpuMilliseconds,
            start,
            stop
        ));

        totalGpuTime += gpuMilliseconds;

        vector<unsigned char> hostOutput(imageSize);

        CUDA_CHECK(cudaMemcpy(
            hostOutput.data(),
            deviceOutput,
            imageSize,
            cudaMemcpyDeviceToHost
        ));

        if (savePPM(outputPath, hostOutput, width, height))
            processed++;
        else
            failed++;

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaFree(deviceInput));
        CUDA_CHECK(cudaFree(deviceOutput));
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    auto totalEnd = chrono::high_resolution_clock::now();

    double totalTime =
        chrono::duration<double, milli>(
            totalEnd - totalStart
        ).count();

    cout << "\n========== RESULTS ==========" << endl;
    cout << "Total Images Processed: " << processed << endl;
    cout << "Failed Images: " << failed << endl;
    cout << "Total GPU Kernel Time: "
         << totalGpuTime << " ms" << endl;
    cout << "Total Execution Time: "
         << totalTime << " ms" << endl;
    cout << "=============================" << endl;

    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
