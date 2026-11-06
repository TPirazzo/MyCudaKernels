//ATT! The speedup does not increase with N since we are sharing memory only for the kernel, not for the input data. 
// The speedup is limited by the fact that we are still accessing global memory for the input data, which is slower than shared memory. 


#include <stdio.h>

#define N 1000000  // Length of input vector
#define KERNEL_RADIUS 7  // Radius of the smoothing kernel (kernel size = 2 * KERNEL_RADIUS + 1)
#define THREADS_PER_BLOCK 256 // Number of threads per block

// CUDA kernel for performing naive 1D convolution
__global__ void convolve1D(float *input, float *output, float *K) {

    //define the index of the thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    //Copy the kernel to shared memory for faster access
    float kernel[2 * KERNEL_RADIUS + 1];
    for (int i = 0; i < 2 * KERNEL_RADIUS + 1; i++) {
        kernel[i] = K[i];
    }

    // Check if the thread index is within the bounds of the input vector
    if (idx < N) {

        // initialize the variable to hold the convolution result for a single thread
        float result = 0.0f;

        // Perform convolution operation iterating on the kernel size
        for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; k++){

            // index of the input element corresponding to the current kernel position
            int input_idx = idx + k;

            // sum up the elements
            if (input_idx >= 0 && input_idx < N) {
                result += input[input_idx] * kernel[k + KERNEL_RADIUS];  // Adjust index for kernel array
            }
        }
        output[idx] = result;  // Store the result in the output array
    }
}

// CUDA kernel for performing 1D convolution using shared memory
__global__ void convolve1D_sharedMemory(float *input, float *output, float *K) {

    // Allocate the shared memory for the input data and kernel
    __shared__ float tmp[THREADS_PER_BLOCK + (2 * KERNEL_RADIUS)];
    __shared__ float kernel[2 * KERNEL_RADIUS + 1];

    // Calculate the global and shared memory indices
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int s_idx = threadIdx.x + KERNEL_RADIUS;

    // Load the kernel into shared memory (only the first thread of each block does this)
    if (threadIdx.x == 0) {
        for (int i = 0; i < 2 * KERNEL_RADIUS + 1; i++) {
            kernel[i] = K[i];
        }
    }

    // Load the input data into shared memory
    if (g_idx < N) {
        tmp[s_idx] = input[g_idx];
    } else {
        tmp[s_idx] = 0.0f; // Zero-padding 
    }

    // Fill the left halo
    if (threadIdx.x < KERNEL_RADIUS) {
        int left_g_idx = g_idx - KERNEL_RADIUS;
        
        // Be sure to check that the left index does not go out of bounds
        if (left_g_idx >= 0) {
            tmp[s_idx - KERNEL_RADIUS] = input[left_g_idx];
        } else {
            tmp[s_idx - KERNEL_RADIUS] = 0.0f; // Zero-padding
        }
    }

    // Fill the right halo
    if (threadIdx.x < KERNEL_RADIUS) {
        int right_g_idx = g_idx + blockDim.x;

        // Be sure to check that the right index does not go out of bounds
        if (right_g_idx < N) {
            tmp[s_idx + blockDim.x] = input[right_g_idx];
        } else {
            tmp[s_idx + blockDim.x] = 0.0f; // Zero-padding per il bordo destro
        }
    }

    // Synchronize (ensure all the data is available)
    __syncthreads();

    // Apply the stencil
    if (g_idx < N) {
        float result = 0.0f;
        for (int offset = -KERNEL_RADIUS ; offset <= KERNEL_RADIUS ; offset++) {
            result += tmp[s_idx + offset] * kernel[KERNEL_RADIUS + offset];
        }
        // Store the result
        output[g_idx] = result;
    }
}


//----------------------------------------------------------------
int main() {
    // Size in bytes for input and output vectors
    int size = N * sizeof(float);  

    // Host memory allocation
    float *h_input = (float*)malloc(size);
    float *h_output = (float*)malloc(size);
    float *h_output_naive = (float*)malloc(size);

    // Initialize input vector with input data
    // In this example: a sine wave + noise
    for (int i = 0; i < N; i++) {
        h_input[i] = 2.*sinf(i * 0.1) + (float)rand()/RAND_MAX;  
    }
    
    // Define a 1D smoothing kernel (e.g., a simple averaging kernel or Gaussian-like kernel)
    int kernel_size = 2 * KERNEL_RADIUS + 1;    // kernel size = 7 for KERNEL_RADIUS = 3
    float h_kernel[kernel_size] = {0.004, 0.054, 0.242, 0.399, 0.242, 0.054, 0.004};  // Example: Gaussian-like kernel

    // Device memory allocation
    float *d_input, *d_output_naive, *d_output, *d_kernel;
    cudaMalloc(&d_input, size);
    cudaMalloc(&d_output, size);
    cudaMalloc(&d_output_naive, size);
    cudaMalloc(&d_kernel, kernel_size * sizeof(float));

    // Copy input data and kernel from host to device
    cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, h_kernel, kernel_size * sizeof(float), cudaMemcpyHostToDevice);

    // Define block and grid sizes
    int blocks = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    int threads = THREADS_PER_BLOCK;

    // Initialize the cuda events for timing
    cudaEvent_t start, stop;
    float NaiveComp, SharedComp;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // NAIVE CONVOLUTION -------------------------------------------------------------------
    // Start recording time for naive convolution
    cudaEventRecord(start);

    // Launch the 1D naive convolution kernel
    convolve1D<<<blocks, threads>>>(d_input,  d_output_naive, d_kernel);

    // Stop recording time for naive convolution
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&NaiveComp, start, stop);
    printf("Time for naive convolution: %f ms\n", NaiveComp);

    // TAILOR-MADE CONVOLUTION USING SHARED MEMORY ------------------------------------------------
    // Start recording time for shared memory convolution
    cudaEventRecord(start); 

    // Launch the 1D convolution kernel using shared memory
    convolve1D_sharedMemory<<<blocks, threads>>>(d_input, d_output, d_kernel);

    // Stop recording time for shared memory convolution
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&SharedComp, start, stop);
    printf("Time for shared memory convolution: %f ms\n", SharedComp);

    // Compute the speedup achieved by using shared memory
    float speedup = NaiveComp / SharedComp;
    printf("Speedup achieved by using shared memory: %f\n", speedup);

    // Copy the result back from device to host
    cudaMemcpy(h_output, d_output, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_output_naive, d_output_naive, size, cudaMemcpyDeviceToHost);

    // Print a few output values for verification
    for (int i = 0; i < 10; i++) {
        printf("Output[%d] = %f\n", i, h_output[i]);
    }

    // Check if the results from both methods are equals
    int mismatch = 0;
    for (int i = 0; i < N; i++) {
        if (fabs(h_output[i] - h_output_naive[i]) > 1e-5) {
            printf("Mismatch at index %d: shared memory output = %f, naive output = %f\n", i, h_output[i], h_output_naive[i]);
            mismatch += 1;
            break;
        }
    }
    if (mismatch == 0) {
        printf("Results from both methods are equal.\n");
    }

    // Free device memory
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_output_naive);
    cudaFree(d_kernel);

    // Free host memory
    free(h_input);
    free(h_output);
    free(h_output_naive);

    return 0;
}
