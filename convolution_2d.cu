#include <stdio.h>
#include <stdlib.h>

#define KERNEL_SIZE 3  // Size of the square kernel (KERNEL_SIZE x KERNEL_SIZE)
#define THREADS_PER_BLOCK_X 16 // Number of threads per block in X
#define THREADS_PER_BLOCK_Y 16 // Number of threads per block in Y
#define HALF_KERNEL (KERNEL_SIZE / 2)  // Half size of the kernel

//----------------------------
//       CUDA KERNELS
//----------------------------

// CUDA Kernel to apply a naive 2D kernel to the image
__global__ void convolve2d(int *d_input, int *d_output, int width, int height, int max_val, const float *d_kernel) {

    // Define the thread index in the 2D grid
    int g_x = blockIdx.x * blockDim.x + threadIdx.x;
    int g_y = blockIdx.y * blockDim.y + threadIdx.y;    

    // Check if the thread index is within the bounds of the image
    if (g_x < width && g_y < height) {

        // Initialize the result for the convolution
        float result = 0.0f;

        // Apply the convolution kernel
        for (int ky = -HALF_KERNEL; ky <= HALF_KERNEL; ky++) {
            for (int kx = -HALF_KERNEL; kx <= HALF_KERNEL; kx++) {
                
                // slice the input point based on the kernel position
                int input_x = g_x + kx;
                int input_y = g_y + ky;

                // Check if the input coordinates are within the bounds of the image
                if (input_x >= 0 && input_x < width && input_y >= 0 && input_y < height) {
                    result += d_input[input_y * width + input_x] * d_kernel[(ky + HALF_KERNEL) * KERNEL_SIZE + (kx + HALF_KERNEL)];
                }
            }
        }

        // Clamp the result to the valid range [0, max_val] and save it to the output image
        if (result < 0) result = 0;
        if (result > max_val) result = max_val;
        d_output[g_y * width + g_x] = (int)result;
    }
}

// CUDA Kernel to apply a 2D kernel using shared memory (stencil pattern)
__global__ void convolve2d_sharedMemory(int *d_input, int *d_output, int width, int height, int max_val, const float *d_kernel) {

    // Allocate shared memory for the input tile and the kernel
    __shared__ int tmp[THREADS_PER_BLOCK_Y + 2 * HALF_KERNEL][THREADS_PER_BLOCK_X + 2 * HALF_KERNEL];
    __shared__ float kernel[KERNEL_SIZE * KERNEL_SIZE];

    // Calculate the global and shared memory indices
    int g_x = blockIdx.x * blockDim.x + threadIdx.x;
    int g_y = blockIdx.y * blockDim.y + threadIdx.y;
    int s_x = threadIdx.x + HALF_KERNEL;
    int s_y = threadIdx.y + HALF_KERNEL;

    // Load the kernel into shared memory (only the first thread of each block does this)
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        for (int i = 0; i < KERNEL_SIZE * KERNEL_SIZE; i++) {
            kernel[i] = d_kernel[i];
        }
    }

    // Think about an alternative way to load the data and the halo regions into shared memory, instead of using if statements.
    // Load the input data into shared memory
    if (g_x < width && g_y < height) {
        tmp[s_y][s_x] = d_input[g_y * width + g_x];
    }   


    // Fill the halo regions in shared memory
    // Fill the left halo
    if (threadIdx.x < HALF_KERNEL) {
        int left_g_x = g_x - HALF_KERNEL;
        if (left_g_x >= 0 && g_y < height) {
            tmp[s_y][s_x - HALF_KERNEL] = d_input[g_y * width + left_g_x];
        } else {
            tmp[s_y][s_x - HALF_KERNEL] = 0; // Zero-padding
        }
    }

    // Fill the right halo
    if (threadIdx.x < HALF_KERNEL) {
        int right_g_x = g_x + blockDim.x;
        if (right_g_x < width && g_y < height) {
            tmp[s_y][s_x + blockDim.x] = d_input[g_y * width + right_g_x];
        } else {
            tmp[s_y][s_x + blockDim.x] = 0; // Zero-padding     
        }
    }

    // Synchronize to ensure all threads have loaded their data into shared memory
    __syncthreads();

    // Apply the convolution kernel
    if (g_x < width && g_y < height) {
        float result = 0.0f;
        for (int ky = -HALF_KERNEL; ky <= HALF_KERNEL; ky++) {
            for (int kx = -HALF_KERNEL; kx <= HALF_KERNEL; kx++) {
                result += tmp[s_y + ky][s_x + kx] * kernel[(ky + HALF_KERNEL) * KERNEL_SIZE + (kx + HALF_KERNEL)];
            }
        }

        // Clamp the result to the valid range [0, max_val] and save it to the output image
        if (result < 0) result = 0; // Clamp to 0
        if (result > max_val) result = max_val; // Clamp to max_val 
        d_output[g_y * width + g_x] = (int)result; // cast the result to int before storing 

}

// -----------------------------------------------------
//        FUNCTIONS TO READ AND WRITE PGM FILES
// -----------------------------------------------------


// Function to read the PGM file (P2 format)
int *read_pgm(const char *filename, int *width, int *height, int *max_val) {
    FILE *file = fopen(filename, "r");
    if (file == NULL) {
        printf("Error: Could not open file.\n");
        return NULL;
    }

    // Read the PGM header (P2 format, width, height, max_val)
    char format[3];
    fscanf(file, "%s", format);
    if (format[0] != 'P' || format[1] != '2') {
        printf("Error: Unsupported PGM format.\n");
        fclose(file);
        return NULL;
    }

    // Read image dimensions and maximum gray value
    fscanf(file, "%d %d", width, height);
    fscanf(file, "%d", max_val);

    int total_pixels = (*width) * (*height);

    // Allocate memory to store grayscale pixel data
    int *image = (int *)malloc(total_pixels * sizeof(int));
    if (image == NULL) {
        printf("Error: Could not allocate memory.\n");
        fclose(file);
        return NULL;
    }

    // Read pixel data
    for (int i = 0; i < total_pixels; i++) {
        fscanf(file, "%d", &image[i]);
    }

    fclose(file);  // Close the file
    return image;  // Return the pixel data array
}

// Function to write a PGM file
void write_pgm(const char *filename, int *image, int width, int height, int max_val) {
    FILE *file = fopen(filename, "w");
    if (file == NULL) {
        printf("Error: Could not open file for writing.\n");
        return;
    }

    // Write the PGM header
    fprintf(file, "P2\n");
    fprintf(file, "%d %d\n", width, height);
    fprintf(file, "%d\n", max_val);

    // Write the pixel values
    for (int i = 0; i < width * height; i++) {
        fprintf(file, "%d ", image[i]);
        if ((i + 1) % width == 0) {
            fprintf(file, "\n");
        }
    }

    fclose(file);  // Close the file
}


// -----------------------------------------------------
//       MAIN FUNCTION
// -----------------------------------------------------

int main() {
    int width, height, max_val;

    // Read the PGM image
    int *host_input = read_pgm("ny_gray.pgm", &width, &height, &max_val);
    if (host_input == NULL) {
        return 1;  // Error reading the file
    }

    // Allocate memory for the output image on the host
    int *host_output = (int *)malloc(width * height * sizeof(int));
    if (host_output == NULL) {
        printf("Error: Could not allocate memory for output image.\n");
        free(host_input);
        return 1;
    }

    // Define the 3x3 kernel (e.g. ridge detection)
    float kernel[KERNEL_SIZE * KERNEL_SIZE] = {
         0., -1.,  0.,
        -1.,  4,  -1.,
         0., -1.,  0.,
    };

    // Allocate memory for the image and kernel on the GPU
    int *d_input, *d_output;
    float *d_kernel;
    cudaMalloc((void **)&d_input, width * height * sizeof(int));
    cudaMalloc((void **)&d_output, width * height * sizeof(int));
    cudaMalloc((void **)&d_kernel, KERNEL_SIZE * KERNEL_SIZE * sizeof(float));

    // Copy the input image and the kernel to the GPU
    cudaMemcpy(d_input, host_input, width * height * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, kernel, KERNEL_SIZE * KERNEL_SIZE * sizeof(float), cudaMemcpyHostToDevice);

    // Define the block and grid dimensions
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((width + blockDim.x - 1) / blockDim.x, 
                    (height + blockDim.y - 1) / blockDim.y);

    // Create the cuda events for timing
    cudaEvent_t start, stop;

    // Start the timer
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    // Launch the CUDA kernel to apply the convolution
    convolve2d_sharedMemory <<< gridDim, blockDim >>>(d_input, d_output, width, height, max_val, d_kernel);
    
    // Stop the timer
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    // Calculate the elapsed time in milliseconds
    float shared_mem_comp_time = 0;
    cudaEventElapsedTime(&shared_mem_comp_time, start, stop);
    printf("Time for 2D convolution using shared memory: %f ms\n", shared_mem_comp_time);

    // Copy the output image back to the host
    cudaMemcpy(host_output, d_output, width * height * sizeof(int), cudaMemcpyDeviceToHost);

    // Write the image to a new PGM file
    write_pgm("ny_filtered_tiling_2d.pgm", host_output, width, height, max_val);
    
    // Free the memory on the host and the GPU
    free(host_input);
    free(host_output);
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_kernel);

    return 0;
}
