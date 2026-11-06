#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

// The number of elements is reduced to avoid running out of memory 
#define M_ROWS 2000      // Number of rows in the matrix M
#define M_COLS 3000      // Number of cols in the matrix M
#define N_ROWS (M_COLS)  // Number of rows in the matrix N (matching the number of columns of matrix)
#define N_COLS 2500      // Number of cols in the matrix N

__global__ void matrixMultiplication(float* M, float* N, float* P, int rows_M, int cols_M, int rows_N, int cols_N) {

    // Compute the cuda thread's row and column index
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    // Be sure to not go out of bounds of the matrices
    if (i < rows_M && j < cols_N) {

        // Initialize the sum for the dot product
        float sum = 0.0f;

        // Compute the dot product between the row of M and the column of N
        for (int k = 0; k < cols_M; ++k) {
            sum += M[i * cols_M + k] * N[k * cols_N + j];
        }

        // Write the result in the matrix P (dimensions rows_M x cols_N)
        P[i * cols_N + j] = sum;
    }
}


// Function to perform matrix multiplication on the CPU (for verification)
void matrixMultiplicationCPU(const float* M, const float* N, float* P, int rows_M, int cols_M, int cols_N) {

    printf("\nComputing matrix multiplication on host... ");

    for (int row = 0; row < rows_M; ++row) {
        for (int col = 0; col < cols_N; ++col) {
            
            float sum = 0.0f;
            
            for (int k = 0; k < cols_M; ++k) { 
                sum += M[row * cols_M + k] * N[k * cols_N + col];
            }
            P[row * cols_N + col] = sum; 
        }

        if (row % 100 == 0) {
            printf("\rComputing matrix multiplication on host... %3.f%%", 100.0 * (row + 1) / rows_M);
        }
    }
    printf("\rComputing matrix multiplication on host... 100%%\n");
}



int main() {

    // Size in bytes for the ROWS x COLS matrix
    int size_M = M_ROWS * M_COLS * sizeof(float);  
    int size_N = N_ROWS * N_COLS * sizeof(float);  
    int size_P = M_ROWS * N_COLS * sizeof(float);  

    // Host memory allocation
    float *h_M = (float*)malloc(size_M);
    float *h_N = (float*)malloc(size_N);
    float *h_P_gpu = (float*)malloc(size_P);
    float *h_P_cpu = (float*)malloc(size_P);

    // Initialize matrix M
    for (int i = 0; i < M_ROWS * M_COLS; i++) {
        h_M[i] = 1.0 + (float)rand()/RAND_MAX;
    }
    // Initialize matrix N
    for (int i = 0; i < N_ROWS * N_COLS; i++) {
        h_N[i] = 1.0 + (float)rand()/RAND_MAX;
    }

    // Device memory allocation
    float *d_M, *d_N, *d_P;
    cudaMalloc((void**) &d_M, size_M);
    cudaMalloc((void**) &d_N, size_N);
    cudaMalloc((void**) &d_P, size_P);

    // Copy matrices M and N from host to device
    cudaMemcpy(d_M, h_M, size_M, cudaMemcpyHostToDevice);
    cudaMemcpy(d_N, h_N, size_N, cudaMemcpyHostToDevice);

    // Define block and grid sizes
    dim3  threadsPerBlock(16, 16);  // 16x16 threads per block
    dim3  numBlocks((N_COLS + threadsPerBlock.x - 1) / threadsPerBlock.x, 
                   (M_ROWS + threadsPerBlock.y - 1) / threadsPerBlock.y);

    //Measure the time taken for GPU computation
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Assign the start cudaEvent timer
    cudaEventRecord(start);

    // Launch the kernel
    matrixMultiplication<<<numBlocks, threadsPerBlock>>>(d_M, d_N, d_P, M_ROWS, M_COLS, N_ROWS, N_COLS);

         // Wait for the kernel to finish
    cudaDeviceSynchronize();

    // Assign the stop cudaEvent timer
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    // Print the time taken (in ms) between two events
    float elapsed_time;
    cudaEventElapsedTime(&elapsed_time, start, stop);
    printf("Elapsed time (kernel): %.1f us\n", elapsed_time*1000);

    // Copy the result matrix P from device to host
    cudaMemcpy(h_P_gpu, d_P, size_P, cudaMemcpyDeviceToHost);

    // Measure the time taken for CPU computation
    clock_t start_cpu, end_cpu;
    double cpu_time_used;
    start_cpu = clock();

    // Perform matrix multiplication on the CPU for verification
    matrixMultiplicationCPU(h_M, h_N, h_P_cpu, M_ROWS, M_COLS, N_COLS);

    end_cpu = clock();
    cpu_time_used = ((double) (end_cpu - start_cpu)) / CLOCKS_PER_SEC;
    printf("Elapsed time (CPU): %.1f us\n", cpu_time_used*1000000);

    // Check the results of the GPU computation against the CPU computation
    printf("\n--- Check the calculation (first 10 elements) ---\n");
    for (int i = 0; i < 10; ++i) {
        printf("Element [%d] -> CPU: %2.3f | GPU: %2.3f\n", i, h_P_cpu[i], h_P_gpu[i]);
    }

    // Check for discrepancies between CPU and GPU results
    int error_count = 0; // Initialize the error counter to zero

    for (int i = 0; i < M_ROWS * N_COLS; i++) {

        // Use a tolerance for floating-point comparison
        if (fabsf(h_P_cpu[i] - h_P_gpu[i]) > 1e-4) {
            error_count++; 
        }
    }

    // Print the result of the correctness test
    if (error_count == 0) {
        printf("\nResult for the correctness test: OK! :)\n");
    } else {
        printf("\nResult for the correctness test: FAIL! :(\n");
        printf("Total number of incorrect elements: %d out of %d (%.2f%%)\n", 
               error_count, 
               M_ROWS * N_COLS, 
               (100.0 * error_count) / (M_ROWS * N_COLS));
    }

    // Liberazione memoria Device
    cudaFree(d_M);
    cudaFree(d_N);
    cudaFree(d_P);

    // Liberazione memoria Host
    free(h_M);
    free(h_N);
    free(h_P_gpu);
    free(h_P_cpu);

    return 0;
}
