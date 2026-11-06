
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define M_ROWS 2000      // Number of rows in the matrix A
#define M_COLS 3000      // Number of cols in the matrix A
#define N_ROWS (M_COLS)  // Number of rows in the matrix B (matching the number of columns of matrix)
#define N_COLS 2500      // Number of cols in the matrix B

// Macro per il controllo degli errori CUDA
#define cudaCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
   if (code != cudaSuccess) {
      fprintf(stderr, "CUDA Error: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

// Kernel to transpose a matrix Q of arbitrary size (width x height) into Q_T (height x width)
__global__ void matrixTransposition(float *Q, float *Q_T, int width, int height) {

    // Calculate the thread ID of the overall grid
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Each thread computes one element of the result matrix
    if (row < height && col < width) {
 
        // Remember: memory is arranged in a 1D array
        int index_in = row * width + col;  // Index in the original matrix
        int index_out = col * height + row; // Index in the transposed matrix    

        // Transpose the matrix by swapping row and column indices
        Q_T[index_out] = Q[index_in];
    }

}

// Kernel to multiply matrices of arbitrtary size
// C = A * B
__global__ void matrixMultiplication(float *A_T, float *B, float *C, int Rows_A , int Cols_A, int Cols_B) {

    // Calculate the thread ID of the overall grid
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    

    // The size of the resulting matrix C is Rows_A x Rows_B_T
    if (row < Rows_A && col < Cols_B) {
        
        // Initialize the sum for the dot product
        float sum = 0.0f;

        // Sum all the elements ot the row of A and the row of B_T
        for (int k = 0; k < Cols_A; ++k) {
            
            sum += A_T[k * Rows_A + row] * B[k * Cols_B + col];
        }
        C[row * Cols_B + col] = sum;
    }
}

int main() {

    // Size in bytes 
    int size_M = M_ROWS * M_COLS * sizeof(float);  
    int size_N = N_COLS * N_ROWS * sizeof(float);  
    int size_P = M_ROWS * N_COLS * sizeof(float);  

    // Host memory allocation
    float *h_M = (float*)malloc(size_M);
    float *h_N = (float*)malloc(size_N);
    float *h_P = (float*)malloc(size_P);

    // Initialize matrices M and N
    for (int i = 0; i < M_ROWS * M_COLS; i++) {
        h_M[i] = 1.0 + (float)rand()/RAND_MAX;
    }

    for (int i = 0; i < N_ROWS * N_COLS; i++) {
        h_N[i] = 2.0 + (float)rand()/RAND_MAX;    
    }


    // Device memory allocation
    float *d_M, *d_M_T, *d_N, *d_P;
    cudaMalloc((void**) &d_M, size_M);
    cudaMalloc((void**) &d_M_T, size_M);
    cudaMalloc((void**) &d_N, size_N);
    cudaMalloc((void**) &d_P, size_P);
    
    // Copy matrices M and N from host to device
    cudaMemcpy(d_M, h_M, size_M, cudaMemcpyHostToDevice);
    cudaMemcpy(d_N, h_N, size_N, cudaMemcpyHostToDevice);

    // Controllo errori sulle copie Host -> Device
    cudaCheckError(cudaMemcpy(d_M, h_M, size_M, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_N, h_N, size_N, cudaMemcpyHostToDevice));

    // Define block and grid sizes for matrix transposition
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocksTrans((M_COLS + threadsPerBlock.x - 1) / threadsPerBlock.x, 
                        (M_ROWS + threadsPerBlock.y - 1) / threadsPerBlock.y);
    
    // Launch the matrixTransposition kernel (do NOT copy back the resulting M_T from Device to Host)
    matrixTransposition <<< numBlocksTrans, threadsPerBlock >>> (d_M, d_M_T, M_COLS, M_ROWS);

    // Controlla se il lancio del kernel ha avuto successo sintattico
    cudaCheckError(cudaGetLastError()); 

    // Synch the device to wait for the previous kernel to be completed
    cudaDeviceSynchronize();

    // Define a new grid for the matrix moltiplication
    dim3 numBlocksMult((N_COLS + threadsPerBlock.x - 1) / threadsPerBlock.x, 
                       (M_ROWS + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Launch the matrixMultiplication kernel -> ATTENTION: we are passing the transposed matrix B_T to the kernel
    // C = A * B_T
    matrixMultiplication <<< numBlocksMult, threadsPerBlock >>> (d_M_T, d_N, d_P, M_ROWS, M_COLS, N_COLS);

    // Controlla se il lancio del secondo kernel ha avuto successo sintattico
    cudaCheckError(cudaGetLastError());

    // Copy the result matrix P from device to host
    cudaMemcpy(h_P, d_P, size_P, cudaMemcpyDeviceToHost);

    // Sincronizzazione esplicita per catturare eventuali errori hardware a runtime della GPU
    cudaCheckError(cudaDeviceSynchronize());

    // Copia Device -> Host
    cudaCheckError(cudaMemcpy(h_P, d_P, size_P, cudaMemcpyDeviceToHost));

    // Print part of the result matrix P for verification
    printf("\n--- Result matrix P (first 10 elements) ---\n");
    for (int i = 0; i < 10; ++i) {
        printf("%f ", h_P[i]);
    }
    printf("\n");   

    // Free device memory
    cudaFree(d_M);
    cudaFree(d_N);
    cudaFree(d_P);  
    cudaFree(d_M_T);

    // Free host memory
    free(h_M);
    free(h_N);  
    free(h_P);

    return 0;
}
