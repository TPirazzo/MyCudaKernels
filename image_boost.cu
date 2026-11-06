#include <stdio.h>
#include <stdlib.h>

// CUDA kernel to boost brightness by a percentage
__global__ void boost_brightness(int *image, int total_pixels, float brightness_factor, int max_val) {
    
    // Calculate the global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // DEBUG: print the informations of the first thread
    if (idx == 0) {
        printf("[GPU KERNEL] Hello from the GPU! The first pixel originally valued: %d\n", image[0]);
    }

    // Check if the index is within bounds
    if (idx < total_pixels) {

        // Boost the brightness by the given factor and cast to int
        int new_value = (int)(image[idx] * brightness_factor);

        // Clamp the value to the maximum grayscale value
        if (new_value > max_val) {
            new_value = max_val;
        }
        image[idx] = new_value;

        if (idx == 0) {
            printf("[GPU KERNEL] First pixel modified: %d (Max allowed: %d)\n", new_value, max_val);
        }
    }
}

// Function to read the PGM image into a 1D array
// (can be modified to read it into a 2D array)
int *read_pgm(const char *filename, int *width, int *height, int *max_val) {
    
    // Open the input file in read mode "r"
    FILE *file = fopen(filename, "r");
    
    // Check if file can be opened
    if (file == NULL) {
        printf("Could not open file.\n");
        return NULL;
    }

    // Read the PGM header, composed by 3 lines, e.g.:
    //
    // P2                           [magic number]
    // 1024 768                     [pixel_width pixel_height]
    // 255                          [max grayscale levels]
    //
    // More info here -- https://www.wikiwand.com/en/articles/Netpbm

    // Read the first line, and verify if it states `P2` 
    char format[3];
    fscanf(file, "%s", format);
    if (format[0] != 'P' || format[1] != '2') {
        printf("Not a valid PGM (ASCII P2) file.\n");
        fclose(file);
        return NULL;
    }

    // Read the width, height, and maximum grayscale value
    fscanf(file, "%d %d", width, height);
    fscanf(file, "%d", max_val);

    // Compute the total amount of pixels
    int total_pixels = (*width) * (*height);

    // Allocate host memory for the image data
    int *image = (int *)malloc(total_pixels * sizeof(int));
    
    // Read pixel values into the array
    for (int i = 0; i < total_pixels; i++) {
        fscanf(file, "%d", &image[i]);
    }

    // Close the input file
    fclose(file);  

    // Return the pixel array
    return image;  
}

// Function to write the PGM image from a 1D array
void write_pgm(const char *filename, int *image, int width, int height, int max_val) {

    // Open the output file in write mode "w"
    FILE *file = fopen(filename, "w");

    // Check if file can be opened
    if (file == NULL) {
        printf("Could not open file for writing.\n");
        return;
    }

    // Write the PGM header
    fprintf(file, "P2\n");
    fprintf(file, "%d %d\n", width, height);
    fprintf(file, "%d\n", max_val);

    // Write the pixel values
    for (int i = 0; i < width * height; i++) {
        fprintf(file, "%d ", image[i]);
        // Include a newline every "width" number of pixels
        if ((i + 1) % width == 0) {
            fprintf(file, "\n");
        }
    }

    // Close the output file
    fclose(file);  
}

int main() {
    int width, height, max_val;

    // Boost brightness by 20%
    float brightness_factor = 1.2; 

    // Read the PGM image
    int *host_image = read_pgm("cat.pgm", &width, &height, &max_val);
    if (host_image == NULL) {
        return 1;  // Error reading the file
    }

    // Allocate memory for the image on the GPU
    int *dev_image;
    int size = width * height * sizeof(int);
    cudaMalloc((void**) &dev_image, size);

    // Copy the image data to the GPU
    cudaMemcpy(dev_image, host_image, size, cudaMemcpyHostToDevice);

    // Define the block and grid dimensions
    # define BLOCK_SIZE 128
    # define GRID_SIZE ((width * height + BLOCK_SIZE - 1) / BLOCK_SIZE)
    
    
    // Launch the CUDA kernel to boost the brightness
    boost_brightness<<<GRID_SIZE, BLOCK_SIZE>>>(dev_image, width * height, brightness_factor, max_val);

    // Copy the modified image data back to the host
    cudaMemcpy(host_image, dev_image, size, cudaMemcpyDeviceToHost);

    // Write the brightened image to a new PGM file
    write_pgm("brightened_cat.pgm", host_image, width, height, max_val);

    // Free the memory on the GPU (and host)
    cudaFree(dev_image);
    free(host_image);

    return 0;
}
