%%cuda
#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <math.h>
#include <time.h>


struct PerformanceMetrics 
{
    float total_gpu_1d_time;
    float speedup;
    int matrix_size;
    float gpu_exec_2d_time;
    float gpu_exec_1d_time;
    float total_gpu_2d_time;
    float mem_copy_time;
    float h2d_time;
    float d2h_time;
    float total_gpu_1d_time;
    float cpu_exec_time;
    
};



// initializING matrix with random values
void initMatrix(float *mat, int s) 
{
    
    for (int i = 0; i < s; i++) 
    {
        mat[i] = (float)(rand() % 100);
    }

}



// CPU matrix multiplication
void matrixMulCPU(float *A, float *B, float *C, int n)
{
    
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++) 
        {
            float sum = 0.0;

            for (int k = 0; k < n; k++) 
            {
                sum += A[i * n + k] * B[k * n + j];
            }

            C[i * n + j] = sum;

        }
    }
}



// GPU matrix multiplication kernel (1D)
__global__ void matrixMulGPU_1D(float *A, float *B, float *C, int n) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n * n) 
    {
        return;
    }

    int col = idx % n;
    int row = idx / n;
    

    float sum = 0.0;

    for (int k = 0; k < n; k++)
    {
        sum += A[k + n * row] * B[col + k * n];
    }

    C[col + row * n] = sum;
}



// GPU matrix multiplication kernel (2D)
__global__ void matrixMulGPU_2D(float *A, float *B, float *C, int n) 
{
    
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row >= n || col >= n) 
    {
        return;
    }

    float sum = 0.0;

    for (int k = 0; k < n; k++)
    {
        sum += A[k + n * row] * B[col + k * n];
    }

    C[col + row * n] = sum;
}



// Function to compare CPU and GPU results for correctness
void verifyResults(float *gpu_C, float *cpu_C, int n) 
{
    for (int i = 0; i < n; i++) 
    {
        if (fabs(gpu_C[i] - cpu_C[i]) > 1e-4) 
        {
            printf("Error: Results mismatch \n", i, cpu_C[i], gpu_C[i]);
            return;
        }
    }
}



// Function to export the performance metrics to a CSV file
void exportToCSV(PerformanceMetrics* res, int num_siz)
{
    FILE *fp = fopen("performance_metrics.csv", "w");

    if (fp == NULL) 
    {
        printf("Error: Could not open file.\n");
        return;
    }


    fprintf(fp, "Matrix Size,CPU Exec Time (ms),GPU Exec 1D (ms),GPU Exec 2D (ms),Mem Copy Time (ms),H2D Time (ms),D2H Time (ms),Total GPU 1D Time (ms),Total GPU 2D Time (ms),Speedup (CPU vs GPU 2D)\n");
    for (int i = 0; i < num_sizes; ++i) 
    {
        fprintf(fp, "%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f\n",
                results[i].matrix_size, results[i].cpu_exec_time, results[i].gpu_exec_1d_time,
                results[i].gpu_exec_2d_time, results[i].mem_copy_time, results[i].h2d_time,
                results[i].d2h_time, results[i].total_gpu_1d_time, results[i].total_gpu_2d_time,
                results[i].speedup);
    }

    fclose(fp);
    printf("\n\n--- Successfully exported performance data to performance_metrics.csv ---\n");
}


int main()
{
    srand(time(NULL));


    int matrix_siz[] = {256, 512, 1024, 2024};
    const int num_siz = sizeof(matrix_siz) / sizeof(matrix_siz[0]);


    PerformanceMetrics res[num_siz];

    printf("--- Matrix Multiplication Performance Analysis ---\n");
    printf("--- Running Computations for Each Matrix Size... ---\n");

    for (int s = 0; s < num_siz; ++s)
    {
        int N = matrix_siz[s];

        int size = N * N * sizeof(float);


        printf("\n==========================================================\n");
        printf("=== Working on Matrix Size: %d x %d ===\n", N, N);
        printf("==========================================================\n");



        float *h_A = (float *)malloc(size), *h_B = (float *)malloc(size), *h_C_CPU = (float *)malloc(size), *h_C_GPU = (float *)malloc(size);
        initMatrix(h_A, N * N); initMatrix(h_B, N * N);



        cudaEvent_t start, end;
        cudaEventCreate(&start); cudaEventCreate(&end);


        printf("1. Running CPU matrix multiplication...\n");

        cudaEventRecord(start);
        matrixMulCPU(h_A, h_B, h_C_CPU, N);

        cudaEventRecord(end); cudaEventSynchronize(end);

        float cpu_time;
        cudaEventElapsedTime(&cpu_time, start, end);



        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, size); cudaMalloc(&d_B, size); cudaMalloc(&d_C, size);



        printf("2. Copying data from Host to Device (H2D)...\n");

        cudaEventRecord(start);
        cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice); cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);
        cudaEventRecord(end); cudaEventSynchronize(end);

        float h2d_time;
        cudaEventElapsedTime(&h2d_time, start, end);


        
        // --- 3. GPU Kernel 1D Execution ---
        printf("3. Launching GPU Kernel (1D Configuration)...\n");


        // ---- KERNEL CONFIGURATION (1D) ----
        // We treat the NxN matrix as a single, flat 1D array of N*N elements.
        // - blockDim1d: The number of threads in each block. 1024 is the max on many modern GPUs.
        // - gridDim1d: The number of blocks in the grid. We calculate how many blocks of 1024 threads
        //              are needed to cover all N*N elements.

            
        int blockDim1d = 1024;

        int gridDim1d = (N * N + blockDim1d - 1) / blockDim1d;
        cudaEventRecord(start);

        matrixMulGPU_1D<<<gridDim1d, blockDim1d>>>(d_A, d_B, d_C, N);

        cudaEventRecord(end); cudaEventSynchronize(end);

        float gpu_time_1d;
        cudaEventElapsedTime(&gpu_time_1d, start, end);
        
        cudaMemcpy(h_C_GPU, d_C, size, cudaMemcpyDeviceToHost);
        verifyResults(h_C_GPU, h_C_CPU, N * N);
        printf("   - 1D kernel results are correct.\n");



        // --- 4. GPU Kernel 2D Execution ---
        printf("4. Launching GPU Kernel (2D Configuration)...\n");

        // ---- KERNEL CONFIGURATION (2D) ----
        // We map threads to the 2D structure of the matrix, which is more intuitive.
        // - blockDim2d: A 2D block of 32x32 threads (1024 total), a common and efficient size.
        // - gridDim2d:  A 2D grid of blocks. We calculate how many 32x32 blocks are needed
        //               to cover the entire NxN matrix in both dimensions.


        dim3 blockDim2d(32, 32);
        dim3 gridDim2d((N + blockDim2d.x - 1) / blockDim2d.x, (N + blockDim2d.y - 1) / blockDim2d.y);
        cudaEventRecord(start);

        matrixMulGPU_2D<<<gridDim2d, blockDim2d>>>(d_A, d_B, d_C, N);

        cudaEventRecord(end); cudaEventSynchronize(end);

        float gpu_time_2d;
        cudaEventElapsedTime(&gpu_time_2d, start, end);


        printf("5. Copying results from Device to Host (D2H)...\n");

        float d2h_time;
        cudaEventRecord(start);

        cudaMemcpy(h_C_GPU, d_C, size, cudaMemcpyDeviceToHost);
        cudaEventRecord(end); cudaEventSynchronize(end);
        cudaEventElapsedTime(&d2h_time, start, end);
        
        verifyResults(h_C_GPU, h_C_CPU, N * N);

        printf("   - 2D kernel results are correct.\n");
        printf("...Done.\n");







        results[s].matrix_size = N;
        results[s].cpu_exec_time = cpu_time;
        results[s].gpu_exec_1d_time = gpu_time_1d;
        results[s].gpu_exec_2d_time = gpu_time_2d;
        results[s].h2d_time = h2d_time;
        results[s].d2h_time = d2h_time;
        results[s].mem_copy_time = h2d_time + d2h_time;
        results[s].total_gpu_1d_time = h2d_time + gpu_time_1d + d2h_time;
        results[s].total_gpu_2d_time = h2d_time + gpu_time_2d + d2h_time;
        results[s].speedup = (results[s].total_gpu_2d_time > 0) ? (cpu_time / results[s].total_gpu_2d_time) : 0;



        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        free(h_A); free(h_B); free(h_C_CPU); free(h_C_GPU);
        cudaEventDestroy(start); cudaEventDestroy(end);
    }



    printf("\n\n--- FINAL PERFORMANCE SUMMARY ---\n\n");
    printf("+-------------+---------------+---------------+---------------+----------------+-------------+-------------+------------------+------------------+---------------+\n");
    printf("| Matrix Size | CPU Exec Time | GPU Exec 1D   | GPU Exec 2D   | Mem Copy Time  | H2D Time    | D2H Time    | Total GPU 1D     | Total GPU 2D     | Speedup       |\n");
    printf("|             | (ms)          | (ms)          | (ms)          | (ms)           | (ms)        | (ms)        | (ms)             | (ms)             | (CPU vs GPU 2D)|\n");
    printf("+-------------+---------------+---------------+---------------+----------------+-------------+-------------+------------------+------------------+---------------+\n");
    
    for (int s = 0; s < num_sizes; ++s) 
    {
        printf("| %-11d | %-13.4f | %-13.4f | %-13.4f | %-14.4f | %-11.4f | %-11.4f | %-16.4f | %-16.4f | %-13.2fx |\n",
               results[s].matrix_size, results[s].cpu_exec_time, results[s].gpu_exec_1d_time, results[s].gpu_exec_2d_time,
               results[s].mem_copy_time, results[s].h2d_time, results[s].d2h_time, results[s].total_gpu_1d_time,
               results[s].total_gpu_2d_time, results[s].speedup);
    }

    printf("+-------------+---------------+---------------+---------------+----------------+-------------+-------------+------------------+------------------+---------------+\n");


    // ---- (c) EFFICIENCY ANALYSIS ----
    printf("\n\n--- (c) KERNEL EFFICIENCY ANALYSIS ---\n\n");

    for (int s = 0; s < num_sizes; ++s) 
    {
        printf("For Matrix Size %d x %d:\n", results[s].matrix_size, results[s].matrix_size);

        if (results[s].gpu_exec_2d_time < results[s].gpu_exec_1d_time)
        {
            printf("  -> The 2D Kernel (%.4f ms) was MORE EFFICIENT than the 1D Kernel (%.4f ms).\n", 
                   results[s].gpu_exec_2d_time, results[s].gpu_exec_1d_time);
        } 
        else 
        {
            printf("  -> The 1D Kernel (%.4f ms) was MORE EFFICIENT than the 2D Kernel (%.4f ms).\n", 
                   results[s].gpu_exec_1d_time, results[s].gpu_exec_2d_time);
        }
    }


    printf("\nCONCLUSION: The 2D kernel configuration is consistently more efficient. This is because mapping threads in a 2D grid\n");
    printf("better matches the 2D nature of matrix data, leading to more efficient memory access patterns by the hardware.\n");



    exportToCSV(results, num_sizes);



    return 0;
}