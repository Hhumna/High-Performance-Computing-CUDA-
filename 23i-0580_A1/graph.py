import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import io

# Provided CSV data is loaded directly into the script.
# This makes the script self-contained and runnable without needing the physical file.
csv_data = """Matrix Size,CPU Exec Time (ms),GPU Exec 1D (ms),GPU Exec 2D (ms),Mem Copy Time (ms),H2D Time (ms),D2H Time (ms),Total GPU 1D Time (ms),Total GPU 2D Time (ms),Speedup (CPU vs GPU 2D)
256,56.2413,0.3591,0.1639,0.2567,0.1827,0.0740,0.6157,0.4205,133.73
512,717.4294,0.9398,0.8966,1.0289,0.7127,0.3162,1.9687,1.9255,372.59
1024,7302.0400,7.4201,6.7533,2.9328,1.9746,0.9581,10.3528,9.6861,753.87
2024,74066.3047,54.5577,53.3015,10.9959,7.2741,3.7218,65.5536,64.2973,1151.93
"""

# Read the data using pandas
try:
    data = pd.read_csv(io.StringIO(csv_data))
except Exception as e:
    print(f"Error reading the data: {e}")
    exit()

# --- (1) Speedup Factor vs. Matrix Size ---

# Calculate the speedup for the 1D kernel configuration
data['Speedup (CPU vs GPU 1D)'] = data['CPU Exec Time (ms)'] / data['Total GPU 1D Time (ms)']

plt.figure(figsize=(10, 6))
plt.plot(data['Matrix Size'], data['Speedup (CPU vs GPU 1D)'], marker='o', linestyle='-', label='Speedup (vs GPU 1D Total Time)')
plt.plot(data['Matrix Size'], data['Speedup (CPU vs GPU 2D)'], marker='s', linestyle='--', label='Speedup (vs GPU 2D Total Time)')

plt.title('Speedup Factor vs. Matrix Size', fontsize=16)
plt.xlabel('Matrix Size (N x N)', fontsize=12)
plt.ylabel('Speedup Factor (CPU Time / GPU Total Time)', fontsize=12)
plt.xticks(data['Matrix Size'])
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend(fontsize=10)
plt.tight_layout()

# Save the plot to a file
plt.savefig("speedup_vs_size.png")
print("Graph 1: 'speedup_vs_size.png' has been saved.")


# --- (2) Kernel Execution Time vs. Matrix Size ---

plt.figure(figsize=(10, 6))
plt.plot(data['Matrix Size'], data['CPU Exec Time (ms)'], marker='^', linestyle='-', label='CPU Kernel Time')
plt.plot(data['Matrix Size'], data['GPU Exec 1D (ms)'], marker='o', linestyle='--', label='GPU 1D Kernel Time')
plt.plot(data['Matrix Size'], data['GPU Exec 2D (ms)'], marker='s', linestyle='-.', label='GPU 2D Kernel Time')

plt.title('Kernel Execution Time vs. Matrix Size', fontsize=16)
plt.xlabel('Matrix Size (N x N)', fontsize=12)
plt.ylabel('Execution Time (ms) - Log Scale', fontsize=12)
plt.yscale('log') # Use log scale to visualize large differences
plt.xticks(data['Matrix Size'])
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend(fontsize=10)
plt.tight_layout()

# Save the plot to a file
plt.savefig("kernel_times_vs_size.png")
print("Graph 2: 'kernel_times_vs_size.png' has been saved.")


# --- (3) Compare their execution times for different matrix sizes (Total Times) ---

# Set 'Matrix Size' as the index for easier bar plotting
data.set_index('Matrix Size', inplace=True)

# Select the columns for total time comparison
total_time_data = data[['CPU Exec Time (ms)', 'Total GPU 1D Time (ms)', 'Total GPU 2D Time (ms)']]

# Create the bar chart
ax = total_time_data.plot(kind='bar', figsize=(14, 8), width=0.7, 
                          color=['skyblue', 'salmon', 'lightgreen'])

plt.title('Total Execution Time Comparison (CPU vs. GPU)', fontsize=16)
plt.xlabel('Matrix Size (N x N)', fontsize=12)
plt.ylabel('Total Execution Time (ms) - Log Scale', fontsize=12)
plt.xticks(rotation=0)

# Set y-axis to log scale for better visualization
ax.set_yscale('log')
ax.grid(axis='y', which='both', linestyle='--', alpha=0.7)

ax.legend([
    'CPU Total Time',
    'GPU 1D Total Time (MemCopy + Kernel)',
    'GPU 2D Total Time (MemCopy + Kernel)'
], fontsize=10)

# Add value labels on top of the bars for exact numbers
for container in ax.containers:
    ax.bar_label(container, fmt='%.2f', label_type='edge', padding=3, fontsize=9)

plt.tight_layout()

# Save the plot to a file
plt.savefig("total_execution_comparison.png")
print("Graph 3: 'total_execution_comparison.png' has been saved.")

# Display all generated plots
plt.show()