import numpy as np
import matplotlib.pyplot as plt

# Define file names
file_names = ["reward1_20240509213219_reward_HDQN.npy", "reward2_20240507172003_reward_HDQN.npy",
              "reward3_20240509164727_reward_HDQN.npy",
              "reward4_20240509193858_reward_HDQN.npy"]

# Create a figure and subplots
plt.figure(figsize=(10, 6), dpi=200)

# Labels for the plots
labels = [
    r'$R_{max}^{human}=1$',
    r'$R_{max}^{human}=2$',
    r'$R_{max}^{human}=3$',
    r'$R_{max}^{human}=4$'
]

# Loop through the file names and labels
for file_name, label in zip(file_names, labels):
    # Load the data
    length_moving_average = np.load(file_name)

    # Plot the data
    plt.plot(range(len(length_moving_average)), length_moving_average, label=label)

    # Adjust rewards based on file name
    if "reward1" in file_name:
        length_moving_average -= 200
    if "reward3" in file_name:
        length_moving_average -= 300
    if "reward4" in file_name:
        length_moving_average -= 300

    # Set the y-axis limits
    plt.ylim(-11000, 0)

# Add the legend
plt.legend(loc='lower right', bbox_to_anchor=(1, 0))

# Label the axes
plt.xlabel("episodes", fontsize=16)
plt.ylabel("rewards", fontsize=16)

# Adjust tick fonts
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)

# Increase font size of legend
plt.legend(fontsize=16)

# Remove grid and optimize layout
plt.grid(False)
plt.tight_layout()  # This automatically adjusts the layout

# Show the plot
plt.show()
