# Script to generate an error distribution plot
# Usage: python get_error_distribution.py samples_dir/ model_dir/

# Import statements
import pandas as pd # Pandas for dataframe handling
import sys # Command line arguments
import numpy as np # Numpy for math
import torch # Torch for ML
import itertools # Iteration tools
import gc # Memory management
import matplotlib.pyplot as plt # Plotting
from matplotlib.colors import LogNorm # Log Norm
import seaborn as sns # Distribution plotting
# Modules from this repository
import architecture # ML model architecture
import model_training # Training
import preprocessing # Feature scaling
import time_evolution_test_tools # Test tools

# Unpack command line arguments
# Name of this file, path location of chempl samples, trained models
(pyfilename, samples_dir, model_dir) = sys.argv 

# Torch set up
# Check if GPU is available (use CPU if not)
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device") # Print device being used
# Set number of threads used to 16
torch.set_num_threads(16)
# Print the number of CPUs seen by torch to confirm
print('CPUs to be used by torch:', torch.get_num_threads())

# Load in data (use same chempl samples as training, but redraw 500 random pairs from each run) as initial, final dataframes
all_initial_data, all_final_data = preprocessing.load_data(samples_dir = samples_dir, 
                                                           num_runs = 1024, 
                                                           pairs_per_run = 500)
# Convert these to torch tensors
# Convert these dataframes to torch tensors
initial_tensor = torch.from_numpy(all_initial_data.values).to(dtype = torch.float32)
final_tensor = torch.from_numpy(all_final_data.values).to(dtype = torch.float32)
# Scale them to the interval [-1, 1] using the function from preprocessing.py
scaled_initial = preprocessing.scale_features(initial_tensor)
scaled_final = preprocessing.scale_features(final_tensor)
# Package data in the AbunAfterDt class defined in preprocessing.py
# Get needed tensors
initial_features = scaled_initial[:, 2:] # Keep physical parameters @ indices 2-5, abundances @ indices 6+
delta_t = scaled_final[:, 1].unsqueeze(dim = 1) # Just time column @ index 1
final_features = scaled_final[:, 6:] # Keep abundances @ indices 6+ 

# Load models
# First, we need to read in the hyperparameter search results to get the best hyperparameter values
hp_opt_results = pd.read_csv(model_dir + 'hp_opt_results.csv')
# Get row with minimal loss
best_hps = hp_opt_results.loc[hp_opt_results['loss'].idxmin()]

# Now create the model structures with these optimal hyperparams
encoder, decoder, time_emulator = time_evolution_test_tools.load_optimal_models(model_path = model_dir)

# Run the emulator
# Separate initial features into abundances, physical parameters
initial_abundances = initial_features[:, 4:].to(device)
physical_params = initial_features[:, :4].to(device)
# Encoder the initial abundances
initial_latents = encoder(initial_abundances)
# Combine the encoded abundances and physical parameters
initial_for_te = torch.cat((physical_params, initial_latents), dim = 1)
# Scale the timestep
scaled_timestep = preprocessing.scale_dt(delta_t, dt_min = 1e1, dt_max = 1e8).to(device)
# Apply the emulator twice to evolve abundances
evolved_latents = model_training.iterate_time_emulator_twice(time_emulator, initial_for_te.to(device), delta_t, device, dt_min = 1e1, dt_max = 1e8)
# Decode the evolved abundances
evolved_abundances = decoder(evolved_latents)

# Calculate errors
loss_function = model_training.ReconstructionLoss()
# Arrays to hold timestep, error size, parameter values
timestep = np.zeros(shape = len(delta_t))
errors = np.zeros(shape = len(delta_t))
# Loop through rows 
for index in range(len(delta_t)):
    timestep[index] = delta_t[index]
    errors[index] = loss_function(evolved_abundances[index], final_features[index].to(device))
# Now get parameter values
temps = all_initial_data['T_gas'] # Gas temperature (K)
dens = all_initial_data['n_gas'] # Gas density (cm^-3)
rfs = all_initial_data['G0_UV'] # Radiation field strength (unitless)
cts = all_initial_data['cell_thickness_pc'] # Cell thickness (pc)

# By inspection, no hexbins have counts above 1000
count_norm = LogNorm(vmin = 1e0, vmax = 1e5)
# Hexagonal 2d histogram of timestep, error
fig, ax = plt.subplots(nrows = 2, ncols = 3, sharex = 'all', sharey = 'none', layout = 'constrained', figsize = (11, 6))
te = ax[0, 0].hexbin(x = errors, y = timestep, norm = count_norm, mincnt = 1,  
                     xscale = 'log', yscale = 'log', gridsize = 20, # Use log scale on both axes
                     cmap = 'viridis')
# Label axes
ax[0, 0].set_ylabel(r'Timestep $\Delta t \, [\mathrm{yr}]$')
# Repeat for additional figures
# Hexagonal 2d histogram of temperature, error
te = ax[0, 1].hexbin(x = errors, y = temps, norm = count_norm, mincnt = 1,  
                     xscale = 'log', yscale = 'log', gridsize = 20,  # Use log scale on both axes
                     cmap = 'viridis')
# Label axes
ax[0, 1].set_ylabel(r'$T_\mathrm{gas} \, [\mathrm{K}]$')
# Hexagonal 2d histogram of density, error
te = ax[0, 2].hexbin(x = errors, y = dens, norm = count_norm, mincnt = 1,  
                     xscale = 'log', yscale = 'log', gridsize = 20, # Use log scale on both axes
                     cmap = 'viridis')
fig.colorbar(te, ax = ax[0, 2], label = 'Number of test points')
# Label axes
ax[0, 2].set_ylabel(r'$n_\mathrm{gas} \, [\mathrm{cm}^{-3}]$')
# Hexagonal 2d histogram of radiation field strength, error
te = ax[1, 0].hexbin(x = errors, y = rfs, norm = count_norm, mincnt = 1,  
                     xscale = 'log', yscale = 'log', gridsize = 20, # Use log scale on both axes
                     cmap = 'viridis')
# Label axes
ax[1, 0].set_xlabel(r'Reconstruction loss $\mathcal{L}$')
ax[1, 0].set_ylabel(r'$G_{0,\,\mathrm{UV}}$')
# Hexagonal 2d histogram of temperature, error
te = ax[1, 1].hexbin(x = errors, y = cts, norm = count_norm, mincnt = 1,  
                     xscale = 'log', yscale = 'log', gridsize = 20, # Use log scale on both axes
                     cmap = 'viridis')
# Label axes
ax[1, 1].set_xlabel(r'Reconstruction loss $\mathcal{L}$')
ax[1, 1].set_ylabel(r'$L_\mathrm{gas} \, [\mathrm{pc}]$')
# 1d histogram of errors
error_bins = np.logspace(np.log10(min(errors)), np.log10(max(errors)), 20)
ax[1, 2].hist(errors, bins = error_bins)
ax[1, 2].set_xscale('log')
ax[1, 2].set_yscale('log')
ax[1, 2].set_xlabel(r'Reconstruction loss $\mathcal{L}$')
ax[1, 2].set_ylabel(r'Number of test points')
fig.savefig('emulator_error_distribution.pdf', bbox_inches = 'tight')
