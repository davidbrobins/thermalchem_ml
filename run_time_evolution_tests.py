# Script to run time evolution tests
# Usage python run_time_evolution_tests.py tests_dir/ models_dir/

import sys # Command line arguments
import time_evolution_test_tools # functions to run tests
import matplotlib.pyplot as plt # plotting

# Unpack command line arguments
# Name of this file, path location of data, model properties
(pyfilename, samples_dir, models_dir) = sys.argv 

# Read in optimal models
encoder, decoder, time_emulator = time_evolution_test_tools.load_optimal_models(model_path = models_dir)

# Test with high RF (low density and cell thickness for low attenuation)
high_rf_results = time_evolution_test_tools.constant_params_test(T_gas = 3e1, n_gas = 3e1,
                                                                 G0_UV = 3e2, cell_thickness = 5.1e-1, end_time = 1e7,
                                                                 save_path = samples_dir, run_name = 'high_rf',
                                                                 encoder = encoder, decoder = decoder,
                                                                 time_emulator = time_emulator, to_plot = True)

# Test with low RF (high density and cell thickness for high attenuation)
low_rf_results = time_evolution_test_tools.constant_params_test(T_gas = 3e3, n_gas = 3e5,
                                                                G0_UV = 3e-1, cell_thickness = 5.1e0, end_time = 1e7,
                                                                save_path = samples_dir, run_name = 'low_rf',
                                                                encoder = encoder, decoder = decoder,
                                                                time_emulator = time_emulator, to_plot = True)

# Test with high n, low T 
cold_dense_results = time_evolution_test_tools.constant_params_test(T_gas = 3e1, n_gas = 3e5,
                                                                    G0_UV = 3e-1, cell_thickness = 5.1e-2, end_time = 1e7,
                                                                    save_path = samples_dir, run_name = 'cold_dense',
                                                                    encoder = encoder, decoder = decoder,
                                                                    time_emulator = time_emulator, to_plot = True)

# Test with low n, high T
hot_diffuse_results = time_evolution_test_tools.constant_params_test(T_gas = 3e3, n_gas = 3e1, 
                                                                     G0_UV = 3e1, cell_thickness = 5.1e1, end_time = 1e7,
                                                                     save_path = samples_dir, run_name = 'hot_diffuse',
                                                                     encoder = encoder, decoder = decoder,
                                                                     time_emulator = time_emulator, to_plot = True)

fig, ax = plt.subplots(nrows = 2, ncols = 1, sharex = True, figsize = (11, 8), layout = 'constrained')
ax[0].plot(high_rf_results[1], high_rf_results[2], linestyle = 'solid', color = 'darkorange', label = 'high_rf')
ax[0].plot(low_rf_results[1], low_rf_results[2], linestyle = 'dashed', color = 'steelblue', label = 'low_rf')
ax[0].plot(cold_dense_results[1], cold_dense_results[2], linestyle = 'dotted', color = 'green', label = 'cold_dense')
ax[0].plot(hot_diffuse_results[1], hot_diffuse_results[2], linestyle = 'dashdot', color = 'purple', label = 'hot_diffuse')
ax[0].set_yscale('log')
ax[0].set_ylabel(r'Reconstruction loss $\mathcal{L}$')
ax[0].legend()
ax[1].plot(high_rf_results[1], high_rf_results[3], label = 'Emulator', linestyle = 'solid', color = 'darkorange', linewidth = 3)
ax[1].hlines(y = high_rf_results[0], xmin = high_rf_results[1][0], xmax = high_rf_results[1][-1], label = 'chempl', linestyle = 'solid', color = 'darkorange')
ax[1].plot(low_rf_results[1], low_rf_results[3], linestyle = 'dashed', color = 'steelblue', linewidth = 3)
ax[1].hlines(y = low_rf_results[0], xmin = low_rf_results[1][0], xmax = low_rf_results[1][-1], linestyle = 'dashed', color = 'steelblue')
ax[1].plot(cold_dense_results[1], cold_dense_results[3], linestyle = 'dotted', color = 'green', linewidth = 3)
ax[1].hlines(y = cold_dense_results[0], xmin = cold_dense_results[1][0], xmax = cold_dense_results[1][-1], linestyle = 'dotted', color = 'green')
ax[1].plot(hot_diffuse_results[1], hot_diffuse_results[3], linestyle = 'dashdot', color = 'purple', linewidth = 3)
ax[1].hlines(y = hot_diffuse_results[0], xmin = hot_diffuse_results[1][0], xmax = hot_diffuse_results[1][-1], linestyle = 'dashdot', color = 'purple')
ax[1].set_xscale('log')
ax[1].set_yscale('log')
ax[1].set_xlabel('Number of emulator timesteps')
ax[1].set_ylabel('Evaluation time [s]')
ax[1].legend(loc = 4)
fig.savefig('constant_params_test.pdf', bbox_inches = 'tight')
plt.close(fig)

# Test compressing high_rf case above by a factor of 10 in temp and density
sudden_compression_results = time_evolution_test_tools.sudden_change_test(first_T_gas = 3e1, second_T_gas = 3e2,
                                                                          first_n_gas = 3e1, second_n_gas = 3e2,
                                                                          first_G0_UV = 3e2, second_G0_UV = 3e2,
                                                                          first_cell_thickness = 5.1e-1, second_cell_thickness = 5.1e-1,
                                                                          end_time = 1e7, save_path = samples_dir,
                                                                          run_name = 'sudden_compression', encoder = encoder,
                                                                          decoder = decoder, time_emulator = time_emulator, to_plot = True)

# Test suddenly increasing the RF in the cold_dense case by a factor of 100
sudden_rf_results = time_evolution_test_tools.sudden_change_test(first_T_gas = 3e1, second_T_gas = 3e1,
                                                                 first_n_gas = 3e5, second_n_gas = 3e5,
                                                                 first_G0_UV = 3e-1, second_G0_UV = 3e1,
                                                                 first_cell_thickness = 5.1e-2, second_cell_thickness = 5.1e-2,
                                                                 end_time = 1e7, save_path = samples_dir,
                                                                 run_name = 'sudden_rf', encoder = encoder,
                                                                 decoder = decoder, time_emulator = time_emulator, to_plot = True)

fig, ax = plt.subplots(nrows = 2, ncols = 1, sharex = True, figsize = (11, 8), layout = 'constrained')
ax[0].plot(sudden_compression_results[1], sudden_compression_results[2], linestyle = 'solid', color = 'darkorange', label = 'sudden_compression')
ax[0].plot(sudden_rf_results[1], sudden_rf_results[2], linestyle = 'dashed', color = 'steelblue', label = 'sudden_rf')
ax[0].set_yscale('log')
ax[0].set_ylabel(r'Reconstruction loss $\mathcal{L}$')
ax[0].legend()
ax[1].plot(sudden_compression_results[1], sudden_compression_results[3], label = 'Emulator', linestyle = 'solid', color = 'darkorange', linewidth = 3)
ax[1].hlines(y = sudden_compression_results[0], xmin = sudden_compression_results[1][0], xmax = sudden_compression_results[1][-1], label = 'chempl', linestyle = 'solid', color = 'darkorange')
ax[1].plot(sudden_rf_results[1], sudden_rf_results[3], linestyle = 'dashed', color = 'steelblue', linewidth = 3)
ax[1].hlines(y = sudden_rf_results[0], xmin = sudden_rf_results[1][0], xmax = sudden_rf_results[1][-1], linestyle = 'dashed', color = 'steelblue')
ax[1].set_xscale('log')
ax[1].set_yscale('log')
ax[1].set_xlabel('Number of emulator timesteps')
ax[1].set_ylabel('Evaluation time [s]')
ax[1].legend(loc = 4)
fig.savefig('sudden_param_change_test.pdf', bbox_inches = 'tight')
plt.close(fig)

