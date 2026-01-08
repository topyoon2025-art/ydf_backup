void EqualWidthHistogram (const float* __restrict__ d_col_add_projected, //attributes
                            const unsigned int* __restrict__ selected_examples, //selected examples
                            const unsigned int* __restrict__ d_global_labels_data,
                            float** d_min_vals,
                            float** d_max_vals,
                            float** d_bin_widths,
                            int** h_hist0,
                            int** h_hist1,
                            int** h_hist2,
                            const int num_rows, //selected_examples.size()
                            const int num_bins,
                            const int num_proj
                            );
                    
void EqualWidthSplit (const int* d_hist_class0,
                    const int* d_hist_class1,
                    const int* d_hist_class2,
                    const float* d_min_vals,
                    const float* d_bin_widths,
                    const int num_proj,
                    const int num_bins,
                    const int num_rows,
                    int* best_proj,
                    int* best_bin_out,
                    float* best_gain_out,
                    float* best_threshold_out,
                    int* num_pos_examples_out,
                    double& elapsed_ms,
                    bool verbose,
                    int comp_method
                    );