void ExactSplit(
    unsigned int* h_sorted_indices,  // [num_proj * num_rows]
    const unsigned int* h_labels,          // [num_proj * num_rows]
    float* h_best_gain, // [num_proj], initial best gain values
    int* h_best_split,
    float* h_best_threshold,
    int* best_proj,
    const int num_rows,
    const int num_proj,
    float* d_proj_values,  // [num_proj * num_rows]
    const int comp_method
    );