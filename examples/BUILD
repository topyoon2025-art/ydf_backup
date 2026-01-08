load("@rules_cuda//cuda:defs.bzl", "cuda_library")
load("@rules_cc//cc:defs.bzl",   "cc_library")

package(
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

# cuda_library(
#     name = "exactwidthhistogram",
#     srcs = ["exactwidthhistogram.cu"],
#     hdrs = ["exactwidthhistogram.hpp"],
#     includes = ["."],
#     deps = [
#         "@com_google_absl//absl/status:statusor",
#         "@com_google_absl//absl/status:status",
#         "@com_google_absl//absl/log",
#         "@com_google_absl//absl/types:span",
#     ],
#     visibility = ["//visibility:public"],
# )

cc_binary(
    name = "train_oblique_forest",
    srcs = ["train_oblique_forest.cc"],

    deps = [
        # "//examples:exactwidthhistogram",
        "//yggdrasil_decision_forests/dataset:vertical_dataset_io",
        "//yggdrasil_decision_forests/learner/random_forest:random_forest",
        "//yggdrasil_decision_forests/learner:learner_library",

        "//yggdrasil_decision_forests/model/random_forest:random_forest",
        "//yggdrasil_decision_forests/model:model_library",

        "//yggdrasil_decision_forests/dataset:data_spec",
        "//yggdrasil_decision_forests/dataset:csv_example_reader",
        "//yggdrasil_decision_forests/utils:logging",
        "//yggdrasil_decision_forests/utils:distribution",
        "@com_google_absl//absl/log",

        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        
    ],
    #linkopts = ["-lcudart", "-L/usr/local/cuda-12.9/lib64", "-lcublas"],
    features = ["c++17"],
)
