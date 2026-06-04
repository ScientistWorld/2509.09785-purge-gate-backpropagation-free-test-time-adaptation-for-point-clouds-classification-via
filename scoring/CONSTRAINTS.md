# Constraints

Future methods must use the same procedural data generator and train/test splits unless explicitly adding a separate experiment.

Do not use target labels for model selection, training, or adaptation. Do not backpropagate on target samples for methods compared as backpropagation-free. Comparisons should keep the compact benchmark's classifier capacity, source training data, target data, and prediction artifact format fixed unless a new experiment explicitly documents a resource change.

Evaluation must score artifacts written by the method, not regenerate predictions inside `eval/`.
