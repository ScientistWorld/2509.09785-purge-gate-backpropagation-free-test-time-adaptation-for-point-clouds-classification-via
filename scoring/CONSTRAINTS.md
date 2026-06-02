# Constraints

Future methods must use the same procedural data generator and train/test splits unless explicitly adding a separate experiment.

Do not use target labels for model selection, training, or adaptation. Do not backpropagate on target samples for methods compared as backpropagation-free. The source-only baseline and PG methods use the same model architecture and training budget in the compact benchmark.

Evaluation must score artifacts written by the method, not regenerate predictions inside `eval/`.
