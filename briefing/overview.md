# Overview

Purge-Gate is a backpropagation-free test-time adaptation method for point-cloud classification. It improves robustness by removing tokens that appear highly shifted before they enter transformer attention, avoiding target-label use and target-time optimization.

This workspace packages a compact, deterministic reproduction benchmark. It trains a point-cloud transformer on clean procedural shapes, evaluates corrupted target clouds, and compares source-only inference with source-prototype and source-free Purge-Gate.

Final compact results reach `core_claim_plus`: PG-SP improves the background-cluster target by 9.375 accuracy points, and PG-SF improves the partial-dropout target by 6.5625 points, both without test-time backpropagation.
