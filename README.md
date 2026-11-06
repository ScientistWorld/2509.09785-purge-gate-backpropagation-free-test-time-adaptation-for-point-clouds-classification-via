# Purge-Gate: Backpropagation-Free Test-Time Adaptation for Point Clouds Classification via Token Purging

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.09785"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.09785-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.09785](https://arxiv.org/abs/2509.09785) |
|:---|:---|

## Summary

Purge-Gate is a backpropagation-free test-time adaptation method for point-cloud classification. It improves robustness by removing tokens that appear highly shifted before they enter transformer attention, avoiding target-label use and target-time optimization.

## Run it

```bash
pip install sciworld
sw research 2509.09785 --mode innovate --agent claude-code
sw evaluate 2509.09785
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

