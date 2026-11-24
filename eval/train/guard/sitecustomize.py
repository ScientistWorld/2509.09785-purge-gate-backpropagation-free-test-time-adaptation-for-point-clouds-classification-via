"""Imported automatically by every Python process a method starts under the evaluator
(the evaluator prepends this directory to PYTHONPATH).

Gym constraint: no backpropagation on target data. Tensor.backward, torch.autograd.backward
and torch.autograd.grad raise, so a method that tries to backpropagate crashes and is scored
as failed.
"""


def _install() -> None:
    try:
        import torch
    except Exception:
        return

    def _blocked(*args, **kwargs):
        raise RuntimeError(
            "gym constraint violated: backpropagation is not allowed at test time "
            "(Tensor.backward / torch.autograd.grad are disabled by the evaluator)"
        )

    torch.autograd.backward = _blocked
    torch.autograd.grad = _blocked
    torch.Tensor.backward = _blocked


_install()
