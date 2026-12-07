"""Full-batch gradient descent for the two-layer network."""
import copy

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, x, y):
    """Return (loss, accuracy) on (x, y) without building a graph."""
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, acc


def train(model, x_train, y_train, lr=0.1, steps=2000,
          x_test=None, y_test=None, log_every=50, snapshot_steps=()):
    """
    Full-batch GD: every step uses the WHOLE training set.

    Returns
      history:   dict of lists, one entry every `log_every` steps
      snapshots: {step: state_dict} saved at the steps in `snapshot_steps`
                 (later we compute the Hessian at each snapshot)
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    history = {"step": [], "train_loss": [], "train_acc": [],
               "test_loss": [], "test_acc": []}
    snapshots = {}
    snapshot_steps = set(snapshot_steps)

    for step in range(steps + 1):          # +1 so that the final step is logged
        if step in snapshot_steps:
            snapshots[step] = copy.deepcopy(model.state_dict())

        if step % log_every == 0:
            tr_loss, tr_acc = evaluate(model, x_train, y_train)
            history["step"].append(step)
            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)
            if x_test is not None:
                te_loss, te_acc = evaluate(model, x_test, y_test)
                history["test_loss"].append(te_loss)
                history["test_acc"].append(te_acc)

        if step == steps:
            break

        optimizer.zero_grad()                              # 1. clear old gradients
        loss = F.cross_entropy(model(x_train), y_train)    # 2. forward
        loss.backward()                                    # 3. backward
        optimizer.step()                                   # 4. theta <- theta - lr * grad

        if not torch.isfinite(loss):
            raise RuntimeError(f"loss diverged at step {step} (lr={lr} too large?)")

    return history, snapshots
