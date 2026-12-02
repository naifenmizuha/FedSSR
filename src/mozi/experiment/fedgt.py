"""Single honest-server integration of FedGT-n_hat_m into the simulator."""
from copy import copy, deepcopy
from math import prod

import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader, Subset, TensorDataset

from ..aggregation import aggregate
from ..attack import attack


class FedGTHandler:
    def __init__(self, experiment):
        self.exp = experiment
        self.state = {}
        self.client_order = None
        if experiment.config.fedgt_shuffle_assignment:
            rng = np.random.default_rng(experiment.config.seed)
            self.client_order = rng.permutation(experiment.n_client)
        self.model = deepcopy(experiment.clients[0].model)
        client = experiment.clients[0]
        self.client_weights = client.state.new_tensor([len(part) for part in experiment.train_subsets])
        self.variance_slices = []
        offset = 0
        for key, shape in client.shapes.items():
            if not shape:
                continue  # Scalar buffers are not included in the flattened update.
            end = offset + prod(shape)
            if key.rsplit(".", 1)[-1] == "running_var":
                self.variance_slices.append(slice(offset, end))
            offset = end
        linear_names = [name for name, module in self.model.named_modules()
                        if isinstance(module, torch.nn.Linear)]
        if not linear_names:
            raise ValueError("FedGT requires a final torch.nn.Linear classification layer")
        self.feature_key = f"{linear_names[-1]}.weight" if linear_names[-1] else "weight"
        self.n_classes = self.model.get_submodule(linear_names[-1]).out_features

        # Use held-out TRAINING indices with deterministic evaluation transforms.
        # Materialize once so every pool is tested on exactly the same images.
        dataset = copy(experiment.root_subset.dataset)
        test_dataset = experiment.test_set
        if hasattr(dataset, "cifar100"):
            dataset.cifar100 = copy(dataset.cifar100)
            dataset.cifar100.transform = test_dataset.cifar100.transform
        elif hasattr(dataset, "transform") and hasattr(test_dataset, "transform"):
            dataset.transform = test_dataset.transform
        samples = list(Subset(dataset, experiment.root_subset.indices))
        xs, ys = zip(*samples)
        self.validation = DataLoader(
            TensorDataset(torch.stack(xs), torch.as_tensor(ys, dtype=torch.long)),
            batch_size=experiment.config.batch_size, shuffle=False,
        )

    @torch.no_grad()
    def evaluate_group(self, update):
        client = self.exp.clients[0]
        weights = client.unflat(self.valid_model_state(update), client.shapes)
        # Preserve scalar state buffers omitted by Trainer.flat (e.g. BN counters).
        state = self.model.state_dict()
        state.update(weights)
        self.model.load_state_dict(state)
        self.model.eval()
        correct = torch.zeros(self.n_classes, device=client.device)
        total = torch.zeros_like(correct)
        for x, y in self.validation:
            x, y = x.to(client.device), y.to(client.device)
            hits = self.model(x).argmax(1) == y
            total += torch.bincount(y, minlength=len(total))
            correct += torch.bincount(y[hits], minlength=len(correct))
        features = weights[self.feature_key].flatten().detach().cpu().numpy()
        # The reference uses macro recall. Random small validation sets can
        # omit classes, so only classes present in the set contribute.
        present = total > 0
        return (correct[present] / total[present]).mean().item(), features

    def valid_model_state(self, update):
        weights = self.exp.clients[0].state + update
        # Full-state poisoning can produce negative BatchNorm variances.
        # Project those buffers before evaluating or broadcasting the model.
        for entries in self.variance_slices:
            weights[entries].clamp_(min=0)
        return weights

    def run_round(self, r, *, include_top5=False):
        exp = self.exp
        keep = self.state.get("keep", np.ones(exp.n_client, dtype=bool))
        logger.info("Round {}: FedGT training {} retained clients", r, int(keep.sum()))
        for i, client in enumerate(exp.clients):
            if keep[i]:
                client.local_train(exp.n_epoch)
        updates = torch.stack([client.get_grad() for client in exp.clients])
        updates = attack(updates, exp.attack, exp.m_client, exp.n_client)
        if r + 1 < exp.config.fedgt_test_round:
            update = (self.client_weights / self.client_weights.sum()) @ updates
        else:
            update = aggregate(
                updates, "fedgt", evaluate_group=self.evaluate_group, state=self.state,
                crossover=exp.config.fedgt_crossover,
                silhouette_threshold=exp.config.fedgt_silhouette_threshold,
                client_order=self.client_order,
                client_weights=self.client_weights,
            )
        if self.variance_slices:
            update = self.valid_model_state(update) - exp.clients[0].state
        for client in exp.clients:
            client.set_grad(update)
        metrics = exp.clients[-1].test(include_top5=include_top5)
        loss, acc = metrics[:2]
        logger.success("Round {}: Loss: {:.4f}, Acc: {:.2f}!", r, loss, acc * 100)
        return metrics
