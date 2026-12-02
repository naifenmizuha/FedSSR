"""Client-level Aion numerical simulation with one honest server."""
import json
import math
from pathlib import Path

import torch
from loguru import logger

from ..aggregation import aggregate
from ..attack import attack


def validate_aion_config(config):
    if config.method != 'baseline' or config.n_server != 1 or config.m_server != 0:
        raise ValueError('Aion requires method=baseline and one honest server')
    if config.n_client < 1 or not 0 <= config.m_client < config.n_client:
        raise ValueError('Aion requires 0 <= m_client < n_client')
    if config.n_round < 1 or config.n_epoch < 1:
        raise ValueError('Aion requires positive n_round and n_epoch')
    if config.selection_fraction != 1:
        raise ValueError('Aion handler currently requires selection_fraction=1')
    for field in ('aion_initial_bound', 'aion_initial_linf'):
        value = getattr(config, field)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{field} must be finite and positive')
    if not 0 < config.aion_beta < 1:
        raise ValueError('aion_beta must be in (0, 1)')
    if type(config.aion_hmax) is not int or not 1 <= config.aion_hmax <= 2**53 - 1:
        raise ValueError('aion_hmax must be an integer in [1, 2**53-1]')
    if type(config.aion_decimal_places) is not int or not 0 <= config.aion_decimal_places <= 12:
        raise ValueError('aion_decimal_places must be an integer in [0, 12]')


class AionHandler:
    def __init__(self, experiment):
        self.exp = experiment
        self.state = {}
        self.detection_path = Path(experiment.output_file).with_suffix('.detection.jsonl')
        # Mask draws must not consume the training/dropout/shuffle RNG stream.
        self.generator = torch.Generator(device=experiment.clients[0].state.device)
        if experiment.config.seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(experiment.config.seed)

    def run_round(self, r):
        exp, config = self.exp, self.exp.config
        logger.info('Round {}: Aion training all {} clients', r, exp.n_client)
        for client in exp.clients:
            client.local_train(exp.n_epoch)
        updates = torch.stack([client.get_grad() for client in exp.clients])
        updates = attack(updates, exp.attack, exp.m_client, exp.n_client)
        # Only ||x_0||_inf is used by MGF. This configured reference avoids using
        # attacker labels or a potentially poisoned first-round mean to set it.
        initial = (torch.full_like(updates[0], config.aion_initial_linf)
                   if not self.state else None)
        update = aggregate(
            updates, 'aion', state=self.state, reduction='mean',
            initial_bound=config.aion_initial_bound, initial_gradient=initial,
            beta=config.aion_beta, hmax=config.aion_hmax,
            decimal_places=config.aion_decimal_places, generator=self.generator,
        )
        excluded = torch.where(~self.state['keep'])[0].cpu().tolist()
        logger.info('Aion round {}: bound={}, alpha={}, retained={}, excluded={}',
                    r + 1, self.state['bound'], self.state['alpha'],
                    self.state['accepted_count'], excluded)
        for client in exp.clients:
            client.set_grad(update)
        loss, acc = exp.clients[-1].test()
        logger.success('Round {}: Loss: {:.4f}, Acc: {:.2f}!', r, loss, acc * 100)
        record = {
            'round': r + 1, 'bound': self.state['bound'], 'alpha': self.state['alpha'],
            'mask_linf': self.state['mask_linf'], 'gradient_norm': self.state['gradient_norm'],
            'score': self.state['score_history'][-1],
            'accepted_count': self.state['accepted_count'], 'excluded_clients': excluded,
            'masked_norms': [v if math.isfinite(v) else None
                             for v in self.state['norms'].cpu().tolist()],
        }
        # IDs are input row/client indices; no ground-truth attack labels are
        # passed to the detector or used to compute its bound.
        with self.detection_path.open('w' if r == 0 else 'a') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        return loss, acc
