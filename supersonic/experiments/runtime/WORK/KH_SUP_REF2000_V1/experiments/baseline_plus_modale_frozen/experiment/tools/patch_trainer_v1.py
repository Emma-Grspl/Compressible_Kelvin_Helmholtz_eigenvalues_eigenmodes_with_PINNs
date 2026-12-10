"""Strict surgical patch of baseline trainer (SHA-pinned), never edit it in place."""
from __future__ import annotations
import ast,hashlib
from pathlib import Path

FROZEN_TRAINER_SHA='03a10f13c77fbdb18487eddd56a639ccfc1cf4cb919d686e67b2de4f43d216b9'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def patch(source):
    if sha(source)!=FROZEN_TRAINER_SHA:
        raise RuntimeError('Not the exact frozen baseline trainer')
    txt=Path(source).read_text()
    def replace_once(old,new):
        nonlocal txt
        if txt.count(old)!=1:
            raise RuntimeError(f'Expected one exact patch target, found {txt.count(old)}: {old[:90]!r}')
        txt=txt.replace(old,new,1)

    replace_once('from scripts.pinn_supersonic.train_local_supersonic_kappa_q_logamp import (',
        'from scripts.pinn_supersonic.modal_n76_supervision_v1 import (\n'
        '    load_all_modal_targets, compute_modal_supervision,\n)\n\n'
        'from scripts.pinn_supersonic.train_local_supersonic_kappa_q_logamp import (')
    old='''    try:
        torch_generator = (
            torch.Generator(
                device=device
            )
        )'''
    new='''    # B: the only additional dataset; spectral targets and seed remain unchanged.
    modal_supervision_targets = load_all_modal_targets(
        config, frame, model, device
    )
    if set(modal_supervision_targets) != set(train_machs):
        raise RuntimeError('Modal reference Mach set differs from spectral training set')

'''+old
    replace_once(old,new)
    # After physics loss is computed at the sampled physics Mach, add deterministic
    # supervision at the nearest *historical training* Mach; do not touch RNGs.
    old='''            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite modal "
                    f"loss at step {step}."
                )'''
    new='''            # Only new experimental loss; physics Mach RNG remains untouched.
            supervised_mach = min(train_machs, key=lambda m: (abs(m-mach),m))
            model.set_mach_context(supervised_mach)
            new_modal_loss, modal_log = compute_modal_supervision(
                model, modal_supervision_targets[supervised_mach],
                config['loss_weights'],
            )
            loss = loss + new_modal_loss
            values.update(modal_log)
            values['loss'] = float(loss.detach())
            values['direct_modal_supervision'] = float(new_modal_loss.detach())

'''+old
    replace_once(old,new)
    old='''            values["spectral"] = float(
                loss_spectral.detach()
            )

            values["loss"] = float(
                loss.detach()
            )'''
    new='''            # Same anchor Mach already selected by the original trainer;
            # no new RNG draws and no change to spectrum/physics sampling.
            new_modal_loss, modal_log = compute_modal_supervision(
                model, modal_supervision_targets[anchor_mach],
                config['loss_weights'],
            )
            loss = loss + new_modal_loss
            values.update(modal_log)
            values['direct_modal_supervision'] = float(new_modal_loss.detach())

'''+old
    replace_once(old,new)
    if txt.count('modal_targets=None')!=2 or txt.count('include_modal=False')!=2:
        raise RuntimeError('Historical local physics loss calls unexpectedly changed')
    ast.parse(txt)
    return txt
