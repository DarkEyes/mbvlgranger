"""Recover and verify the 90 frozen realizations before running any regression."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN = ROOT / 'gg_component_validation/b_synthetic'
sys.path[:0] = [str(FROZEN), str(FROZEN.parent)]
from generator import CONFIG, INDEX, OPPOSITE, array_digest, delayed, packets
from run import design_inputs


def recover(record):
    x_rng, donor_rng, x_alt_rng, y_alt_rng, noise_rng = (
        np.random.default_rng(seed) for seed in np.random.SeedSequence(record.seed).spawn(5)
    )
    sb, tb = record.profile_source, record.profile_target
    x_main, x_centers = packets(x_rng, sb)
    donor, donor_centers = (
        packets(donor_rng, sb) if record.cohort == 'independent' else (x_main, x_centers)
    )
    y_main, mapping, active = delayed(donor, donor_centers, sb, tb)
    x_other, x_other_centers = packets(x_alt_rng, OPPOSITE[sb])
    y_other, y_other_centers = packets(y_alt_rng, OPPOSITE[tb])
    amplitude = CONFIG['opposite_band_background_amplitude']
    x_noise, y_noise = noise_rng.normal(0, CONFIG['independent_white_noise_sd'], (2, len(INDEX)))
    x_nuisance, y_nuisance = amplitude*x_other+x_noise, amplitude*y_other+y_noise
    frozen_fields = dict(x=x_main+x_nuisance, y=y_main+y_nuisance, x_main=x_main, y_main=y_main,
                         x_nuisance=x_nuisance, y_nuisance=y_nuisance, active=active, mapping=mapping,
                         x_centers=x_centers, donor_centers=donor_centers)
    width = CONFIG['source_packet_half_width_samples'][sb]
    x_active = np.any(abs(INDEX[:, None] - x_centers) < width, axis=1)
    extra = dict(donor=donor, x_other=x_other, y_other=y_other,
                 x_nuisance_packet=amplitude*x_other, y_nuisance_packet=amplitude*y_other,
                 x_noise=x_noise, y_noise=y_noise, x_active=x_active,
                 x_other_centers=x_other_centers, y_other_centers=y_other_centers)
    for name, mask in [('x', x_active), ('y', active)]:
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        extra[f'{name}_active_intervals'] = edges.reshape(-1, 2)
    return frozen_fields, extra


def main():
    out = HERE / 'components'
    out.mkdir(exist_ok=True)
    evidence = HERE / 'provenance'
    evidence.mkdir(exist_ok=True)
    status_file = evidence / 'reconstruction.json'
    status_file.write_text(json.dumps({'status': 'started'})+'\n')
    phase = 'pre-fit design'
    try:
        design_inputs()
        rows = []
        for record in pd.read_csv(FROZEN / 'input_fingerprints.csv').itertuples(index=False):
            phase = record.case_id
            fields, extra = recover(record)
            rebuilt = array_digest(fields)
            with np.load(FROZEN / 'inputs' / f'{phase}.npz', allow_pickle=False) as old:
                archived = array_digest(dict(old))
            if not rebuilt == archived == record.input_sha256:
                raise ValueError(f'Input fingerprint mismatch in {phase}: {rebuilt}, {archived}, {record.input_sha256}')
            np.savez_compressed(out / f'{phase}.npz', **fields, **extra)
            rows.append(dict(case_id=phase, frozen_input_sha256=archived, reconstructed_input_sha256=rebuilt,
                             x_sha256=array_digest({'x': fields['x']}),
                             y_sha256=array_digest({'y': fields['y']}),
                             complete_component_sha256=array_digest(fields | extra)))
        assert len(rows) == 90 and len({row['case_id'] for row in rows}) == 90
    except Exception as error:
        status_file.write_text(json.dumps(dict(status='failed', phase=phase, error=str(error)), indent=2)+'\n')
        raise
    pd.DataFrame(rows).to_csv(evidence / 'input_verification.csv', index=False)
    status_file.write_text(json.dumps(dict(status='passed', cases=len(rows), frozen_fields=len(fields)), indent=2)+'\n')
    print('Verified all 90 regenerated and archived inputs against the pre-fit SHA-256 inventory.')


if __name__ == '__main__':
    main()
