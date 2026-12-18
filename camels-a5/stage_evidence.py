"""Copy the approved evidence into a stand-alone A5 replay directory."""
import argparse
from hashlib import sha256, file_digest
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    args = parser.parse_args()
    root = args.workspace.resolve()
    here = Path(__file__).resolve().parent
    target = here / 'evidence'
    target.mkdir()
    records = []

    def write(dest, data, source):
        directory = target / dest
        directory.parent.mkdir(parents=True, exist_ok=True)
        directory.write_bytes(data)
        records.append((dest, sha256(data).hexdigest(), source))

    sealed = 'research/frozen/CAMELS_final_results_review.zip'
    with (root / sealed).open('rb') as stream:
        archive_digest = file_digest(stream, 'sha256').hexdigest()
    with ZipFile(root / sealed) as archive:
        sums = {line.split(maxsplit=1)[1]: line.split(maxsplit=1)[0]
                for line in archive.read('SHA256SUMS').decode().splitlines() if line}
        members = ['cohort.csv', 'config.json', 'protocol.md', 'protocol_addendum.md',
                   'protocol_sha256.txt', 'protocol_addendum_sha256.txt',
                   'provenance/basin_eligibility.csv', 'provenance/implementation_probe.json',
                   'provenance/literature.md', 'results/fits.csv', 'results/ccf.csv',
                   'results/references.csv', 'results/decisions.csv', 'results/benchmark_decisions.csv',
                   'results/benchmark_detection_summary.csv', 'results/timing_comparisons.csv',
                   'results/findings.md', 'results/gg_summary.csv']
        members += [name for name in archive.namelist() if (
            name.startswith('results/trajectories/') and name.endswith('.npz') or
            name.startswith('results/gg/') and name.endswith('_spectrum.csv'))]
        for member in members:
            data = archive.read(member)
            assert sha256(data).hexdigest() == sums[member], member
            write(f'camels/{member}', data, f'{sealed}#{member}')
    for line in (target / 'camels/protocol_sha256.txt').read_text().splitlines() + (
            target / 'camels/protocol_addendum_sha256.txt').read_text().splitlines():
        digest, file = line.split()
        assert sha256((target / 'camels' / file).read_bytes()).hexdigest() == digest

    gg = 'gg_component_validation'
    failure = 'cross_band_failure_diagnostics'
    local = {
        'sources/preexecution_review.md': 'real_world_camels/review/camels_protocol.md',
        'sources/preexecution_findings.md': 'real_world_camels/review/findings.md',
        'gg/methodology.md': f'{gg}/a_gg/methodology.md',
        'gg/camels_band_results.csv': f'{gg}/a_gg/camels_band_results.csv',
        'gg/synthetic_band_results.csv': f'{gg}/a_gg/synthetic_band_results.csv',
        'gg/synthetic_threshold_free.csv': f'{gg}/a_gg/synthetic_threshold_free.csv',
        'gg/native_spectrum_parity.csv': f'{gg}/a_gg/native_spectrum_parity.csv',
        'component_pairs/camels_fits.csv': f'{gg}/c_camels/fits.csv',
        'component_pairs/camels_summary.csv': f'{gg}/c_camels/component_summary.csv',
        'component_pairs/controlled_fits.csv': f'{gg}/b_synthetic/fits.csv',
        'component_pairs/controlled_config.json': f'{gg}/b_synthetic/config.json',
        'component_pairs/controlled_acceptance.csv': f'{gg}/b_synthetic/intended_pair_acceptance.csv',
        'component_pairs/controlled_input_fingerprints.csv': f'{gg}/b_synthetic/input_fingerprints.csv',
        'camels/p4_and_p5b.json': f'{gg}/c_camels/frozen_predictions/p4_and_p5b.json',
        'failure/protocol.json': f'{failure}/protocol.json',
        'failure/component_fits.csv': f'{failure}/01_components/pairs.csv',
        'failure/profile_fits.csv': f'{failure}/02_filter_order/profile_pairs.csv',
        'failure/common_row_fits.csv': f'{failure}/02_filter_order/same_row_refits.csv',
        'failure/matrix_confirmation.csv': f'{failure}/02_filter_order/matrix_confirmation.csv',
        'failure/alignment_fits.csv': f'{failure}/03_alignment_regression/pairs.csv',
        'failure/alignment_audit.csv': f'{failure}/03_alignment_regression/alignment_audit.csv',
        'failure/filter_settings.json': f'{failure}/02_filter_order/filter_settings.json',
        'failure/input_verification.csv': f'{failure}/provenance/input_verification.csv',
        'failure/summary.md': f'{failure}/report.md',
    }
    for gauge in sorted((target / 'camels/results/trajectories').glob('*.npz')):
        local[f'gg/curves/{gauge.stem}.csv.gz'] = f'{gg}/a_gg/curves/{gauge.stem}.csv.gz'
    for dest, source in local.items():
        write(dest, (root / source).read_bytes(), source)
    for title, x in [('SHA256SUMS', [f'{digest}  {dest}' for dest, digest, _ in records]),
                     ('ORIGINS.tsv', ['evidence_path\tsha256\tfrozen_source',
                                       *(f'{dest}\t{digest}\t{source}' for dest, digest, source in records)]),
                     ('CAMELS_ARCHIVE_SHA256', [f'{archive_digest}  {sealed}'])]:
        (target / title).write_text('\n'.join(x)+'\n')
    print(f'Copied {len(records)} frozen evidence members. Original CAMELS archive SHA-256 {archive_digest}.')


if __name__ == '__main__':
    main()
