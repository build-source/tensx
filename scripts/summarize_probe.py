"""Consolida o diagnóstico CUDA usando apenas os arquivos da medição."""
import json
import statistics
from pathlib import Path


def load(name):
    return json.loads(Path(name).read_text())


def main():
    checks = load('reports/probe-4b.json')['checks']
    speed = load('reports/probe-speed-4b.json')['results']
    native = load('data/benchmarks/cuda-full/native.json')
    candidate = load('data/benchmarks/vector/vector.json')
    if candidate['mode'] != 'vector' or not candidate['replaced_linears']:
        raise ValueError('Modo inesperado')
    timed = candidate['timings']['2048']
    control = native['timings']['2048']
    tokens = len(control[0]['generated_ids'][0])
    if not timed or not all(len(t['generated_ids'][0]) == tokens for t in timed):
        raise ValueError('Quantidade de tokens inconsistente')
    mlp = [v['median_us'] for k,v in speed.items() if k.startswith('mlp.')]
    sums = {k:sum(t[k] for t in mlp) for k in mlp[0]}
    status = {
        '4b': {
            'projections':len(checks),
            'divergent_projections':sum(any(v['native_mv_vs_linear']) for v in checks.values()),
            'divergent_words':sum(sum(v['native_mv_vs_linear']) for v in checks.values()),
            'total_words':sum(v['shape'][0]*len(v['native_mv_vs_linear']) for v in checks.values()),
            'compact_checked':sum('fused_vs_linear' in v for v in checks.values()),
            'mlp_sum_of_medians_us':sums,
            'mlp_time_reduction_vs_unpack':1-sums['unpack_vector+linear']/sums['unpack_weights+linear'],
        },
        '0.6b': {
            'reference':'data/benchmarks/cuda-full/native.json',
            'candidate':'data/benchmarks/vector/vector.json',
            'replaced_linears':candidate['replaced_linears'],
            'tokens':tokens,
            'prompt_checks':{k:{field:out[field]==candidate['fidelity'][k][field]
                              for field in out} for k,out in native['fidelity'].items()},
            'context':2048,
            'long_generated_ids_equal':all(x['generated_ids']==control[0]['generated_ids'] for x in timed),
            'decode_samples_seconds':[t['decode_seconds'] for t in timed],
            'median_tokens_s':(tokens-1)/statistics.median(t['decode_seconds'] for t in timed)
        }
    }
    Path('reports/probe-summary.json').write_text(json.dumps(status,indent=2)+'\n')


if __name__ == '__main__':
    main()
