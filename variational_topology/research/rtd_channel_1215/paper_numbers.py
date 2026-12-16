"""Numbers quoted in the manuscript, recomputed from the stored CSVs."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SYN = ['ring', 'sphere', 'moons', 'bridge']
REAL = ['cifar100_resnet18', 'cifar100_mobilenetv3_small_100',
        'imagenet-1k_resnet18', 'imagenet-1k_mobilenetv3_small_100']


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def f(rows, key):
    return np.array([float(r[key]) for r in rows])


def pct(new, old):
    return 100 * (1 - new / old)


means = read(HERE / 'means.csv')
scales = read(HERE / 'scales.csv')
wide = read(HERE / 'wide_results.csv') + read(HERE / 'real' / 'wide_results.csv')
train = read(HERE / 'training_size.csv')
decomp = read(HERE / 'decompose.csv')

# ---------------------------------------------------------------- decomposition
for r in decomp:
    for k in ('enc', 'quant', 'rx', 'chan', 'oracle', 'sem', 'sem_oracle', 'distinct',
              'enc2', 'quant2', 'rx2', 'chan2', 'oracle2'):
        r[k] = float(r[k])
print('=== A. chain terms, 16-point blocks, AWGN 10 dB, four synthetic sets ===')
sel = [r for r in decomp if r['ch'] == 'awgn' and r['db'] == '10']
print('%-9s %7s %7s %7s %7s %7s %7s' % ('arm', 'enc', 'quant', 'recv', 'chan', 'oracle', 'D'))
for arm in ('ae', 'rtdae', 'topoae', 'semantic'):
    s = [r for r in sel if r['arm'] == arm]
    print('%-9s '%arm + ' '.join('%7.4f' % np.mean([r[k] for r in s])
                                  for k in ('enc', 'quant', 'rx', 'chan', 'oracle', 'sem')))
print()
print('relative change rtdae vs ae: encoder term %.1f%%, delivered term %.1f%%'
      % (pct(np.mean([r['enc'] for r in sel if r['arm'] == 'rtdae']),
             np.mean([r['enc'] for r in sel if r['arm'] == 'ae'])),
         pct(np.mean([r['rx'] for r in sel if r['arm'] == 'rtdae']),
             np.mean([r['rx'] for r in sel if r['arm'] == 'ae']))))
print()

print('=== B. channel term by condition (rtdae, synthetic) ===')
for ch, db in [('clean', '-1'), ('awgn', '0'), ('awgn', '5'), ('awgn', '10'), ('awgn', '15'),
               ('rayleigh', '0'), ('rayleigh', '5'), ('rayleigh', '10'), ('rayleigh', '15')]:
    s = [r for r in decomp if r['ch'] == ch and r['db'] == db and r['arm'] == 'rtdae']
    print('%-8s %4s dB  recv %7.4f  chan %7.4f  distinct %5.1f'
          % (ch, db, np.mean([r['rx'] for r in s]), np.mean([r['chan'] for r in s]),
             np.mean([r['distinct'] for r in s])))
print()

print('=== B2. degree-two chain terms, 16-point blocks, AWGN 10 dB ===')
for arm in ('ae', 'topoae', 'rtdae', 'semantic'):
    s = [r for r in decomp if r['ch'] == 'awgn' and r['db'] == '10' and r['arm'] == arm]
    print('%-8s enc2 %6.3f  quant2 %6.3f  rx2 %6.3f  chan2 %6.3f  oracle2 %6.3f'
          % (arm, np.mean([r['enc2'] for r in s]), np.mean([r['quant2'] for r in s]),
             np.mean([r['rx2'] for r in s]), np.mean([r['chan2'] for r in s]),
             np.mean([r['oracle2'] for r in s])))
s = [r for r in decomp if r['ch'] == 'rayleigh' and r['db'] == '10' and r['arm'] == 'rtdae']
print('rtdae rayleigh 10 dB: chan2 %.3f against alphabet %.3f'
      % (np.mean([r['chan2'] for r in s]), np.mean([r['quant2'] for r in s])))
print()

print('=== C. real features, 64-point training, R500 ===')
for tag in REAL:
    row = {}
    for arm, phase in (('ae', 'latent'), ('rtdae', 'latent'), ('ae64', 'latent'),
                       ('ae', 'awgn10'), ('rtdae', 'awgn10'), ('ae64', 'awgn10')):
        s = [r for r in train if r['tag'] == tag and r['arm'] == arm and r['phase'] == phase]
        row[(arm, phase)] = float(s[0]['R500'])
    print('%-32s enc %7.3f -> %7.3f (rtdae) / %7.3f (64pt)   recv %7.3f -> %7.3f / %7.3f'
          % (tag, row[('ae', 'latent')], row[('rtdae', 'latent')], row[('ae64', 'latent')],
             row[('ae', 'awgn10')], row[('rtdae', 'awgn10')], row[('ae64', 'awgn10')]))
enc = np.mean([float(next(r['R500'] for r in train if r['tag'] == t and r['arm'] == 'ae' and r['phase'] == 'latent'))
               for t in REAL])
enc64 = np.mean([float(next(r['R500'] for r in train if r['tag'] == t and r['arm'] == 'ae64' and r['phase'] == 'latent'))
                 for t in REAL])
rec = np.mean([float(next(r['R500'] for r in train if r['tag'] == t and r['arm'] == 'ae' and r['phase'] == 'awgn10'))
               for t in REAL])
rec64 = np.mean([float(next(r['R500'] for r in train if r['tag'] == t and r['arm'] == 'ae64' and r['phase'] == 'awgn10'))
                 for t in REAL])
print('mean over four real backbones: encoder %.1f%% -> delivered %.1f%%' % (pct(enc64, enc), pct(rec64, rec)))
print()

print('=== D. ordinary H1/H2 error, encode vs receive, ae64 vs ae ===')
for phase, label in (('latent', 'encoder'), ('awgn10', 'receiver')):
    a = [r for r in wide if r['tag'] in REAL and r['phase'] == phase]
    ch = 'latent' if phase == 'latent' else 'awgn'
    db = '-2' if phase == 'latent' else '10'
    ae = [r for r in means if r['tag'] in REAL and r['ch'] == ch and r['db'] == db]
    w1a = np.mean([float(r['W1']) for r in a])
    w1b = np.mean([float(r['W1']) for r in ae])
    w2a = np.mean([float(r['W2']) for r in a])
    w2b = np.mean([float(r['W2']) for r in ae])
    print('%s space: H1 %.1f%%, H2 %.1f%% (ae64 vs ae)'
          % (label, pct(w1a, w1b), pct(w2a, w2b)))

print()
print('=== E. degree-3 occupancy by batch size ===')
print('stored in README (16 points 4.69%%, 32 points 47.40%%, channel-third arm)')

print()
print('=== F. semantic distortion, ae64 vs ae, 10 dB AWGN ===')
d = [float(next(r['D10'] for r in train if r['tag'] == t and r['arm'] == 'ae64' and r['phase'] == 'awgn10')) for t in REAL]
b = [float(next(r['D10'] for r in train if r['tag'] == t and r['arm'] == 'ae' and r['phase'] == 'awgn10')) for t in REAL]
print('%.1f%%' % pct(np.mean(d), np.mean(b)), ['%.5f->%.5f' % (x, y) for x, y in zip(b, d)])
