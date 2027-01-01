"""050-96, k=6, edit budget 1. Fixed known query, simulated binary symmetric error."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

games = json.loads((Path(__file__).resolve().parents[1] / 'QARC-NEXT-075/games.json').read_text())
game = games['6:15.30.39.43.45.46.54.58.60']
actions = game['A']
truths = range(64)
loss = np.array([[6 - (x ^ t).bit_count() for x in actions] for t in truths])
regret = (loss - loss.min(axis=1, keepdims=True)) / 6
m = len(actions)

def value(i, error):
    p = np.array([error if (t >> i) & 1 else 1-error for t in truths])[:, None]
    matrix = np.column_stack((p*regret, (1-p)*regret, -np.ones(64)))
    result = linprog([0]*(2*m)+[1], A_ub=matrix, b_ub=np.zeros(64),
                     A_eq=[[1]*m+[0]*m+[0], [0]*m+[1]*m+[0]], b_eq=[1,1],
                     method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    return result.fun

if __name__ == '__main__':
    print('error,' + ','.join(f'position_{i}' for i in range(6)))
    for error in [0, .1, .2, .249, .25, .251, .3, .5]:
        print(f'{error:.3f},' + ','.join(f'{value(i,error):.10f}' for i in range(6)))
