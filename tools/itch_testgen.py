"""Random ITCH 5.0 stream + an independent Python model of the expected LOBSTER output.

    python tools/itch_testgen.py OUT.itch EXPECTED.pkl [SEED]
"""
import pickle, random, struct, sys
random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
out = open(sys.argv[1], 'wb')
def hdr(ty, loc, t): return ty.encode() + struct.pack('>HH', loc, 0) + int(t * 1e9).to_bytes(6, 'big')
def w(b): out.write(struct.pack('>H', len(b)) + b)
syms = {'AAPL': 5, 'MSFT': 9, 'ZZZZ': 13}
for s, l in syms.items(): w(hdr('R', l, 1.0) + s.ljust(8).encode() + b'\x00' * 20)
live = {}; ref = 100; t = 30000.0
exp = {s: [] for s in ['AAPL', 'MSFT']}
book = {s: {} for s in syms}
def snap(s):
    b = book[s]; asks = sorted(p for (sd, p), q in b.items() if sd == -1 and q > 0); bids = sorted((p for (sd, p), q in b.items() if sd == 1 and q > 0), reverse=True)
    row = []
    for i in range(5):
        ap, aq = (asks[i], b[(-1, asks[i])]) if i < len(asks) else (9999999999, 0)
        bp, bq = (bids[i], b[(1, bids[i])]) if i < len(bids) else (-9999999999, 0)
        row += [ap, aq, bp, bq]
    return row
def chg(s, side, px, q): book[s][(side, px)] = book[s].get((side, px), 0) + q
def rec(s, tt, typ, oid, size, px, d):
    if s in exp and 36000 <= tt < 43200: exp[s].append(([round(tt, 9), typ, oid, size, px, d], snap(s)))
for k in range(60000):
    t += random.expovariate(1 / 0.25)
    s = random.choice(list(syms)); loc = syms[s]; mine = [r for r, o in live.items() if o[0] == s]
    act = random.random()
    if act < 0.45 or not mine:
        side = random.choice([1, -1]); mid = 15000 if s != 'MSFT' else 40000
        px = (mid + (-random.randint(1, 8) if side == 1 else random.randint(1, 8))) * 100
        q = random.randint(1, 10) * 100; ref += 1
        live[ref] = [s, side, px, q]; chg(s, side, px, q)
        w(hdr(random.choice('AF'), loc, t) + struct.pack('>Q', ref) + (b'B' if side == 1 else b'S') + struct.pack('>I', q) + s.ljust(8).encode() + struct.pack('>I', px) + (b'ABCD' if False else b''))
        rec(s, t, 1, ref, q, px, side)
    else:
        r = random.choice(mine); o = live[r]; _, side, px, q = o
        a = random.random()
        if a < 0.25:     # execute
            x = random.randint(1, q); o[3] -= x; chg(s, side, px, -x)
            if random.random() < 0.5: w(hdr('E', loc, t) + struct.pack('>QIQ', r, x, 7))
            else: w(hdr('C', loc, t) + struct.pack('>QIQ', r, x, 7) + b'Y' + struct.pack('>I', px + 100))
            if o[3] == 0: del live[r]
            rec(s, t, 4, r, x, px, side)
        elif a < 0.5:    # cancel partial
            x = random.randint(1, q); o[3] -= x; chg(s, side, px, -x)
            w(hdr('X', loc, t) + struct.pack('>QI', r, x))
            if o[3] == 0: del live[r]; rec(s, t, 3, r, x, px, side)
            else: rec(s, t, 2, r, x, px, side)
        elif a < 0.8:    # delete
            chg(s, side, px, -q); del live[r]; w(hdr('D', loc, t) + struct.pack('>Q', r)); rec(s, t, 3, r, q, px, side)
        else:            # replace
            ref += 1; npx = px + random.choice([-100, 100]); nq = random.randint(1, 10) * 100
            chg(s, side, px, -q); del live[r]; rec(s, t, 3, r, q, px, side)
            live[ref] = [s, side, npx, nq]; chg(s, side, npx, nq)
            w(hdr('U', loc, t) + struct.pack('>QQII', r, ref, nq, npx)); rec(s, t, 1, ref, nq, npx, side)
out.close()
pickle.dump(exp, open(sys.argv[2], 'wb'))
print({s: len(v) for s, v in exp.items()})
