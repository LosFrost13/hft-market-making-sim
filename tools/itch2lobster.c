/*
 * itch2lobster: convert a Nasdaq TotalView-ITCH 5.0 day file into LOBSTER-format
 * message and order-book files for a few symbols and a time window.
 *
 *   gunzip -c 12102025.NASDAQ_ITCH50.gz | itch2lobster OUTDIR DATE T0 T1 LEVELS SYM1 [SYM2 ...]
 *
 * T0/T1 are seconds after midnight (e.g. 36000 43200 = 10:00-12:00).
 * For each symbol writes OUTDIR/<SYM>_<DATE>_<T0>_<T1>_message_<L>.csv and _orderbook_<L>.csv:
 *   message:   time(s),type,order_id,size,price(x10000),direction(1 buy, -1 sell)
 *     type 1 new limit order, 2 partial cancel, 3 delete, 4 visible execution,
 *          5 hidden execution, 6 cross trade, 7 trading halt
 *   orderbook: ask_p1,ask_s1,bid_p1,bid_s1,... after each message (LOBSTER convention;
 *              empty levels: ask 9999999999 / bid -9999999999, size 0)
 * The book is built from the start of the day. Orders resting at T0 are written first as type-1
 * messages stamped T0 (best price first, in time priority); then every event in T0 <= t < T1.
 * ITCH 'U' (replace) is written as a delete (3) followed by a new order (1), like LOBSTER.
 * Prices are assumed to be on the 1-cent grid (stocks above $1).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXSYM 8
#define MAXCENT 500000           /* $5,000 */
#define HCAP (1u << 24)          /* live-order hash capacity (16.7M slots) */

typedef struct { uint64_t ref; int32_t px; int32_t sh; int8_t side; int8_t sym; } Ord;

static Ord *H;
static int nsym, L;
static char syms[MAXSYM][9];
static int locate_of[MAXSYM];
static int sym_of_locate[65536];
static int64_t *depth[MAXSYM][2];          /* [sym][0=bid,1=ask][cent] */
static int best_bid[MAXSYM], best_ask[MAXSYM];
static FILE *fm[MAXSYM], *fb[MAXSYM];
static double T0, T1;

static uint64_t be(const unsigned char *p, int n) { uint64_t v = 0; for (int i = 0; i < n; i++) v = (v << 8) | p[i]; return v; }
static uint32_t hsh(uint64_t k) { k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; return (uint32_t)k & (HCAP - 1); }

static Ord *find(uint64_t ref) {
    uint32_t i = hsh(ref);
    while (H[i].ref) { if (H[i].ref == ref) return &H[i]; i = (i + 1) & (HCAP - 1); }
    return NULL;
}
static void insert(Ord o) {
    uint32_t i = hsh(o.ref);
    while (H[i].ref) i = (i + 1) & (HCAP - 1);
    H[i] = o;
}
static void erase(Ord *e) {               /* backward-shift deletion for linear probing */
    uint32_t i = (uint32_t)(e - H), j = i;
    H[i].ref = 0;
    for (;;) {
        j = (j + 1) & (HCAP - 1);
        if (!H[j].ref) return;
        uint32_t k = hsh(H[j].ref);
        if ((j > i && (k <= i || k > j)) || (j < i && (k <= i && k > j))) { H[i] = H[j]; H[j].ref = 0; i = j; }
    }
}

static void level_add(int s, int side, int px, int64_t q) {
    int c = px / 100;
    if (c <= 0 || c >= MAXCENT) return;
    int64_t *d = depth[s][side];
    d[c] += q;
    if (side == 0) {
        if (q > 0 && c > best_bid[s]) best_bid[s] = c;
        if (d[c] <= 0 && c == best_bid[s]) { while (best_bid[s] > 0 && depth[s][0][best_bid[s]] <= 0) best_bid[s]--; }
    } else {
        if (q > 0 && (best_ask[s] == 0 || c < best_ask[s])) best_ask[s] = c;
        if (d[c] <= 0 && c == best_ask[s]) { while (best_ask[s] < MAXCENT && depth[s][1][best_ask[s]] <= 0) best_ask[s]++; if (best_ask[s] >= MAXCENT) best_ask[s] = 0; }
    }
}

static void emit(int s, double t, int type, uint64_t ref, int64_t size, int64_t px, int dir) {
    if (t < T0 || t >= T1) return;
    fprintf(fm[s], "%.9f,%d,%llu,%lld,%lld,%d\n", t, type, (unsigned long long)ref, (long long)size, (long long)px, dir);
    /* order book after the message */
    int a = best_ask[s], b = best_bid[s], na = 0, nb = 0;
    char buf[4096]; int n = 0;
    for (int lv = 0; lv < L; lv++) {
        long long ap = 9999999999LL, as = 0, bp = -9999999999LL, bs = 0;
        if (a > 0) { while (a < MAXCENT && depth[s][1][a] <= 0) a++; if (a < MAXCENT) { ap = (long long)a * 100; as = depth[s][1][a]; a++; na++; } }
        if (b > 0) { while (b > 0 && depth[s][0][b] <= 0) b--; if (b > 0) { bp = (long long)b * 100; bs = depth[s][0][b]; b--; nb++; } }
        n += snprintf(buf + n, sizeof(buf) - n, lv ? ",%lld,%lld,%lld,%lld" : "%lld,%lld,%lld,%lld", ap, as, bp, bs);
    }
    (void)na; (void)nb;
    fprintf(fb[s], "%s\n", buf);
}

static int started[MAXSYM];
static int cmp_ord(const void *x, const void *y) {
    const Ord *a = x, *b = y;
    if (a->side != b->side) return a->side - b->side;
    if (a->px != b->px) return a->side == 0 ? b->px - a->px : a->px - b->px;
    return a->ref < b->ref ? -1 : a->ref > b->ref;   /* order refs increase over time: FIFO */
}
/* Write every order resting at T0 as a submission (type 1) stamped T0, best price first and
 * in time priority, so a replay starting at T0 knows every order (LOBSTER instead seeds the
 * book from the first snapshot, which cannot recover orders below the snapshot depth). */
static void dump_book(int s) {
    size_t n = 0, cap = 1 << 16; Ord *v = malloc(cap * sizeof(Ord));
    for (uint32_t i = 0; i < HCAP; i++) if (H[i].ref && H[i].sym == s && H[i].sh > 0) {
        if (n == cap) { cap *= 2; v = realloc(v, cap * sizeof(Ord)); }
        v[n++] = H[i];
    }
    qsort(v, n, sizeof(Ord), cmp_ord);
    /* rebuild depth from zero while emitting, so each snapshot row matches the replay */
    memset(depth[s][0], 0, MAXCENT * sizeof(int64_t)); memset(depth[s][1], 0, MAXCENT * sizeof(int64_t));
    best_bid[s] = 0; best_ask[s] = 0;
    for (size_t k = 0; k < n; k++) {
        level_add(s, v[k].side, v[k].px, v[k].sh);
        emit(s, T0, 1, v[k].ref, v[k].sh, v[k].px, v[k].side == 0 ? 1 : -1);
    }
    free(v);
}

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: itch2lobster OUTDIR DATE T0 T1 LEVELS SYM...\n"); return 2; }
    const char *out = argv[1], *date = argv[2];
    T0 = atof(argv[3]); T1 = atof(argv[4]); L = atoi(argv[5]);
    nsym = argc - 6; if (nsym > MAXSYM) nsym = MAXSYM;
    H = calloc(HCAP, sizeof(Ord));
    for (int s = 0; s < nsym; s++) {
        memset(syms[s], ' ', 8); syms[s][8] = 0;
        memcpy(syms[s], argv[6 + s], strlen(argv[6 + s]) < 8 ? strlen(argv[6 + s]) : 8);
        depth[s][0] = calloc(MAXCENT, sizeof(int64_t)); depth[s][1] = calloc(MAXCENT, sizeof(int64_t));
        char p[1024];
        snprintf(p, sizeof p, "%s/%s_%s_%d_%d_message_%d.csv", out, argv[6 + s], date, (int)T0, (int)T1, L); fm[s] = fopen(p, "w");
        snprintf(p, sizeof p, "%s/%s_%s_%d_%d_orderbook_%d.csv", out, argv[6 + s], date, (int)T0, (int)T1, L); fb[s] = fopen(p, "w");
        if (!fm[s] || !fb[s]) { perror(p); return 1; }
        locate_of[s] = -1;
    }
    for (int i = 0; i < 65536; i++) sym_of_locate[i] = -1;

    unsigned char lenb[2], m[256];
    long long nmsg = 0, nkept = 0;
    while (fread(lenb, 1, 2, stdin) == 2) {
        int len = (lenb[0] << 8) | lenb[1];
        if (len <= 0 || len > 255 || fread(m, 1, len, stdin) != (size_t)len) break;
        nmsg++;
        char ty = m[0];
        int loc = (int)be(m + 1, 2);
        double t = be(m + 5, 6) / 1e9;
        if (t >= T1 && ty != 'R') break;        /* file is time-ordered: stop after the window */
        if (ty == 'R') {
            for (int s = 0; s < nsym; s++) if (!memcmp(m + 11, syms[s], 8)) { locate_of[s] = loc; sym_of_locate[loc] = s; }
            continue;
        }
        int s = sym_of_locate[loc];
        if (s < 0) continue;
        if (!started[s] && t >= T0) {           /* resting book at T0 -> type-1 messages */
            started[s] = 1;
            dump_book(s);
        }
        nkept++;
        switch (ty) {
        case 'A': case 'F': {
            Ord o = { be(m + 11, 8), (int32_t)be(m + 32, 4), (int32_t)be(m + 20, 4), m[19] == 'B' ? 0 : 1, (int8_t)s };
            insert(o); level_add(s, o.side, o.px, o.sh);
            emit(s, t, 1, o.ref, o.sh, o.px, o.side == 0 ? 1 : -1); break; }
        case 'E': case 'C': {
            uint64_t ref = be(m + 11, 8); int q = (int)be(m + 19, 4);
            Ord *o = find(ref); if (!o) break;
            if (q > o->sh) q = o->sh;
            Ord c = *o; o->sh -= q; level_add(s, c.side, c.px, -q);
            if (o->sh <= 0) erase(o);
            emit(s, t, 4, ref, q, c.px, c.side == 0 ? 1 : -1);   /* price = resting limit price */
            break; }
        case 'X': {
            uint64_t ref = be(m + 11, 8); int q = (int)be(m + 19, 4);
            Ord *o = find(ref); if (!o) break;
            if (q > o->sh) q = o->sh;
            Ord c = *o; o->sh -= q; level_add(s, c.side, c.px, -q);
            if (o->sh <= 0) { erase(o); emit(s, t, 3, ref, q, c.px, c.side == 0 ? 1 : -1); }
            else emit(s, t, 2, ref, q, c.px, c.side == 0 ? 1 : -1);
            break; }
        case 'D': {
            uint64_t ref = be(m + 11, 8);
            Ord *o = find(ref); if (!o) break;
            Ord c = *o; level_add(s, c.side, c.px, -c.sh); erase(o);
            emit(s, t, 3, ref, c.sh, c.px, c.side == 0 ? 1 : -1); break; }
        case 'U': {
            uint64_t ref = be(m + 11, 8), nref = be(m + 19, 8);
            Ord *o = find(ref); if (!o) break;
            Ord c = *o; level_add(s, c.side, c.px, -c.sh); erase(o);
            emit(s, t, 3, ref, c.sh, c.px, c.side == 0 ? 1 : -1);
            Ord nw = { nref, (int32_t)be(m + 31, 4), (int32_t)be(m + 27, 4), c.side, (int8_t)s };
            insert(nw); level_add(s, nw.side, nw.px, nw.sh);
            emit(s, t, 1, nref, nw.sh, nw.px, nw.side == 0 ? 1 : -1); break; }
        case 'P':
            emit(s, t, 5, 0, (int64_t)be(m + 20, 4), (int64_t)be(m + 32, 4), m[19] == 'B' ? 1 : -1); break;
        case 'Q':
            emit(s, t, 6, 0, (int64_t)be(m + 11, 8), (int64_t)be(m + 27, 4), 0); break;
        case 'H':
            if (m[19] == 'H') emit(s, t, 7, 0, 0, -1, 0);
            break;
        default: break;
        }
    }
    for (int s = 0; s < nsym; s++) { fclose(fm[s]); fclose(fb[s]); }
    fprintf(stderr, "messages read %lld, kept for symbols %lld\n", nmsg, nkept);
    return 0;
}
