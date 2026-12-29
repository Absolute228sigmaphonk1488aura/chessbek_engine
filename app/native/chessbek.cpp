// Chessbek Engine (C++17 UCI Port for Android OEX / DroidFish / Chessis)
// Faithful port of Chessbek Studio's Texel-tuned tapered HCE + optional SCReLU 768->256x2->1 NNUE,
// 2-way TT, Eval TT, Pawn Hash, SEE, PVS, Aspiration Windows, NMP, RFP, LMR, Killers, History, Countermoves.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace chessbek {

constexpr int P = 1, N = 2, B = 3, R = 4, Q = 5, K = 6;
constexpr int C_WK = 1, C_WQ = 2, C_BK = 4, C_BQ = 8;
constexpr int INF = 1000000;
constexpr int MATE = 100000;
constexpr int MAX_PLY = 64;

constexpr int PIECE_VALUE[7] = {0, 100, 320, 330, 500, 900, 20000};
constexpr int MG_VAL[7]      = {0, 82, 337, 365, 477, 1025, 20000};
constexpr int EG_VAL[7]      = {0, 94, 281, 297, 512, 936, 20000};

constexpr int PST_MG[7][64] = {
    {0},
    {
      0, 0, 0, 0, 0, 0, 0, 0,
      98, 134, 61, 95, 68, 126, 34, -11,
      -6, 7, 26, 31, 65, 56, 25, -20,
      -14, 13, 6, 21, 23, 12, 17, -23,
      -27, -2, -5, 16, 22, 6, 10, -25,
      -26, -4, -4, -10, 3, 3, 33, -12,
      -35, -1, -20, -23, -15, 24, 38, -22,
      0, 0, 0, 0, 0, 0, 0, 0
    },
    {
      -105, -21, -58, -33, -17, -28, -19, -23,
      -29, -53, -12, -3, -1, 18, -14, -19,
      -23, -9, 12, 10, 19, 17, 25, -16,
      -13, 4, 16, 13, 28, 19, 21, -8,
      -9, 17, 19, 53, 37, 28, 18, -10,
      -30, 10, 15, 15, 21, 21, 12, -16,
      -40, -18, -12, 4, 8, -2, -14, -30,
      -75, -35, -26, -15, -10, -20, -35, -65
    },
    {
      -33, -3, -14, -21, -13, -12, -39, -21,
      4, 15, 16, 0, 7, 21, 33, 1,
      0, 15, 15, 15, 14, 27, 18, 10,
      -6, 13, 13, 26, 34, 12, 10, 4,
      -4, 5, 19, 28, 25, 15, 5, -2,
      0, 15, 15, 15, 15, 15, 15, 0,
      -12, 20, 8, 6, 6, 8, 22, -10,
      -25, -10, -14, -10, -10, -14, -10, -25
    },
    {
      32, 42, 32, 51, 63, 9, 31, 43,
      27, 32, 58, 62, 80, 67, 26, 44,
      -5, 19, 26, 36, 17, 45, 61, 16,
      -24, -11, 7, 26, 24, 35, -8, -20,
      -36, -26, -12, -1, 9, -7, 6, -23,
      -45, -25, -16, -17, 3, 0, -5, -33,
      -44, -16, -20, -9, -1, 11, -6, -71,
      -19, -13, 1, 17, 16, 7, -37, -26
    },
    {
      -28, 0, 29, 12, 59, 44, 43, 45,
      -24, -39, -5, 1, -16, 57, 28, 54,
      -13, -17, 7, 8, 29, 56, 47, 57,
      -27, -27, -16, -16, -1, 17, -2, 1,
      -9, -26, -9, -10, -2, -4, 3, -3,
      -14, 2, -11, -2, -5, 2, 14, 5,
      -35, -8, 11, 2, 8, 15, -3, 1,
      -1, -18, -9, 10, -15, -25, -31, -50
    },
    {
      -65, 23, 16, -15, -56, -34, 2, 13,
      29, -1, -20, -7, -8, -4, -38, -29,
      -9, 24, 2, -16, -20, 6, 22, -22,
      -17, -20, -12, -27, -30, -25, -14, -36,
      -49, -1, -27, -39, -46, -44, -33, -51,
      -14, -14, -22, -46, -44, -30, -15, -27,
      1, 7, -8, -64, -43, -16, 9, 8,
      -15, 36, 12, -54, 8, -28, 24, 14
    }
};

constexpr int PST_EG[7][64] = {
    {0},
    {
      0, 0, 0, 0, 0, 0, 0, 0,
      140, 130, 120, 110, 110, 120, 130, 140,
      80, 75, 65, 55, 55, 65, 75, 80,
      45, 40, 32, 24, 24, 32, 40, 45,
      20, 16, 10, 6, 6, 10, 16, 20,
      5, 2, 0, -4, -4, 0, 2, 5,
      0, 0, 0, -8, -8, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0, 0
    },
    {
      -58, -38, -13, -28, -31, -27, -63, -99,
      -25, -8, -25, -2, -9, -25, -24, -52,
      -24, -20, 10, 9, -1, -9, -19, -41,
      -17, 3, 22, 22, 22, 11, 8, -18,
      -18, -6, 16, 25, 16, 17, 4, -18,
      -23, -3, -1, 15, 10, -3, -20, -22,
      -42, -20, -10, -5, -2, -20, -23, -44,
      -70, -45, -30, -25, -25, -30, -45, -70
    },
    {
      -14, -21, -11, -8, -7, -9, -17, -24,
      -8, -4, 7, -12, -3, -13, -4, -14,
      2, -8, 0, -1, -2, 6, 0, 4,
      -3, 9, 12, 9, 14, 10, 3, 2,
      -6, 3, 13, 19, 7, 10, -3, -9,
      -12, -3, 8, 10, 13, 3, -7, -15,
      -14, -18, -7, -1, 4, -9, -15, -27,
      -23, -9, -23, -5, -9, -16, -5, -17
    },
    {
      13, 10, 18, 15, 12, 12, 8, 5,
      11, 13, 13, 11, -3, 3, 8, 3,
      7, 7, 7, 5, 4, -3, -5, -3,
      4, 3, 13, 1, 2, 1, -1, 2,
      3, 5, 8, 4, -5, -6, -8, -11,
      -4, 0, -5, -1, -7, -12, -8, -16,
      -6, -6, 0, 2, -9, -9, -11, -3,
      -9, 2, 3, -1, -5, -13, 4, -20
    },
    {
      -9, 22, 22, 27, 27, 19, 10, 20,
      -17, 20, 32, 41, 58, 25, 30, 0,
      -20, 6, 9, 49, 47, 35, 19, 9,
      3, 22, 24, 45, 57, 40, 57, 36,
      -18, 28, 19, 47, 31, 34, 39, 23,
      -16, -27, 15, 6, 9, 17, 10, 5,
      -22, -23, -30, -16, -16, -23, -36, -32,
      -33, -28, -22, -43, -5, -32, -20, -41
    },
    {
      -74, -35, -18, -18, -11, 15, 4, -17,
      -12, 17, 14, 17, 17, 38, 23, 11,
      10, 17, 23, 15, 20, 45, 44, 13,
      -8, 22, 24, 27, 26, 33, 26, 3,
      -18, -4, 21, 24, 27, 23, 9, -11,
      -19, -3, 11, 21, 23, 16, 7, -9,
      -27, -11, 4, 13, 14, 4, -5, -17,
      -53, -34, -21, -11, -28, -14, -24, -43
    }
};

constexpr int PASSED_MG[8] = {0, 8, 16, 30, 50, 82, 128, 0};
constexpr int PASSED_EG[8] = {0, 12, 24, 48, 86, 138, 210, 0};

inline uint32_t makeMv(int from, int to, int promo = 0, int ep = 0, int castle = 0) {
    return (uint32_t)(from | (to << 6) | (promo << 12) | (ep << 15) | (castle << 16));
}
inline int mvFrom(uint32_t m)   { return m & 63; }
inline int mvTo(uint32_t m)     { return (m >> 6) & 63; }
inline int mvPromo(uint32_t m)  { return (m >> 12) & 7; }
inline int mvEp(uint32_t m)     { return (m >> 15) & 1; }
inline int mvCastle(uint32_t m) { return (m >> 16) & 3; }

std::string sqToAlg(int sq) {
    std::string s(2, ' ');
    s[0] = (char)('a' + (sq & 7));
    s[1] = (char)('8' - (sq >> 3));
    return s;
}
int algToSq(const std::string& s) {
    if (s.size() != 2) return -1;
    int c = s[0] - 'a', r = 8 - (s[1] - '0');
    if (c < 0 || c > 7 || r < 0 || r > 7) return -1;
    return r * 8 + c;
}
std::string moveToUci(uint32_t m) {
    if (!m) return "0000";
    static const char PR[8] = {' ', ' ', 'n', 'b', 'r', 'q', ' ', ' '};
    std::string s = sqToAlg(mvFrom(m)) + sqToAlg(mvTo(m));
    int pr = mvPromo(m);
    if (pr) s += PR[pr];
    return s;
}

uint64_t Z_PIECES[16 * 64];
uint64_t Z_TURN;
uint64_t Z_CASTLE[16];
uint64_t Z_EP[8];

static uint64_t rngState = 0x9E3779B97F4A7C15ULL;
static uint64_t nextRand64() {
    uint64_t z = (rngState += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int8_t KNIGHT_TO[64][9];
int8_t KING_TO[64][9];
int8_t RAYS[64][8][8];
int FLAT_MG[7 * 64];
int FLAT_EG[7 * 64];
int16_t KING_SAFETY_TABLE[120];
int LMR[64][64];

void initTables() {
    for (int i = 0; i < 16 * 64; i++) Z_PIECES[i] = nextRand64();
    Z_TURN = nextRand64();
    for (int i = 0; i < 16; i++) Z_CASTLE[i] = nextRand64();
    for (int i = 0; i < 8; i++) Z_EP[i] = nextRand64();

    static const int KD[8][2] = {{-2,-1},{-2,1},{-1,-2},{-1,2},{1,-2},{1,2},{2,-1},{2,1}};
    static const int RD[8][2] = {{-1,-1},{-1,1},{1,-1},{1,1},{-1,0},{1,0},{0,-1},{0,1}};
    std::memset(KNIGHT_TO, -1, sizeof(KNIGHT_TO));
    std::memset(KING_TO, -1, sizeof(KING_TO));
    std::memset(RAYS, -1, sizeof(RAYS));
    for (int sq = 0; sq < 64; sq++) {
        int r = sq >> 3, c = sq & 7, n = 0;
        for (auto& d : KD) {
            int nr = r + d[0], nc = c + d[1];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) KNIGHT_TO[sq][n++] = (int8_t)(nr * 8 + nc);
        }
        n = 0;
        for (int dr = -1; dr <= 1; dr++) for (int dc = -1; dc <= 1; dc++) {
            if (!dr && !dc) continue;
            int nr = r + dr, nc = c + dc;
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) KING_TO[sq][n++] = (int8_t)(nr * 8 + nc);
        }
        for (int d = 0; d < 8; d++) {
            int nr = r + RD[d][0], nc = c + RD[d][1], k = 0;
            while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                RAYS[sq][d][k++] = (int8_t)(nr * 8 + nc);
                nr += RD[d][0]; nc += RD[d][1];
            }
        }
    }
    for (int t = 1; t <= 6; t++) for (int sq = 0; sq < 64; sq++) {
        FLAT_MG[t * 64 + sq] = MG_VAL[t] + PST_MG[t][sq];
        FLAT_EG[t * 64 + sq] = EG_VAL[t] + PST_EG[t][sq];
    }
    for (int i = 0; i < 120; i++) {
        KING_SAFETY_TABLE[i] = (int16_t)std::min(580, (int)std::llround((i * i) / 2.8));
    }
    for (int d = 0; d < 64; d++) for (int m = 0; m < 64; m++) {
        if (d < 3 || m < 3) LMR[d][m] = 0;
        else LMR[d][m] = std::max(1, (int)(0.75 + (std::log((double)d) * std::log((double)m)) / 1.95));
    }
}

struct Undo {
    uint32_t m;
    int8_t pc, captured, epSq, epPiece, castling, ep, kingSq0, kingSq1;
    int halfmove, fullmove;
    uint64_t hash;
};

struct Position {
    int8_t board[64]{};
    int turn = 0;
    int castling = 0;
    int ep = -1;
    int halfmove = 0;
    int fullmove = 1;
    int kingSq[2] = {60, 4};
    uint64_t hash = 0;

    void recomputeHash() {
        uint64_t h = 0;
        for (int sq = 0; sq < 64; sq++) {
            int pc = board[sq];
            if (pc) h ^= Z_PIECES[pc * 64 + sq];
        }
        if (turn == 1) h ^= Z_TURN;
        h ^= Z_CASTLE[castling];
        if (ep >= 0) h ^= Z_EP[ep & 7];
        hash = h;
    }

    bool loadFen(const std::string& fen) {
        std::istringstream ss(fen);
        std::string placement, side, cas, eps;
        if (!(ss >> placement >> side)) return false;
        if (!(ss >> cas)) cas = "-";
        if (!(ss >> eps)) eps = "-";
        int hm = 0, fm = 1;
        ss >> hm >> fm;
        std::memset(board, 0, sizeof(board));
        int r = 0, c = 0;
        kingSq[0] = kingSq[1] = -1;
        for (char ch : placement) {
            if (ch == '/') { r++; c = 0; continue; }
            if (ch >= '1' && ch <= '8') { c += ch - '0'; continue; }
            int pc = 0;
            switch (ch) {
                case 'P': pc = P; break; case 'N': pc = N; break; case 'B': pc = B; break;
                case 'R': pc = R; break; case 'Q': pc = Q; break; case 'K': pc = K; break;
                case 'p': pc = P|8; break; case 'n': pc = N|8; break; case 'b': pc = B|8; break;
                case 'r': pc = R|8; break; case 'q': pc = Q|8; break; case 'k': pc = K|8; break;
                default: return false;
            }
            if (r >= 8 || c >= 8) return false;
            int sq = r * 8 + c;
            board[sq] = (int8_t)pc;
            if (pc == K) kingSq[0] = sq;
            else if (pc == (K | 8)) kingSq[1] = sq;
            c++;
        }
        if (kingSq[0] < 0 || kingSq[1] < 0) return false;
        turn = (side == "b") ? 1 : 0;
        castling = 0;
        for (char ch : cas) {
            if (ch == 'K') castling |= C_WK;
            else if (ch == 'Q') castling |= C_WQ;
            else if (ch == 'k') castling |= C_BK;
            else if (ch == 'q') castling |= C_BQ;
        }
        ep = (eps == "-") ? -1 : algToSq(eps);
        halfmove = hm;
        fullmove = fm > 0 ? fm : 1;
        recomputeHash();
        return true;
    }

    void setStartpos() {
        loadFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    inline bool isAttacked(int sq, int byColor) const {
        int r = sq >> 3, c = sq & 7;
        int base = byColor << 3;
        int pr = byColor == 0 ? r + 1 : r - 1;
        if (pr >= 0 && pr < 8) {
            int pp = base | P;
            if (c > 0 && board[pr * 8 + c - 1] == pp) return true;
            if (c < 7 && board[pr * 8 + c + 1] == pp) return true;
        }
        int np = base | N;
        for (int i = 0; KNIGHT_TO[sq][i] >= 0; i++)
            if (board[KNIGHT_TO[sq][i]] == np) return true;
        int kp = base | K;
        for (int i = 0; KING_TO[sq][i] >= 0; i++)
            if (board[KING_TO[sq][i]] == kp) return true;
        int bp = base | B, rp = base | R, qp = base | Q;
        for (int d = 0; d < 4; d++) {
            for (int k = 0; RAYS[sq][d][k] >= 0; k++) {
                int p = board[RAYS[sq][d][k]];
                if (p) { if (p == bp || p == qp) return true; break; }
            }
        }
        for (int d = 4; d < 8; d++) {
            for (int k = 0; RAYS[sq][d][k] >= 0; k++) {
                int p = board[RAYS[sq][d][k]];
                if (p) { if (p == rp || p == qp) return true; break; }
            }
        }
        return false;
    }

    int genMoves(uint32_t* out, bool capturesOnly = false) const {
        int cnt = 0;
        int s = turn;
        for (int a = 0; a < 64; a++) {
            int pc = board[a];
            if (!pc || (pc >> 3) != s) continue;
            int t = pc & 7, r = a >> 3, c = a & 7;
            if (t == P) {
                int dir = s == 0 ? -8 : 8;
                int startR = s == 0 ? 6 : 1;
                int promoR = s == 0 ? 0 : 7;
                int f = a + dir;
                if (f >= 0 && f < 64 && !board[f]) {
                    if ((f >> 3) == promoR) {
                        out[cnt++] = makeMv(a, f, Q);
                        if (!capturesOnly) {
                            out[cnt++] = makeMv(a, f, R);
                            out[cnt++] = makeMv(a, f, B);
                            out[cnt++] = makeMv(a, f, N);
                        }
                    } else if (!capturesOnly) {
                        out[cnt++] = makeMv(a, f);
                        int f2 = a + 2 * dir;
                        if (r == startR && !board[f2]) out[cnt++] = makeMv(a, f2);
                    }
                }
                if (c > 0) {
                    int cap = a + dir - 1;
                    if (cap >= 0 && cap < 64) {
                        int tp = board[cap];
                        if (tp && (tp >> 3) != s) {
                            if ((cap >> 3) == promoR) {
                                out[cnt++] = makeMv(a, cap, Q);
                                if (!capturesOnly) {
                                    out[cnt++] = makeMv(a, cap, R);
                                    out[cnt++] = makeMv(a, cap, B);
                                    out[cnt++] = makeMv(a, cap, N);
                                }
                            } else out[cnt++] = makeMv(a, cap);
                        } else if (!tp && cap == ep) out[cnt++] = makeMv(a, cap, 0, 1);
                    }
                }
                if (c < 7) {
                    int cap = a + dir + 1;
                    if (cap >= 0 && cap < 64) {
                        int tp = board[cap];
                        if (tp && (tp >> 3) != s) {
                            if ((cap >> 3) == promoR) {
                                out[cnt++] = makeMv(a, cap, Q);
                                if (!capturesOnly) {
                                    out[cnt++] = makeMv(a, cap, R);
                                    out[cnt++] = makeMv(a, cap, B);
                                    out[cnt++] = makeMv(a, cap, N);
                                }
                            } else out[cnt++] = makeMv(a, cap);
                        } else if (!tp && cap == ep) out[cnt++] = makeMv(a, cap, 0, 1);
                    }
                }
            } else if (t == N) {
                for (int i = 0; KNIGHT_TO[a][i] >= 0; i++) {
                    int to = KNIGHT_TO[a][i], tp = board[to];
                    if (tp && (tp >> 3) == s) continue;
                    if (capturesOnly && !tp) continue;
                    out[cnt++] = makeMv(a, to);
                }
            } else if (t == B || t == R || t == Q) {
                int d0 = t == R ? 4 : 0;
                int d1 = t == B ? 4 : 8;
                for (int d = d0; d < d1; d++) {
                    for (int k = 0; RAYS[a][d][k] >= 0; k++) {
                        int to = RAYS[a][d][k], tp = board[to];
                        if (!tp) { if (!capturesOnly) out[cnt++] = makeMv(a, to); }
                        else { if ((tp >> 3) != s) out[cnt++] = makeMv(a, to); break; }
                    }
                }
            } else if (t == K) {
                for (int i = 0; KING_TO[a][i] >= 0; i++) {
                    int to = KING_TO[a][i], tp = board[to];
                    if (tp && (tp >> 3) == s) continue;
                    if (capturesOnly && !tp) continue;
                    out[cnt++] = makeMv(a, to);
                }
                if (!capturesOnly) {
                    int opp = 1 - s;
                    if (s == 0) {
                        if ((castling & C_WK) && board[63] == R && !board[61] && !board[62] &&
                            !isAttacked(60, opp) && !isAttacked(61, opp) && !isAttacked(62, opp))
                            out[cnt++] = makeMv(60, 62, 0, 0, 1);
                        if ((castling & C_WQ) && board[56] == R && !board[59] && !board[58] && !board[57] &&
                            !isAttacked(60, opp) && !isAttacked(59, opp) && !isAttacked(58, opp))
                            out[cnt++] = makeMv(60, 58, 0, 0, 2);
                    } else {
                        if ((castling & C_BK) && board[7] == (R|8) && !board[5] && !board[6] &&
                            !isAttacked(4, opp) && !isAttacked(5, opp) && !isAttacked(6, opp))
                            out[cnt++] = makeMv(4, 6, 0, 0, 1);
                        if ((castling & C_BQ) && board[0] == (R|8) && !board[3] && !board[2] && !board[1] &&
                            !isAttacked(4, opp) && !isAttacked(3, opp) && !isAttacked(2, opp))
                            out[cnt++] = makeMv(4, 2, 0, 0, 2);
                    }
                }
            }
        }
        return cnt;
    }

    inline void makeMove(uint32_t m, Undo& u) {
        int from = mvFrom(m), to = mvTo(m), pr = mvPromo(m), epFlag = mvEp(m), cas = mvCastle(m);
        int8_t pc = board[from], cap = board[to];
        int pt = pc & 7;
        u.m = m; u.pc = pc; u.captured = cap; u.epSq = -1; u.epPiece = 0;
        u.castling = (int8_t)castling; u.ep = (int8_t)ep;
        u.halfmove = halfmove; u.fullmove = fullmove;
        u.hash = hash; u.kingSq0 = (int8_t)kingSq[0]; u.kingSq1 = (int8_t)kingSq[1];

        uint64_t h = hash;
        h ^= Z_PIECES[pc * 64 + from];
        if (cap) h ^= Z_PIECES[cap * 64 + to];
        int8_t placed = pr ? (int8_t)((pc & 8) | pr) : pc;
        board[to] = placed;
        board[from] = 0;
        h ^= Z_PIECES[placed * 64 + to];

        if (epFlag) {
            int capSq = to + (turn == 0 ? 8 : -8);
            u.epSq = (int8_t)capSq;
            u.epPiece = board[capSq];
            h ^= Z_PIECES[board[capSq] * 64 + capSq];
            board[capSq] = 0;
        }
        if (cas) {
            int rf = cas == 1 ? to + 1 : to - 2;
            int rt = cas == 1 ? to - 1 : to + 1;
            int8_t rk = board[rf];
            board[rt] = rk; board[rf] = 0;
            h ^= Z_PIECES[rk * 64 + rf] ^ Z_PIECES[rk * 64 + rt];
        }
        if (pt == K) {
            kingSq[turn] = to;
            castling &= (turn == 0) ? ~(C_WK | C_WQ) : ~(C_BK | C_BQ);
        }
        if (from == 56 || to == 56) castling &= ~C_WQ;
        if (from == 63 || to == 63) castling &= ~C_WK;
        if (from == 0  || to == 0)  castling &= ~C_BQ;
        if (from == 7  || to == 7)  castling &= ~C_BK;
        if (castling != u.castling) h ^= Z_CASTLE[u.castling] ^ Z_CASTLE[castling];

        ep = -1;
        if (pt == P && std::abs(to - from) == 16) ep = (from + to) >> 1;
        if (u.ep >= 0) h ^= Z_EP[u.ep & 7];
        if (ep >= 0) h ^= Z_EP[ep & 7];

        halfmove = (pt == P || cap || epFlag) ? 0 : halfmove + 1;
        if (turn == 1) fullmove++;
        turn ^= 1;
        hash = h ^ Z_TURN;
    }

    inline void unmakeMove(const Undo& u) {
        int from = mvFrom(u.m), to = mvTo(u.m), cas = mvCastle(u.m);
        board[from] = u.pc;
        board[to] = u.captured;
        if (u.epSq >= 0) board[(int)u.epSq] = u.epPiece;
        if (cas) {
            int rf = cas == 1 ? to + 1 : to - 2;
            int rt = cas == 1 ? to - 1 : to + 1;
            board[rf] = board[rt]; board[rt] = 0;
        }
        kingSq[0] = u.kingSq0; kingSq[1] = u.kingSq1;
        castling = u.castling; ep = u.ep;
        halfmove = u.halfmove; fullmove = u.fullmove;
        hash = u.hash; turn ^= 1;
    }

    bool isPseudoLegal(uint32_t m) const {
        if (!m) return false;
        uint32_t buf[256];
        int n = genMoves(buf, false);
        for (int i = 0; i < n; i++) if (buf[i] == m) return true;
        return false;
    }

    uint32_t uciToMove(const std::string& s) {
        if (s.size() < 4) return 0;
        int from = algToSq(s.substr(0, 2)), to = algToSq(s.substr(2, 2));
        if (from < 0 || to < 0) return 0;
        int pr = 0;
        if (s.size() > 4) {
            char ch = (char)std::tolower((unsigned char)s[4]);
            if (ch == 'q') pr = Q; else if (ch == 'r') pr = R;
            else if (ch == 'b') pr = B; else if (ch == 'n') pr = N;
        }
        uint32_t buf[256];
        int n = genMoves(buf, false);
        Undo u;
        for (int i = 0; i < n; i++) {
            uint32_t m = buf[i];
            if (mvFrom(m) == from && mvTo(m) == to && mvPromo(m) == pr) {
                makeMove(m, u);
                bool illegal = isAttacked(kingSq[turn ^ 1], turn);
                unmakeMove(u);
                if (!illegal) return m;
            }
        }
        return 0;
    }
};

struct NnueNet {
    static constexpr int H = 256, FEAT = 768, QA = 255, QB = 64, SCALE = 400;
    static constexpr size_t EXPECTED_BYTES = (FEAT * H + H + H * 2 + 1) * 2;
    std::vector<int16_t> ftW, ftB, outW;
    int16_t outB = 0;
    bool loaded = false;

    bool loadFile(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        auto sz = (size_t)f.tellg();
        if (sz != EXPECTED_BYTES) return false;
        f.seekg(0);
        ftW.resize(FEAT * H); ftB.resize(H); outW.resize(H * 2);
        f.read(reinterpret_cast<char*>(ftW.data()), FEAT * H * 2);
        f.read(reinterpret_cast<char*>(ftB.data()), H * 2);
        f.read(reinterpret_cast<char*>(outW.data()), H * 2 * 2);
        f.read(reinterpret_cast<char*>(&outB), 2);
        loaded = f.good();
        return loaded;
    }

    int evaluate(const Position& pos) const {
        int32_t accW[H], accB[H];
        for (int h = 0; h < H; h++) { accW[h] = ftB[h]; accB[h] = ftB[h]; }
        for (int sq = 0; sq < 64; sq++) {
            int pc = pos.board[sq];
            if (!pc) continue;
            int pt = (pc & 7) - 1;
            bool blk = (pc >> 3) == 1;
            const int16_t* wRow = &ftW[((blk ? 384 : 0) + pt * 64 + (sq ^ 56)) * H];
            const int16_t* bRow = &ftW[((blk ? 0 : 384) + pt * 64 + sq) * H];
            for (int h = 0; h < H; h++) { accW[h] += wRow[h]; accB[h] += bRow[h]; }
        }
        const int32_t* us   = pos.turn == 0 ? accW : accB;
        const int32_t* them = pos.turn == 0 ? accB : accW;
        int64_t sum = 0;
        for (int h = 0; h < H; h++) {
            int32_t cu = std::clamp(us[h], 0, QA);
            int32_t ct = std::clamp(them[h], 0, QA);
            sum += (int64_t)cu * cu * outW[h] + (int64_t)ct * ct * outW[H + h];
        }
        int cp = (int)(((double)sum / QA + outB) * SCALE / (QA * QB));
        return std::clamp(cp, -85000, 85000);
    }
};

constexpr int PAWN_TT_SIZE = 1 << 14;
constexpr int PAWN_TT_MASK = PAWN_TT_SIZE - 1;
struct PawnEntry {
    uint64_t key = 0;
    uint64_t wPass = 0, bPass = 0;
    int16_t mg = 0, eg = 0;
    uint8_t valid = 0;
};
PawnEntry pawnTT[PAWN_TT_SIZE];

int evaluateHce(const Position& pos) {
    const int8_t* b = pos.board;
    int mg = 0, eg = 0, phase = 0;
    int wB = 0, bB = 0, wN = 0, bN = 0, wBSq = -1, bBSq = -1;
    int wp[16], bp[16], pw[16], pb[16], pcs[32];
    int wpCnt = 0, bpCnt = 0, pwCnt = 0, pbCnt = 0, pcCnt = 0;
    int wF[8] = {}, bF[8] = {}, pawnCol[4] = {};
    uint8_t patk[64] = {}, kzone[64] = {};
    uint64_t pawnKey = 0;

    int wk = pos.kingSq[0], bk = pos.kingSq[1];
    int wkR = wk >> 3, wkC = wk & 7, bkR = bk >> 3, bkC = bk & 7;
    for (int r = std::max(0, wkR - 2); r <= std::min(7, wkR + 1); r++)
        for (int c = std::max(0, wkC - 1); c <= std::min(7, wkC + 1); c++)
            kzone[(r << 3) | c] |= 1;
    for (int r = std::max(0, bkR - 1); r <= std::min(7, bkR + 2); r++)
        for (int c = std::max(0, bkC - 1); c <= std::min(7, bkC + 1); c++)
            kzone[(r << 3) | c] |= 2;

    int wKU = 0, wKA = 0, bKU = 0, bKA = 0;
    bool wHasQ = false, bHasQ = false;
    int wRC = 0, bRC = 0, wR0 = -1, wR1 = -1, bR0 = -1, bR1 = -1, wR7 = 0, bR7 = 0;
    int wMgMat = 0, bMgMat = 0, wEgMat = 0, bEgMat = 0;

    for (int i = 0; i < 64; i++) {
        int pc = b[i];
        if (!pc) continue;
        int t = pc & 7;
        bool blk = (pc >> 3) == 1;
        int idx = t * 64 + (blk ? (i ^ 56) : i);
        if (t != P && t != K) {
            pcs[pcCnt++] = i;
            if (t == N) { phase += 1; if (blk) bN++; else wN++; }
            else if (t == B) { phase += 1; if (blk) { bB++; bBSq = i; } else { wB++; wBSq = i; } }
            else if (t == R) {
                phase += 2;
                if (blk) { if (bRC == 0) bR0 = i; else if (bRC == 1) bR1 = i; bRC++; }
                else     { if (wRC == 0) wR0 = i; else if (wRC == 1) wR1 = i; wRC++; }
            } else if (t == Q) { phase += 4; if (blk) bHasQ = true; else wHasQ = true; }
        }
        if (blk) { mg -= FLAT_MG[idx]; eg -= FLAT_EG[idx]; if (t != K) { bMgMat += MG_VAL[t]; bEgMat += EG_VAL[t]; } }
        else     { mg += FLAT_MG[idx]; eg += FLAT_EG[idx]; if (t != K) { wMgMat += MG_VAL[t]; wEgMat += EG_VAL[t]; } }

        if (t == P) {
            pawnKey ^= Z_PIECES[pc * 64 + i];
            int r = i >> 3, c = i & 7;
            pawnCol[(blk ? 2 : 0) + ((r + c) & 1)]++;
            if (blk) {
                bp[bpCnt++] = i; bF[c]++;
                if (r < 7) { if (c > 0) patk[i + 7] |= 2; if (c < 7) patk[i + 9] |= 2; }
            } else {
                wp[wpCnt++] = i; wF[c]++;
                if (r > 0) { if (c > 0) patk[i - 9] |= 1; if (c < 7) patk[i - 7] |= 1; }
            }
        }
    }

    int cp = std::min(phase, 24);
    if (wB >= 2) { mg += 34; eg += 50; }
    if (bB >= 2) { mg -= 34; eg -= 50; }
    if (wB == 1 && bB == 1 && (((wBSq >> 3) + (wBSq & 7)) & 1) != (((bBSq >> 3) + (bBSq & 7)) & 1)) {
        if (mg > 0) mg -= 12; else if (mg < 0) mg += 12;
    }
    int totP = wpCnt + bpCnt;
    if (wN || bN || wB || bB) {
        int adj = (wN - bN) * (totP - 8) * 3 + (wB - bB) * (8 - totP) * 3;
        mg += adj; eg += adj;
    }

    PawnEntry& pe = pawnTT[pawnKey & PAWN_TT_MASK];
    uint64_t wPass = 0, bPass = 0;
    if (pe.valid && pe.key == pawnKey) {
        mg += pe.mg; eg += pe.eg;
        wPass = pe.wPass; bPass = pe.bPass;
        for (int i = 0; i < wpCnt; i++) if (wPass & (1ULL << wp[i])) pw[pwCnt++] = wp[i];
        for (int i = 0; i < bpCnt; i++) if (bPass & (1ULL << bp[i])) pb[pbCnt++] = bp[i];
    } else {
        int pMg = 0, pEg = 0;
        for (int i = 0; i < wpCnt; i++) {
            int sq = wp[i], r = sq >> 3, c = sq & 7;
            if (wF[c] > 1) { pMg -= 12; pEg -= 20; }
            bool nb = (c > 0 && wF[c - 1]) || (c < 7 && wF[c + 1]);
            if (!nb) { pMg -= 16; pEg -= 20; if (!bF[c]) pMg -= 8; }
            else {
                if ((patk[sq] & 3) == 1) { pMg += 8; pEg += 9; }
                bool sup = false;
                for (int rr = r; rr <= 6; rr++)
                    if ((c > 0 && b[rr * 8 + c - 1] == P) || (c < 7 && b[rr * 8 + c + 1] == P)) { sup = true; break; }
                if (!sup && r > 1 && (patk[sq - 8] & 2)) { pMg -= 12; pEg -= 14; if (!bF[c]) pMg -= 8; }
            }
            if ((c > 0 && b[sq - 1] == P) || (c < 7 && b[sq + 1] == P)) { pMg += 7; pEg += 11; }
            bool passed = true;
            for (int br = 0; br < r; br++)
                if ((c > 0 && b[br * 8 + c - 1] == (P|8)) || b[br * 8 + c] == (P|8) || (c < 7 && b[br * 8 + c + 1] == (P|8))) { passed = false; break; }
            if (passed) {
                int adv = 6 - r;
                pMg += PASSED_MG[adv]; pEg += PASSED_EG[adv];
                if (patk[sq] & 1) { pMg += 12; pEg += 24; }
                if (c >= 2 && c <= 5) { pMg += 10; pEg += 16; }
                pw[pwCnt++] = sq; wPass |= (1ULL << sq);
            }
        }
        for (int i = 0; i < bpCnt; i++) {
            int sq = bp[i], r = sq >> 3, c = sq & 7;
            if (bF[c] > 1) { pMg += 12; pEg += 20; }
            bool nb = (c > 0 && bF[c - 1]) || (c < 7 && bF[c + 1]);
            if (!nb) { pMg += 16; pEg += 20; if (!wF[c]) pMg += 8; }
            else {
                if ((patk[sq] & 3) == 2) { pMg -= 8; pEg -= 9; }
                bool sup = false;
                for (int rr = r; rr >= 1; rr--)
                    if ((c > 0 && b[rr * 8 + c - 1] == (P|8)) || (c < 7 && b[rr * 8 + c + 1] == (P|8))) { sup = true; break; }
                if (!sup && r < 6 && (patk[sq + 8] & 1)) { pMg += 12; pEg += 14; if (!wF[c]) pMg += 8; }
            }
            if ((c > 0 && b[sq - 1] == (P|8)) || (c < 7 && b[sq + 1] == (P|8))) { pMg -= 7; pEg -= 11; }
            bool passed = true;
            for (int br = r + 1; br < 8; br++)
                if ((c > 0 && b[br * 8 + c - 1] == P) || b[br * 8 + c] == P || (c < 7 && b[br * 8 + c + 1] == P)) { passed = false; break; }
            if (passed) {
                int adv = r - 1;
                pMg -= PASSED_MG[adv]; pEg -= PASSED_EG[adv];
                if (patk[sq] & 2) { pMg -= 12; pEg -= 24; }
                if (c >= 2 && c <= 5) { pMg -= 10; pEg -= 16; }
                pb[pbCnt++] = sq; bPass |= (1ULL << sq);
            }
        }
        pe = {pawnKey, wPass, bPass, (int16_t)pMg, (int16_t)pEg, 1};
        mg += pMg; eg += pEg;
    }

    int wPF = 0, bPF = 0;
    for (int i = 0; i < pwCnt; i++) wPF |= 1 << (pw[i] & 7);
    for (int i = 0; i < pbCnt; i++) bPF |= 1 << (pb[i] & 7);
    for (int i = 0; i < pwCnt; i++) {
        int sq = pw[i], r = sq >> 3, c = sq & 7, adv = 6 - r;
        if (r > 0) {
            int ah = b[sq - 8];
            if (!ah) { mg += 8; eg += 18; }
            else if ((ah >> 3) == 1 && ((ah & 7) == N || (ah & 7) == B)) { mg -= 10; eg -= 16 + adv * 3; }
        }
        if ((c > 0 && (wPF & (1 << (c - 1)))) || (c < 7 && (wPF & (1 << (c + 1))))) {
            mg += 18 + adv * 6; eg += 32 + adv * 14;
            if (adv >= 3 && (patk[sq] & 1)) eg += 28 + adv * 10;
        }
        eg += (std::max(bkR, std::abs(bkC - c)) - std::max(wkR, std::abs(wkC - c))) * adv * 4;
        for (int rr = r + 1; rr < 8; rr++) { int bl = b[rr * 8 + c]; if (bl) { if (bl == R) { mg += 12; eg += 24; } else if (bl == (R|8)) { mg -= 12; eg -= 24; } break; } }
    }
    for (int i = 0; i < pbCnt; i++) {
        int sq = pb[i], r = sq >> 3, c = sq & 7, adv = r - 1;
        if (r < 7) {
            int ah = b[sq + 8];
            if (!ah) { mg -= 8; eg -= 18; }
            else if ((ah >> 3) == 0 && ((ah & 7) == N || (ah & 7) == B)) { mg += 10; eg += 16 + adv * 3; }
        }
        if ((c > 0 && (bPF & (1 << (c - 1)))) || (c < 7 && (bPF & (1 << (c + 1))))) {
            mg -= 18 + adv * 6; eg -= 32 + adv * 14;
            if (adv >= 3 && (patk[sq] & 2)) eg -= 28 + adv * 10;
        }
        eg -= (std::max(7 - wkR, std::abs(wkC - c)) - std::max(7 - bkR, std::abs(bkC - c))) * adv * 4;
        for (int rr = r - 1; rr >= 0; rr--) { int ab = b[rr * 8 + c]; if (ab) { if (ab == (R|8)) { mg -= 12; eg -= 24; } else if (ab == R) { mg += 12; eg += 24; } break; } }
    }

    if (cp >= 12) {
        int ws = 0, bs = 0;
        for (int sq = 34; sq <= 37; sq++) if (!(patk[sq] & 2) && b[sq] != P) ws++;
        for (int sq = 42; sq <= 45; sq++) if (!(patk[sq] & 2) && b[sq] != P) ws++;
        for (int sq = 18; sq <= 21; sq++) if (!(patk[sq] & 1) && b[sq] != (P|8)) bs++;
        for (int sq = 26; sq <= 29; sq++) if (!(patk[sq] & 1) && b[sq] != (P|8)) bs++;
        mg += (ws - bs) * 4;
    }
    if (cp >= 16) {
        int wu = (b[57] == N) + (b[62] == N) + (b[58] == B) + (b[61] == B);
        mg -= wu * 12 + (b[51] == P) * 10 + (b[52] == P) * 10;
        if (wu >= 2 && wHasQ && b[59] != Q) mg -= 22;
        int bu = (b[1] == (N|8)) + (b[6] == (N|8)) + (b[2] == (B|8)) + (b[5] == (B|8));
        mg += bu * 12 + (b[11] == (P|8)) * 10 + (b[12] == (P|8)) * 10;
        if (bu >= 2 && bHasQ && b[3] != (Q|8)) mg += 22;
        if (pos.castling & (C_WK | C_WQ)) mg += 8;
        if (pos.castling & (C_BK | C_BQ)) mg -= 8;
    }

    for (int idx = 0; idx < pcCnt; idx++) {
        int i = pcs[idx], pc = b[i], t = pc & 7, own = pc >> 3, r = i >> 3, c = i & 7;
        bool blk = (own == 1);
        int eBit = blk ? 1 : 2, oBit = blk ? 2 : 1, kzMask = blk ? 1 : 2;
        if (patk[i] & eBit) { mg += blk ? 34 : -34; eg += blk ? 24 : -24; }
        else if (t == N || t == B) {
            if (patk[i] & oBit) { mg += blk ? -10 : 10; eg += blk ? -8 : 8; }
            else if ((blk && r >= 4) || (!blk && r <= 3)) mg += blk ? 8 : -8;
        }
        if (t == N) {
            int mob = 0, kz = 0, sc = 0, tb = 0;
            for (int k = 0; KNIGHT_TO[i][k] >= 0; k++) {
                int to = KNIGHT_TO[i][k], tp = b[to];
                if (!tp || (tp >> 3) != own) {
                    int ea = patk[to] & eBit;
                    if (!ea) mob++;
                    if (kzone[to] & kzMask) { kz++; if (!ea) sc++; }
                    if (tp) { int tt = tp & 7; if (tt == R) tb += 24; else if (tt == Q) tb += 36; }
                }
            }
            int mb = (mob - 4) * 5;
            if (blk) { mg -= mb + tb; eg -= mb + (tb >> 1); if (kz) { bKA++; bKU += (kz << 1) + (std::min(sc, 2) << 1); } }
            else     { mg += mb + tb; eg += mb + (tb >> 1); if (kz) { wKA++; wKU += (kz << 1) + (std::min(sc, 2) << 1); } }
            continue;
        }
        int d0 = t == R ? 4 : 0, d1 = t == B ? 4 : 8;
        int mob = 0, kz = 0, sc = 0, tb = 0;
        for (int d = d0; d < d1; d++) {
            for (int k = 0; RAYS[i][d][k] >= 0; k++) {
                int sq = RAYS[i][d][k], tp = b[sq], ea = patk[sq] & eBit, tz = kzone[sq] & kzMask;
                if (!tp) { if (!ea) mob++; if (tz) { kz++; if (!ea) sc++; } }
                else {
                    if ((tp >> 3) != own) {
                        mob++; if (tz) { kz++; if (!ea) sc++; }
                        int tt = tp & 7;
                        if (t == B) { if (tt == R) tb += 24; else if (tt == Q) tb += 36; }
                        else if (t == R && tt == Q) tb += 30;
                    }
                    break;
                }
            }
        }
        int mm = t == B ? 4 : t == R ? 2 : 1, em = t == B ? 4 : t == R ? 4 : 2;
        int kc = std::min(kz, 3), scc = std::min(sc, 2);
        if (blk) { mg -= mob * mm + tb; eg -= mob * em + (tb >> 1); if (kz) { bKA++; bKU += (t == Q ? 5 : t == R ? 3 : 2) * kc + (t == Q ? 3 : 2) * scc; } }
        else     { mg += mob * mm + tb; eg += mob * em + (tb >> 1); if (kz) { wKA++; wKU += (t == Q ? 5 : t == R ? 3 : 2) * kc + (t == Q ? 3 : 2) * scc; } }
        if (t == B) {
            int op = pawnCol[(blk ? 2 : 0) + ((r + c) & 1)];
            if (op > 3) { int pen = (op - 3) * 10; mg += blk ? pen : -pen; eg += blk ? pen : -pen; }
        } else if (t == R) {
            if (!wF[c] && !bF[c]) { mg += blk ? -30 : 30; eg += blk ? -24 : 24; }
            else if ((blk && !bF[c]) || (!blk && !wF[c])) { mg += blk ? -15 : 15; eg += blk ? -11 : 11; }
            if (!blk && r == 1) { wR7++; mg += 24; eg += 38; }
            else if (blk && r == 6) { bR7++; mg -= 24; eg -= 38; }
        }
    }
    if (wR7 >= 2) { mg += 34; eg += 44; }
    if (bR7 >= 2) { mg -= 34; eg -= 44; }

    auto connected = [&](int s0, int s1) {
        if (s0 < 0 || s1 < 0) return false;
        int r1 = s0 >> 3, c1 = s0 & 7, r2 = s1 >> 3, c2 = s1 & 7;
        if (r1 != r2 && c1 != c2) return false;
        int dr = (r2 > r1) - (r2 < r1), dc = (c2 > c1) - (c2 < c1);
        for (int r = r1 + dr, c = c1 + dc; r != r2 || c != c2; r += dr, c += dc)
            if (b[r * 8 + c]) return false;
        return true;
    };
    if (wRC >= 2 && connected(wR0, wR1)) { mg += 18; eg += 18; }
    if (bRC >= 2 && connected(bR0, bR1)) { mg -= 18; eg -= 18; }

    if (cp > 6) {
        if (cp >= 12) {
            if (wkC >= 2 && wkC <= 5 && !(pos.castling & (C_WK | C_WQ))) { mg -= 36; bKU += 3; }
            if (bkC >= 2 && bkC <= 5 && !(pos.castling & (C_BK | C_BQ))) { mg += 36; wKU += 3; }
        }
        if (wkR >= 6) {
            for (int dc = -1; dc <= 1; dc++) {
                int fc = wkC + dc; if (fc < 0 || fc > 7) continue;
                if (b[6 * 8 + fc] == P) mg += 15;
                else if (b[5 * 8 + fc] == P) mg += 8;
                else if (!wF[fc]) { int pen = !bF[fc] ? 24 : 15; mg -= bHasQ ? pen : (pen >> 1); bKU += !bF[fc] ? 3 : 2; }
            }
        } else bKU += 3;
        if (bkR <= 1) {
            for (int dc = -1; dc <= 1; dc++) {
                int fc = bkC + dc; if (fc < 0 || fc > 7) continue;
                if (b[1 * 8 + fc] == (P|8)) mg -= 15;
                else if (b[2 * 8 + fc] == (P|8)) mg -= 8;
                else if (!bF[fc]) { int pen = !wF[fc] ? 24 : 15; mg += wHasQ ? pen : (pen >> 1); wKU += !wF[fc] ? 3 : 2; }
            }
        } else wKU += 3;
        if (wKA >= 2 || (wHasQ && wKU >= 7)) { if (!wHasQ) wKU = std::max(0, wKU - 3); mg += KING_SAFETY_TABLE[std::min(wKU, 119)]; }
        if (bKA >= 2 || (bHasQ && bKU >= 7)) { if (!bHasQ) bKU = std::max(0, bKU - 3); mg -= KING_SAFETY_TABLE[std::min(bKU, 119)]; }
    }

    if (wEgMat > bEgMat + 300 && bpCnt == 0) {
        int kd = std::max(std::abs(wkR - bkR), std::abs(wkC - bkC));
        double cd = std::max(std::abs(bkR - 3.5), std::abs(bkC - 3.5));
        eg += (10 - kd) * 14 + (int)std::llround(cd * 24);
    } else if (bEgMat > wEgMat + 300 && wpCnt == 0) {
        int kd = std::max(std::abs(wkR - bkR), std::abs(wkC - bkC));
        double cd = std::max(std::abs(wkR - 3.5), std::abs(wkC - 3.5));
        eg -= (10 - kd) * 14 + (int)std::llround(cd * 24);
    }

    int score = (mg * cp + eg * (24 - cp)) / 24;
    if (wpCnt == 0 && bpCnt == 0) {
        if (score > 0 && wEgMat - bEgMat <= EG_VAL[B]) score /= 8;
        else if (score < 0 && bEgMat - wEgMat <= EG_VAL[B]) score /= 8;
    } else if (cp == 2 && wB == 1 && bB == 1 && (((wBSq >> 3) + (wBSq & 7)) & 1) != (((bBSq >> 3) + (bBSq & 7)) & 1)) {
        score /= 2;
    }
    score += pos.turn == 0 ? 14 : -14;
    return pos.turn == 0 ? score : -score;
}

int findLva(const int8_t* b, int sq, int color, int& outType) {
    int r = sq >> 3, c = sq & 7, base = color << 3;
    int pr = color == 0 ? r + 1 : r - 1;
    if (pr >= 0 && pr < 8) {
        int pp = base | P;
        if (c > 0 && b[pr * 8 + c - 1] == pp) { outType = P; return pr * 8 + c - 1; }
        if (c < 7 && b[pr * 8 + c + 1] == pp) { outType = P; return pr * 8 + c + 1; }
    }
    int np = base | N;
    for (int i = 0; KNIGHT_TO[sq][i] >= 0; i++)
        if (b[KNIGHT_TO[sq][i]] == np) { outType = N; return KNIGHT_TO[sq][i]; }
    int bp = base | B;
    for (int d = 0; d < 4; d++) for (int k = 0; RAYS[sq][d][k] >= 0; k++) {
        int p = b[RAYS[sq][d][k]]; if (p) { if (p == bp) { outType = B; return RAYS[sq][d][k]; } break; }
    }
    int rp = base | R;
    for (int d = 4; d < 8; d++) for (int k = 0; RAYS[sq][d][k] >= 0; k++) {
        int p = b[RAYS[sq][d][k]]; if (p) { if (p == rp) { outType = R; return RAYS[sq][d][k]; } break; }
    }
    int qp = base | Q;
    for (int d = 0; d < 8; d++) for (int k = 0; RAYS[sq][d][k] >= 0; k++) {
        int p = b[RAYS[sq][d][k]]; if (p) { if (p == qp) { outType = Q; return RAYS[sq][d][k]; } break; }
    }
    int kp = base | K;
    for (int i = 0; KING_TO[sq][i] >= 0; i++)
        if (b[KING_TO[sq][i]] == kp) { outType = K; return KING_TO[sq][i]; }
    return -1;
}

int see(const Position& pos, uint32_t m) {
    int from = mvFrom(m), to = mvTo(m), pr = mvPromo(m), ep = mvEp(m);
    int8_t atk = pos.board[from];
    if (!atk) return 0;
    int capVal = ep ? PIECE_VALUE[P] : (pos.board[to] ? PIECE_VALUE[pos.board[to] & 7] : 0);
    int prBonus = pr ? (PIECE_VALUE[pr] - PIECE_VALUE[P]) : 0;
    int8_t sb[64];
    std::memcpy(sb, pos.board, 64);
    sb[from] = 0;
    if (ep) sb[to + (pos.turn == 0 ? 8 : -8)] = 0;
    int onTo = pr ? pr : (atk & 7);
    sb[to] = (int8_t)((atk & 8) | onTo);
    int gain[32];
    gain[0] = capVal + prBonus;
    int d = 0, side = 1 - pos.turn;
    while (d < 30) {
        int lvaType = 0;
        int lvaSq = findLva(sb, to, side, lvaType);
        if (lvaSq < 0) break;
        d++;
        gain[d] = PIECE_VALUE[onTo] - gain[d - 1];
        if (std::max(-gain[d - 1], gain[d]) < 0) break;
        sb[lvaSq] = 0;
        onTo = lvaType;
        side ^= 1;
    }
    while (d > 0) { gain[d - 1] = -std::max(-gain[d - 1], gain[d]); d--; }
    return gain[0];
}

constexpr uint8_t TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3;
struct TTEntry {
    uint64_t key = 0;
    uint32_t move = 0;
    int32_t score = 0;
    uint8_t depth = 0;
    uint8_t flag = 0;
    uint8_t age = 0;
};
constexpr int EVAL_TT_SIZE = 1 << 17;
constexpr int EVAL_TT_MASK = EVAL_TT_SIZE - 1;
struct EvalEntry { uint64_t key = 0; int32_t score = 0; uint8_t valid = 0; };

struct Engine {
    std::vector<TTEntry> tt;
    size_t ttMask = 0;
    EvalEntry evalTT[EVAL_TT_SIZE];
    NnueNet nnue;
    uint8_t age = 1;
    uint32_t killers[MAX_PLY][2]{};
    int32_t history[16 * 64]{};
    int32_t capHist[16 * 64]{};
    uint32_t counterMove[64 * 64]{};
    uint32_t pvTable[MAX_PLY][MAX_PLY]{};
    int pvLen[MAX_PLY]{};
    uint64_t pathHash[256]{};
    std::vector<uint64_t> gameHist;

    std::atomic<bool> stopFlag{false};
    int64_t deadlineMs = 0;
    bool useDeadline = false;
    uint64_t nodes = 0;
    uint32_t rootBest = 0;

    Engine() { setHashMB(64); }

    void setHashMB(int mb) {
        mb = std::clamp(mb, 1, 512);
        size_t bytes = (size_t)mb * 1024 * 1024;
        size_t count = 1;
        while ((count * 2) * sizeof(TTEntry) <= bytes) count *= 2;
        tt.assign(count, TTEntry{});
        ttMask = count - 1;
    }

    void clearMemory() {
        std::fill(tt.begin(), tt.end(), TTEntry{});
        std::fill(std::begin(evalTT), std::end(evalTT), EvalEntry{});
        std::fill(std::begin(pawnTT), std::end(pawnTT), PawnEntry{});
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        std::memset(capHist, 0, sizeof(capHist));
        std::memset(counterMove, 0, sizeof(counterMove));
        age = 1;
    }

    static int64_t nowMs() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    inline int eval(const Position& pos) {
        EvalEntry& e = evalTT[pos.hash & EVAL_TT_MASK];
        if (e.valid && e.key == pos.hash) return e.score;
        int sc = nnue.loaded ? nnue.evaluate(pos) : evaluateHce(pos);
        e = {pos.hash, sc, 1};
        return sc;
    }

    inline bool isRepetition(const Position& pos, int ply) const {
        int seen = 0;
        for (int r = 2; r <= pos.halfmove; r += 2) {
            if (r <= ply) {
                if (pathHash[ply - r] == pos.hash) return true;
            } else {
                int idx = (int)gameHist.size() - (r - ply);
                if (idx < 0) break;
                if (gameHist[idx] == pos.hash && ++seen >= 2) return true;
            }
        }
        return false;
    }

    void ttStore(uint64_t key, int depth, int score, uint8_t flag, uint32_t move, int ply) {
        size_t s0 = key & ttMask, s1 = s0 ^ 1;
        size_t slot = s0;
        bool same = false;
        if (tt[s0].flag && tt[s0].key == key) { slot = s0; same = true; }
        else if (tt[s1].flag && tt[s1].key == key) { slot = s1; same = true; }
        else if (!tt[s0].flag) slot = s0;
        else if (!tt[s1].flag) slot = s1;
        else {
            int p0 = (tt[s0].age == age ? 1024 : 0) + tt[s0].depth;
            int p1 = (tt[s1].age == age ? 1024 : 0) + tt[s1].depth;
            slot = (p0 <= p1) ? s0 : s1;
        }
        if (!same || flag == TT_EXACT || tt[slot].age != age || depth + 2 >= tt[slot].depth) {
            if (score > MATE - MAX_PLY) score += ply;
            else if (score < -MATE + MAX_PLY) score -= ply;
            tt[slot].key = key;
            tt[slot].score = score;
            tt[slot].depth = (uint8_t)std::clamp(depth, 0, 255);
            tt[slot].flag = flag;
            tt[slot].age = age;
            if (move || !same) tt[slot].move = move;
        }
    }

    TTEntry* ttProbe(uint64_t key) {
        size_t s0 = key & ttMask;
        if (tt[s0].flag && tt[s0].key == key) return &tt[s0];
        size_t s1 = s0 ^ 1;
        if (tt[s1].flag && tt[s1].key == key) return &tt[s1];
        return nullptr;
    }

    inline void updateHist(int32_t& slot, int bonus) {
        int c = std::clamp(bonus, -16384, 16384);
        slot += c - (int)((int64_t)slot * std::abs(c) / 16384);
    }

    void scoreMoves(const Position& pos, uint32_t* mv, int* sc, int cnt,
                    uint32_t ttMove, int ply, uint32_t prevMv) {
        uint32_t cm = prevMv ? counterMove[(mvFrom(prevMv) << 6) | mvTo(prevMv)] : 0;
        uint32_t k0 = ply < MAX_PLY ? killers[ply][0] : 0;
        uint32_t k1 = ply < MAX_PLY ? killers[ply][1] : 0;
        for (int i = 0; i < cnt; i++) {
            uint32_t m = mv[i];
            if (m == ttMove) { sc[i] = 2000000; continue; }
            int f = mvFrom(m), t = mvTo(m), pr = mvPromo(m);
            int8_t pc = pos.board[f], cap = pos.board[t];
            if (cap || mvEp(m)) {
                int cv = cap ? PIECE_VALUE[cap & 7] : PIECE_VALUE[P];
                int av = PIECE_VALUE[pc & 7];
                int ch = capHist[pc * 64 + t] >> 4;
                if (cv >= av) sc[i] = 1100000 + cv * 10 - av + ch;
                else {
                    int s = see(pos, m);
                    sc[i] = s >= 0 ? 1050000 + s + ch : 400000 + s + ch;
                }
            } else if (pr) sc[i] = 950000 + pr * 100;
            else if (m == k0) sc[i] = 880000;
            else if (m == k1) sc[i] = 860000;
            else if (cm && m == cm) sc[i] = 840000;
            else sc[i] = 600000 + history[pc * 64 + t];
        }
    }

    static uint32_t pickBest(uint32_t* mv, int* sc, int i, int cnt) {
        int bi = i, bs = sc[i];
        for (int j = i + 1; j < cnt; j++) if (sc[j] > bs) { bs = sc[j]; bi = j; }
        if (bi != i) { std::swap(mv[i], mv[bi]); std::swap(sc[i], sc[bi]); }
        return mv[i];
    }

    inline bool checkTime() {
        if (stopFlag.load(std::memory_order_relaxed)) return true;
        if (useDeadline && (nodes & 4095) == 0 && nowMs() >= deadlineMs) {
            stopFlag.store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    int qsearch(Position& pos, int alpha, int beta, int ply, uint32_t prevMv) {
        if (checkTime()) return 0;
        nodes++;
        if (ply >= MAX_PLY - 1) return eval(pos);
        TTEntry* te = ttProbe(pos.hash);
        uint32_t ttMove = 0;
        if (te) {
            int ts = te->score;
            if (ts > MATE - MAX_PLY) ts -= ply;
            else if (ts < -MATE + MAX_PLY) ts += ply;
            if (te->move && pos.isPseudoLegal(te->move)) ttMove = te->move;
            if (te->flag == TT_EXACT || (te->flag == TT_LOWER && ts >= beta) || (te->flag == TT_UPPER && ts <= alpha))
                return ts;
        }
        bool inCheck = pos.isAttacked(pos.kingSq[pos.turn], 1 - pos.turn);
        int standPat = inCheck ? -INF : eval(pos);
        if (!inCheck) {
            if (standPat >= beta) return standPat;
            if (standPat > alpha) alpha = standPat;
        }
        uint32_t mv[256]; int sc[256];
        int cnt = pos.genMoves(mv, !inCheck);
        scoreMoves(pos, mv, sc, cnt, ttMove, ply, prevMv);
        int best = inCheck ? -INF : standPat, legal = 0;
        uint32_t bestMv = 0;
        Undo u;
        for (int i = 0; i < cnt; i++) {
            uint32_t m = pickBest(mv, sc, i, cnt);
            if (!inCheck && !mvPromo(m)) {
                int cap = pos.board[mvTo(m)];
                int cv = cap ? PIECE_VALUE[cap & 7] : PIECE_VALUE[P];
                if (standPat + cv + 180 <= alpha || see(pos, m) < 0) continue;
            }
            pos.makeMove(m, u);
            if (pos.isAttacked(pos.kingSq[pos.turn ^ 1], pos.turn)) { pos.unmakeMove(u); continue; }
            legal++;
            int val = -qsearch(pos, -beta, -alpha, ply + 1, m);
            pos.unmakeMove(u);
            if (stopFlag.load(std::memory_order_relaxed)) return 0;
            if (val > best) {
                best = val; bestMv = m;
                if (val > alpha) { alpha = val; if (val >= beta) { ttStore(pos.hash, 0, val, TT_LOWER, m, ply); return val; } }
            }
        }
        if (inCheck && legal == 0) return -MATE + ply;
        ttStore(pos.hash, 0, best, bestMv ? TT_EXACT : TT_UPPER, bestMv, ply);
        return best;
    }

    int negamax(Position& pos, int depth, int alpha, int beta, int ply, uint32_t prevMv, bool allowNull) {
        if (ply < MAX_PLY) pvLen[ply] = ply;
        if (checkTime()) return 0;
        if (ply > 0) {
            if (pos.halfmove >= 100 || isRepetition(pos, ply)) return 0;
            alpha = std::max(alpha, -MATE + ply);
            beta = std::min(beta, MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }
        bool inCheck = pos.isAttacked(pos.kingSq[pos.turn], 1 - pos.turn);
        if (inCheck && ply < MAX_PLY - 2) depth++;
        if (depth <= 0 || ply >= MAX_PLY - 1) return qsearch(pos, alpha, beta, ply, prevMv);

        bool isPv = (beta - alpha) > 1;
        int origAlpha = alpha;
        nodes++;
        pathHash[ply] = pos.hash;

        TTEntry* te = ttProbe(pos.hash);
        uint32_t ttMove = 0;
        if (te) {
            int ttScore = te->score;
            if (ttScore > MATE - MAX_PLY) ttScore -= ply;
            else if (ttScore < -MATE + MAX_PLY) ttScore += ply;
            if (te->move && pos.isPseudoLegal(te->move)) ttMove = te->move;
            if (!isPv && te->depth >= depth) {
                if (te->flag == TT_EXACT ||
                    (te->flag == TT_LOWER && ttScore >= beta) ||
                    (te->flag == TT_UPPER && ttScore <= alpha))
                    return ttScore;
            }
        }

        int staticEval = inCheck ? -INF : eval(pos);
        if (!inCheck && !isPv && std::abs(beta) < MATE - MAX_PLY) {
            if (depth <= 6 && staticEval - 80 * depth >= beta) return staticEval;
            if (allowNull && depth >= 3 && staticEval >= beta) {
                bool hasNonPawn = false;
                for (int sq = 0; sq < 64; sq++) {
                    int p = pos.board[sq];
                    if (p && (p >> 3) == pos.turn && (p & 7) != P && (p & 7) != K) { hasNonPawn = true; break; }
                }
                if (hasNonPawn) {
                    int8_t oldEp = (int8_t)pos.ep;
                    int oldHm = pos.halfmove;
                    uint64_t oldH = pos.hash;
                    if (pos.ep >= 0) pos.hash ^= Z_EP[pos.ep & 7];
                    pos.ep = -1; pos.turn ^= 1; pos.hash ^= Z_TURN; pos.halfmove++;
                    int Rred = 2 + depth / 4 + std::min(3, (staticEval - beta) / 200);
                    int ns = -negamax(pos, depth - 1 - Rred, -beta, -beta + 1, ply + 1, 0, false);
                    pos.ep = oldEp; pos.halfmove = oldHm; pos.hash = oldH; pos.turn ^= 1;
                    if (stopFlag.load(std::memory_order_relaxed)) return 0;
                    if (ns >= beta) return ns >= MATE - MAX_PLY ? beta : ns;
                }
            }
        }

        if (depth >= 4 && !ttMove) depth--;

        uint32_t mv[256]; int sc[256];
        uint32_t quiets[128], caps[64];
        int qCnt = 0, cCnt = 0;
        int cnt = pos.genMoves(mv, false);
        scoreMoves(pos, mv, sc, cnt, ttMove, ply, prevMv);

        int bestScore = -INF, legal = 0;
        uint32_t bestMv = 0;
        Undo u;
        for (int i = 0; i < cnt; i++) {
            uint32_t m = pickBest(mv, sc, i, cnt);
            int f = mvFrom(m), t = mvTo(m);
            int8_t pc = pos.board[f];
            bool isCap = pos.board[t] != 0 || mvEp(m) != 0;
            bool isQuiet = !isCap && mvPromo(m) == 0;

            if (!isPv && !inCheck && legal > 0 && isQuiet && depth <= 3 && staticEval + 140 * depth <= alpha && !mvPromo(m))
                continue;

            pos.makeMove(m, u);
            if (pos.isAttacked(pos.kingSq[pos.turn ^ 1], pos.turn)) { pos.unmakeMove(u); continue; }
            legal++;
            bool givesCheck = pos.isAttacked(pos.kingSq[pos.turn], 1 - pos.turn);

            int val;
            if (legal == 1) {
                val = -negamax(pos, depth - 1, -beta, -alpha, ply + 1, m, true);
            } else {
                int red = 0;
                if (depth >= 3 && legal >= 3 && isQuiet && !inCheck && !givesCheck) {
                    red = LMR[std::min(depth, 63)][std::min(legal, 63)];
                    if (isPv) red = std::max(0, red - 1);
                    if (m == killers[ply][0] || m == killers[ply][1]) red = std::max(0, red - 1);
                    red = std::clamp(red, 0, depth - 2);
                }
                val = -negamax(pos, depth - 1 - red, -alpha - 1, -alpha, ply + 1, m, true);
                if (val > alpha && red > 0)
                    val = -negamax(pos, depth - 1, -alpha - 1, -alpha, ply + 1, m, true);
                if (val > alpha && val < beta)
                    val = -negamax(pos, depth - 1, -beta, -alpha, ply + 1, m, true);
            }
            pos.unmakeMove(u);
            if (stopFlag.load(std::memory_order_relaxed)) return 0;

            if (val > bestScore) {
                bestScore = val; bestMv = m;
                if (val > alpha) {
                    alpha = val;
                    if (ply < MAX_PLY) {
                        pvTable[ply][ply] = m;
                        int nextLen = ply + 1 < MAX_PLY ? pvLen[ply + 1] : ply + 1;
                        for (int j = ply + 1; j < nextLen && j < MAX_PLY; j++) pvTable[ply][j] = pvTable[ply + 1][j];
                        pvLen[ply] = nextLen;
                    }
                    if (val >= beta) {
                        int bonus = depth * depth;
                        if (isQuiet) {
                            if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
                            if (prevMv) counterMove[(mvFrom(prevMv) << 6) | mvTo(prevMv)] = m;
                            updateHist(history[pc * 64 + t], bonus);
                            for (int qi = 0; qi < qCnt; qi++) {
                                uint32_t qm = quiets[qi];
                                updateHist(history[pos.board[mvFrom(qm)] * 64 + mvTo(qm)], -bonus);
                            }
                        } else if (isCap) {
                            updateHist(capHist[pc * 64 + t], bonus);
                            for (int ci = 0; ci < cCnt; ci++) {
                                uint32_t cm = caps[ci];
                                updateHist(capHist[pos.board[mvFrom(cm)] * 64 + mvTo(cm)], -bonus);
                            }
                        }
                        break;
                    }
                }
            }
            if (isQuiet && qCnt < 128) quiets[qCnt++] = m;
            else if (isCap && cCnt < 64) caps[cCnt++] = m;
        }

        if (legal == 0) return inCheck ? (-MATE + ply) : 0;
        uint8_t flag = bestScore <= origAlpha ? TT_UPPER : (bestScore >= beta ? TT_LOWER : TT_EXACT);
        ttStore(pos.hash, depth, bestScore, flag, bestMv, ply);
        return bestScore;
    }

    static std::string formatScore(int sc) {
        if (std::abs(sc) > MATE - MAX_PLY) {
            int plies = std::max(1, MATE - std::abs(sc));
            int moves = (plies + 1) / 2;
            return std::string("mate ") + (sc > 0 ? "" : "-") + std::to_string(moves);
        }
        return "cp " + std::to_string(sc);
    }

    void search(Position pos, int timeMs, int maxDepth, bool infinite) {
        int64_t t0 = nowMs();
        nodes = 0;
        age = (uint8_t)((age + 1) & 255);
        stopFlag.store(false, std::memory_order_relaxed);
        useDeadline = !infinite && timeMs > 0;
        deadlineMs = t0 + std::max(10, timeMs);

        for (int i = 0; i < 16 * 64; i++) { history[i] >>= 1; capHist[i] >>= 1; }
        std::memset(killers, 0, sizeof(killers));

        uint32_t raw[256], leg[256];
        int rn = pos.genMoves(raw, false), ln = 0;
        Undo u;
        for (int i = 0; i < rn; i++) {
            pos.makeMove(raw[i], u);
            if (!pos.isAttacked(pos.kingSq[pos.turn ^ 1], pos.turn)) leg[ln++] = raw[i];
            pos.unmakeMove(u);
        }
        if (ln == 0) {
            std::cout << "bestmove 0000\n" << std::flush;
            return;
        }
        rootBest = leg[0];
        int bestScore = 0;
        int limitDepth = std::clamp(maxDepth, 1, MAX_PLY - 2);
        if (ln == 1 && !infinite) limitDepth = std::min(limitDepth, 2);

        for (int d = 1; d <= limitDepth; d++) {
            int alpha = -INF, beta = INF, win = 24;
            if (d >= 4 && std::abs(bestScore) < 800) {
                alpha = std::max(-INF, bestScore - win);
                beta  = std::min(INF, bestScore + win);
            }
            int sc = 0;
            while (true) {
                sc = negamax(pos, d, alpha, beta, 0, 0, true);
                if (stopFlag.load(std::memory_order_relaxed)) break;
                if (sc <= alpha) { win = win * 2 + 12; alpha = win > 450 ? -INF : std::max(-INF, sc - win); }
                else if (sc >= beta) { win = win * 2 + 12; beta = win > 450 ? INF : std::min(INF, sc + win); }
                else break;
            }
            if (stopFlag.load(std::memory_order_relaxed)) break;
            bestScore = sc;
            if (pvLen[0] > 0 && pvTable[0][0]) rootBest = pvTable[0][0];
            int64_t elapsed = std::max<int64_t>(1, nowMs() - t0);
            uint64_t nps = nodes * 1000 / (uint64_t)elapsed;
            std::cout << "info depth " << d << " score " << formatScore(bestScore)
                      << " nodes " << nodes << " nps " << nps << " time " << elapsed << " pv";
            for (int i = 0; i < pvLen[0]; i++) std::cout << " " << moveToUci(pvTable[0][i]);
            std::cout << "\n" << std::flush;
            if (!infinite && std::abs(bestScore) > MATE - MAX_PLY && MATE - std::abs(bestScore) <= d + 1) break;
        }
        std::cout << "bestmove " << moveToUci(rootBest) << "\n" << std::flush;
    }
};

} // namespace chessbek

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    chessbek::initTables();
    chessbek::Engine eng;
    chessbek::Position pos;
    pos.setStartpos();

    std::thread searchThread;
    auto joinSearch = [&]() {
        eng.stopFlag.store(true, std::memory_order_relaxed);
        if (searchThread.joinable()) searchThread.join();
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string cmd;
        if (!(ss >> cmd)) continue;
        if (cmd == "uci") {
            std::cout << "id name Chessbek Engine\n"
                      << "id author Chessbek Studio\n"
                      << "option name Hash type spin default 64 min 1 max 512\n"
                      << "option name Clear Hash type button\n"
                      << "option name EvalFile type string default <empty>\n"
                      << "uciok\n" << std::flush;
        } else if (cmd == "isready") {
            std::cout << "readyok\n" << std::flush;
        } else if (cmd == "setoption") {
            std::string tok, name, val;
            bool inName = false, inVal = false;
            while (ss >> tok) {
                if (tok == "name") { inName = true; inVal = false; continue; }
                if (tok == "value") { inName = false; inVal = true; continue; }
                if (inName) name += (name.empty() ? "" : " ") + tok;
                else if (inVal) val += (val.empty() ? "" : " ") + tok;
            }
            if (name == "Hash") { joinSearch(); eng.setHashMB(std::atoi(val.c_str())); }
            else if (name == "Clear Hash") { joinSearch(); eng.clearMemory(); }
            else if (name == "EvalFile" && !val.empty() && val != "<empty>") {
                joinSearch();
                eng.nnue.loadFile(val);
            }
        } else if (cmd == "ucinewgame") {
            joinSearch();
            eng.clearMemory();
            pos.setStartpos();
            eng.gameHist.clear();
        } else if (cmd == "position") {
            joinSearch();
            std::string sub;
            ss >> sub;
            eng.gameHist.clear();
            if (sub == "startpos") {
                pos.setStartpos();
            } else if (sub == "fen") {
                std::string fen, tok;
                while (ss >> tok && tok != "moves") fen += (fen.empty() ? "" : " ") + tok;
                pos.loadFen(fen);
                if (tok == "moves") {
                    std::string ms;
                    while (ss >> ms) {
                        uint32_t m = pos.uciToMove(ms);
                        if (!m) break;
                        eng.gameHist.push_back(pos.hash);
                        chessbek::Undo u;
                        pos.makeMove(m, u);
                    }
                    continue;
                }
            }
            std::string tok;
            while (ss >> tok && tok != "moves") {}
            if (tok == "moves") {
                std::string ms;
                while (ss >> ms) {
                    uint32_t m = pos.uciToMove(ms);
                    if (!m) break;
                    eng.gameHist.push_back(pos.hash);
                    chessbek::Undo u;
                    pos.makeMove(m, u);
                }
            }
        } else if (cmd == "go") {
            joinSearch();
            int movetime = -1, wtime = -1, btime = -1, winc = 0, binc = 0, mtg = -1, depth = 32;
            bool infinite = false;
            std::string tok;
            while (ss >> tok) {
                if (tok == "movetime") ss >> movetime;
                else if (tok == "wtime") ss >> wtime;
                else if (tok == "btime") ss >> btime;
                else if (tok == "winc") ss >> winc;
                else if (tok == "binc") ss >> binc;
                else if (tok == "movestogo") ss >> mtg;
                else if (tok == "depth") ss >> depth;
                else if (tok == "infinite") infinite = true;
            }
            int alloc = 1500;
            if (infinite) alloc = 0;
            else if (movetime >= 0) alloc = std::max(10, movetime - 15);
            else if (wtime >= 0 || btime >= 0) {
                int rem = pos.turn == 0 ? (wtime >= 0 ? wtime : btime) : (btime >= 0 ? btime : wtime);
                int inc = pos.turn == 0 ? winc : binc;
                int div = mtg > 0 ? mtg : 30;
                alloc = std::clamp(rem / div + inc * 7 / 10, 15, std::max(15, rem / 3));
            } else {
                alloc = 600000;
            }
            chessbek::Position copyPos = pos;
            searchThread = std::thread([&eng, copyPos, alloc, depth, infinite]() {
                eng.search(copyPos, alloc, depth, infinite);
            });
        } else if (cmd == "stop") {
            joinSearch();
        } else if (cmd == "quit") {
            joinSearch();
            break;
        }
    }
    joinSearch();
    return 0;
}
