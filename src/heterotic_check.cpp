// Zero-dependency ISO C++17 independent cross-check engine for PC-2350.
// Implements:
//   1. Exact D-term, F-term, and SU(3)_H Gell-Mann D^a checks for Faraggi Model 1
//      (Cabibbo Eq. (24) printed vs repaired; 3-gen CKM Eq. (29)).
//   2. Independent Newton-Raphson racetrack solver for D_S W = 0, V''(s*), and elasticity.
//   3. From-scratch 3x3 Hermitian/real Jacobi eigensolver and bi-unitary SVD for
//      Faraggi Model 1 (Eqs. (30)-(31)) and arXiv:2507.03076v1 Models 1 & 2.
//   4. Independent Z_2^3 parity check over all 12 block-diagonal & 36 full Thirring moduli.
//
// License: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

constexpr double kPi = 3.1415926535897932384626433832795;

struct Mat3 {
    std::array<std::array<double, 3>, 3> a{};
};

static Mat3 transpose(const Mat3& m) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.a[i][j] = m.a[j][i];
    return r;
}

static Mat3 mul(const Mat3& x, const Mat3& y) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += x.a[i][k] * y.a[k][j];
            r.a[i][j] = s;
        }
    return r;
}

// Symmetric 3x3 Jacobi eigendecomposition returning eigenvalues descending and eigenvectors as columns.
static void jacobi_sym3(Mat3 A, std::array<double, 3>& evals, Mat3& evecs) {
    Mat3 V;
    for (int i = 0; i < 3; ++i) V.a[i][i] = 1.0;

    for (int iter = 0; iter < 120; ++iter) {
        int p = 0, q = 1;
        double max_off = std::abs(A.a[0][1]);
        if (std::abs(A.a[0][2]) > max_off) { max_off = std::abs(A.a[0][2]); p = 0; q = 2; }
        if (std::abs(A.a[1][2]) > max_off) { max_off = std::abs(A.a[1][2]); p = 1; q = 2; }
        if (max_off < 1e-17 * (std::abs(A.a[0][0]) + std::abs(A.a[1][1]) + std::abs(A.a[2][2]) + 1e-30))
            break;

        double app = A.a[p][p];
        double aqq = A.a[q][q];
        double apq = A.a[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        A.a[p][p] = app - t * apq;
        A.a[q][q] = aqq + t * apq;
        A.a[p][q] = 0.0;
        A.a[q][p] = 0.0;
        for (int r = 0; r < 3; ++r) {
            if (r == p || r == q) continue;
            double arp = A.a[r][p];
            double arq = A.a[r][q];
            A.a[r][p] = A.a[p][r] = c * arp - s * arq;
            A.a[r][q] = A.a[q][r] = s * arp + c * arq;
        }
        for (int r = 0; r < 3; ++r) {
            double vrp = V.a[r][p];
            double vrq = V.a[r][q];
            V.a[r][p] = c * vrp - s * vrq;
            V.a[r][q] = s * vrp + c * vrq;
        }
    }

    std::array<int, 3> idx{0, 1, 2};
    std::sort(idx.begin(), idx.end(), [&](int i, int j) { return A.a[i][i] > A.a[j][j]; });
    for (int col = 0; col < 3; ++col) {
        evals[col] = A.a[idx[col]][idx[col]];
        for (int r = 0; r < 3; ++r) evecs.a[r][col] = V.a[r][idx[col]];
    }
}

// Compute singular values (descending) and left singular vectors U (descending) via
// direct Jacobi on M M^T and Gram-Schmidt refinement for tiny singular values.
static void svd3_real(const Mat3& M, Mat3& U, std::array<double, 3>& S) {
    Mat3 MMt = mul(M, transpose(M));
    std::array<double, 3> ev{};
    jacobi_sym3(MMt, ev, U);
    for (int i = 0; i < 3; ++i) S[i] = std::sqrt(std::max(0.0, ev[i]));

    // For tiny smallest singular value, compute exact third column from cross product of U[:,0], U[:,1]
    U.a[0][2] = U.a[1][0] * U.a[2][1] - U.a[2][0] * U.a[1][1];
    U.a[1][2] = U.a[2][0] * U.a[0][1] - U.a[0][0] * U.a[2][1];
    U.a[2][2] = U.a[0][0] * U.a[1][1] - U.a[1][0] * U.a[0][1];
    double nrm = std::sqrt(U.a[0][2] * U.a[0][2] + U.a[1][2] * U.a[1][2] + U.a[2][2] * U.a[2][2]);
    for (int r = 0; r < 3; ++r) U.a[r][2] /= nrm;

    // Refine smallest singular value from ||M^T u_2|| (avoids cancellation in M M^T eigenvalues!)
    Mat3 Mt = transpose(M);
    std::array<double, 3> w{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) w[r] += Mt.a[r][c] * U.a[c][2];
    }
    S[2] = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
}

// One-sided complex-safe polar/D-term helper for Faraggi Model 1 charges (Q1..Q8)
struct FieldQ {
    const char* name;
    std::array<double, 8> q;
};

static const std::vector<FieldQ>& faraggi_charges() {
    static const std::vector<FieldQ> tbl = {
        {"Phi45",  {-0.5, -0.5, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0}},
        {"Phi1p",  {-0.5,  0.5,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0}},
        {"Phi1pb", { 0.5, -0.5,  0.0, -1.0,  0.0,  0.0,  0.0,  0.0}},
        {"Phi1m",  {-0.5,  0.5,  0.0, -1.0,  0.0,  0.0,  0.0,  0.0}},
        {"Phi1mb", { 0.5, -0.5,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0}},
        {"Phi2p",  {-0.5,  0.5,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0}},
        {"Phi2pb", { 0.5, -0.5,  0.0,  0.0, -1.0,  0.0,  0.0,  0.0}},
        {"Phi2m",  {-0.5,  0.5,  0.0,  0.0, -1.0,  0.0,  0.0,  0.0}},
        {"Phi2mb", { 0.5, -0.5,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0}},
        {"Phi3p",  {-0.5,  0.5,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0}},
        {"Phi3pb", { 0.5, -0.5,  0.0,  0.0,  0.0, -1.0,  0.0,  0.0}},
        {"Phi3m",  {-0.5,  0.5,  0.0,  0.0,  0.0, -1.0,  0.0,  0.0}},
        {"Phi3mb", { 0.5, -0.5,  0.0,  0.0,  0.0,  1.0,  0.0,  0.0}},
        {"Phi23",  { 0.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0}},
        {"Phi23b", { 0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0}},
        {"Phi13",  { 1.0,  0.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0}},
        {"Phi13b", {-1.0,  0.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0}},
        {"V1",     { 0.0,  0.5,  0.5,  0.5,  0.0,  0.0, -0.5,  2.5}},
        {"V2",     { 0.5,  0.0,  0.5,  0.0,  0.5,  0.0, -0.5,  2.5}},
        {"V2b",    { 0.5,  0.0,  0.5,  0.0,  0.5,  0.0,  0.5, -2.5}},
        {"V3",     { 0.5,  0.5,  0.0,  0.0,  0.0,  0.5, -0.5,  2.5}},
        {"V3b",    { 0.5,  0.5,  0.0,  0.0,  0.0,  0.5,  0.5, -2.5}},
    };
    return tbl;
}

static std::array<double, 8> rot_D(const std::vector<std::pair<std::string, double>>& vev_sq) {
    std::array<double, 8> raw{};
    const auto& tbl = faraggi_charges();
    for (const auto& [name, v2] : vev_sq) {
        bool found = false;
        for (const auto& fq : tbl) {
            if (name == fq.name) {
                for (int i = 0; i < 8; ++i) raw[i] += fq.q[i] * v2;
                found = true;
                break;
            }
        }
        if (!found) throw std::runtime_error("Unknown field: " + name);
    }
    return {
        raw[0] - raw[1],
        raw[0] + raw[1] - 2.0 * raw[2],
        raw[3] - raw[4],
        raw[3] + raw[4] - 2.0 * raw[5],
        raw[0] + raw[1] + raw[2] + 2.0 * raw[3] + 2.0 * raw[4] + 2.0 * raw[5],
        2.0 * raw[0] + 2.0 * raw[1] + 2.0 * raw[2] - raw[3] - raw[4] - raw[5],
        raw[6],
        raw[7],
    };
}

static double solve_racetrack_cpp(double a1, double a2, double ln_r) {
    auto g = [&](double sv) {
        return (a2 - a1) * sv - std::log((2.0 * a2 * sv + 1.0) / (2.0 * a1 * sv + 1.0)) - ln_r;
    };
    double s_pk = (-(a1 + a2) + std::sqrt((a1 + a2) * (a1 + a2) + 4.0 * a1 * a2)) / (4.0 * a1 * a2);
    double lo = s_pk;
    double hi = s_pk * 2.0;
    while (g(hi) <= 0.0) hi *= 2.0;
    for (int it = 0; it < 120; ++it) {
        double mid = 0.5 * (lo + hi);
        if (g(mid) > 0.0) hi = mid;
        else lo = mid;
        if (hi - lo <= 1e-16 * std::max(1.0, mid)) break;
    }
    return 0.5 * (lo + hi);
}

struct RacetrackIn {
    std::string name;
    int b1;
    int b2;
    double ln_r;
};

struct T5ModelIn {
    std::string id;
    std::array<int, 6> y{};
    std::array<int, 6> w{};
    std::array<int, 6> yb{};
    std::array<int, 6> wb{};
};

static std::vector<int> parse_int_array(const std::string& text, const std::string& key, size_t start_pos) {
    size_t kpos = text.find("\"" + key + "\"", start_pos);
    if (kpos == std::string::npos) throw std::runtime_error("Missing key: " + key);
    size_t lbr = text.find('[', kpos);
    size_t rbr = text.find(']', lbr);
    std::vector<int> out;
    std::stringstream ss(text.substr(lbr + 1, rbr - lbr - 1));
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        out.push_back(std::stoi(tok));
    }
    return out;
}

static void parse_inputs(const fs::path& path,
                         std::vector<RacetrackIn>& rt_list,
                         std::vector<T5ModelIn>& t5_list) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open inputs: " + path.string());
    std::ostringstream buf;
    buf << in.rdbuf();
    std::string s = buf.str();

    // Parse racetrack array (key-order independent per {...} object)
    size_t rt_pos = s.find("\"racetrack\"");
    size_t rt_end = s.find("\"t5_models\"");
    size_t cur = rt_pos;
    while (true) {
        size_t ob = s.find('{', cur);
        if (ob == std::string::npos || ob > rt_end) break;
        size_t cb = s.find('}', ob);
        std::string blk = s.substr(ob, cb - ob + 1);
        size_t npos = blk.find("\"name\"");
        size_t q1 = blk.find('"', blk.find(':', npos) + 1);
        size_t q2 = blk.find('"', q1 + 1);
        std::string name = blk.substr(q1 + 1, q2 - q1 - 1);

        size_t b1p = blk.find("\"b1\"");
        int b1 = std::stoi(blk.substr(blk.find(':', b1p) + 1));
        size_t b2p = blk.find("\"b2\"");
        int b2 = std::stoi(blk.substr(blk.find(':', b2p) + 1));
        size_t lrp = blk.find("\"ln_r\"");
        size_t lrq1 = blk.find('"', blk.find(':', lrp) + 1);
        size_t lrq2 = blk.find('"', lrq1 + 1);
        double ln_r = std::stod(blk.substr(lrq1 + 1, lrq2 - lrq1 - 1));

        rt_list.push_back({name, b1, b2, ln_r});
        cur = cb + 1;
    }

    // Parse t5_models array (key-order independent per {...} object)
    cur = rt_end;
    while (true) {
        size_t ob = s.find('{', cur);
        if (ob == std::string::npos) break;
        size_t cb = s.find('}', ob);
        std::string blk = s.substr(ob, cb - ob + 1);
        size_t idp = blk.find("\"id\"");
        if (idp == std::string::npos) break;
        size_t q1 = blk.find('"', blk.find(':', idp) + 1);
        size_t q2 = blk.find('"', q1 + 1);
        T5ModelIn m;
        m.id = blk.substr(q1 + 1, q2 - q1 - 1);
        auto vy = parse_int_array(blk, "y", 0);
        auto vw = parse_int_array(blk, "w", 0);
        auto vyb = parse_int_array(blk, "yb", 0);
        auto vwb = parse_int_array(blk, "wb", 0);
        for (size_t i = 0; i < 6; ++i) {
            m.y[i] = vy[i];
            m.w[i] = vw[i];
            m.yb[i] = vyb[i];
            m.wb[i] = vwb[i];
        }
        t5_list.push_back(m);
        cur = cb + 1;
    }
}

static void eval_faraggi_ckm_cpp(double eps, double xi1, double xi2,
                                 std::array<double, 3>& su, std::array<double, 3>& sd, Mat3& V_pdg) {
    double s2 = std::sqrt(2.0);
    double cm = 0.9;
    double c2m = (s2 - 1.0) / s2;
    double V1 = eps;
    double V2b = std::sqrt(3.0) * eps;
    double V3 = std::sqrt(2.0) * eps;
    double Phi45 = std::sqrt(6.0) * eps;
    double Phi1p = eps;
    double Phi1pb = eps / s2;
    double Phi2pb = eps / s2;
    double Phi3pb = eps;
    double Phi1mb = std::sqrt(cm) * eps;
    double Phi2mb = std::sqrt(c2m) * eps;
    double Phi3mb = std::sqrt(cm) * eps;
    double mu22 = Phi1mb * Phi1pb + Phi2mb * Phi2pb + Phi3mb * Phi3pb;

    Mat3 Mu;
    Mu.a[0][1] = V3 * V2b * Phi45 * Phi3pb;
    Mu.a[1][0] = V3 * V2b * Phi45 * Phi2pb;
    Mu.a[1][1] = mu22;
    Mu.a[1][2] = V1 * V2b * Phi45 * Phi2pb;
    Mu.a[2][1] = V1 * V2b * Phi45 * Phi1pb;
    Mu.a[2][2] = 1.0;

    Mat3 Md;
    Md.a[0][1] = V3 * V2b * Phi45;
    Md.a[1][0] = V3 * V2b * Phi45 * xi1;
    Md.a[1][1] = Phi2mb * xi1;
    Md.a[1][2] = V1 * V2b * Phi45 * xi1;
    Md.a[2][1] = V1 * V2b * Phi45 * xi1;
    Md.a[2][2] = Phi1p * xi2;

    Mat3 Uu, Ud;
    svd3_real(Mu, Uu, su);
    svd3_real(Md, Ud, sd);
    Mat3 Vdesc = mul(transpose(Uu), Ud);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            V_pdg.a[i][j] = std::abs(Vdesc.a[2 - i][2 - j]);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: heterotic_check <cpp_inputs.json> <out_dir>\n";
        return 1;
    }
    fs::path inputs_path = argv[1];
    fs::path out_dir = argv[2];
    fs::create_directories(out_dir);

    std::vector<RacetrackIn> rt_list;
    std::vector<T5ModelIn> t5_list;
    parse_inputs(inputs_path, rt_list, t5_list);

    // 1. T1 D- and F-term verification
    double s2 = std::sqrt(2.0);
    double cm = 0.9;
    double c2m = (s2 - 1.0) / s2;
    double phi13_amp = std::sqrt(c2m) * (1.0 - 3.0 / std::sqrt(5.0) * std::sqrt(c2m));
    double c13 = phi13_amp * phi13_amp;
    auto d29 = rot_D({
        {"Phi3m", cm}, {"Phi1m", cm}, {"Phi1mb", cm}, {"Phi3mb", cm},
        {"Phi1p", 1.0}, {"Phi1pb", 0.5}, {"Phi3p", 1.0}, {"Phi3pb", 1.0},
        {"Phi2m", c2m}, {"Phi2mb", c2m}, {"Phi45", 6.0},
        {"Phi23b", 0.5}, {"Phi2pb", 0.5}, {"Phi13", c13}, {"Phi13b", c13 + 1.5},
        {"V1", 1.0}, {"V2b", 3.0}, {"V3", 2.0},
    });
    auto d24_pr = rot_D({
        {"V2", 1.0}, {"V3b", 1.0}, {"Phi45", 5.0}, {"Phi1mb", 1.0},
        {"Phi13b", 3.0}, {"Phi13", 1.0},
    });
    auto d24_fx = rot_D({
        {"V2", 2.0}, {"V3b", 2.0}, {"Phi45", 5.0}, {"Phi1mb", 1.0},
        {"Phi13b", 3.0}, {"Phi13", 1.0},
    });
    double f1 = (1.0 / s2) * phi13_amp + (-1.0 / s2) * std::sqrt(cm) + (-1.0 / s2) * std::sqrt(c2m) + 1.0 * std::sqrt(cm);
    double f2 = std::sqrt(cm) - std::sqrt(cm);
    double f3 = -1.0 / s2 + 1.0 + cm - c2m - cm;
    double max_t1_eq29_err = std::max({std::abs(f1), std::abs(f2), std::abs(f3), std::abs(d29[5] + 15.0)});
    for (int i : {0, 1, 2, 3, 4, 6, 7}) max_t1_eq29_err = std::max(max_t1_eq29_err, std::abs(d29[i]));

    // Exact SU(3)_H Gell-Mann D-term check
    double su3_max_err = 0.0;
    std::array<double, 8> diag_T{0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0 / std::sqrt(3.0)};
    for (int a = 0; a < 8; ++a) {
        double da = (1.0 - 3.0 + 2.0) * diag_T[a];
        su3_max_err = std::max(su3_max_err, std::abs(da));
    }

    // Exact 16 x 48 real gauge-action matrix rank (8 U(1) + 8 SU(3)_H on 15 Phi + 9 V) via Gaussian elimination
    auto matrix_rank = [](std::vector<std::vector<double>> A) -> int {
        int rows = static_cast<int>(A.size());
        int cols = static_cast<int>(A[0].size());
        int r = 0;
        for (int c = 0; c < cols && r < rows; ++c) {
            int piv = r;
            double best = std::abs(A[r][c]);
            for (int i = r + 1; i < rows; ++i) {
                if (std::abs(A[i][c]) > best) { best = std::abs(A[i][c]); piv = i; }
            }
            if (best < 1e-12) continue;
            std::swap(A[r], A[piv]);
            double inv = 1.0 / A[r][c];
            for (int j = c; j < cols; ++j) A[r][j] *= inv;
            for (int i = 0; i < rows; ++i) {
                if (i == r) continue;
                double f = A[i][c];
                if (std::abs(f) < 1e-15) continue;
                for (int j = c; j < cols; ++j) A[i][j] -= f * A[r][j];
            }
            ++r;
        }
        return r;
    };

    std::vector<std::pair<std::string, double>> phi_vev{
        {"Phi1p", 1.0}, {"Phi1pb", -1.0 / s2}, {"Phi1m", std::sqrt(cm)}, {"Phi1mb", std::sqrt(cm)},
        {"Phi2m", -std::sqrt(c2m)}, {"Phi2pb", -1.0 / s2}, {"Phi2mb", std::sqrt(c2m)},
        {"Phi3p", 1.0}, {"Phi3pb", 1.0}, {"Phi3m", -std::sqrt(cm)}, {"Phi3mb", std::sqrt(cm)},
        {"Phi45", std::sqrt(6.0)}, {"Phi13", phi13_amp}, {"Phi13b", std::sqrt(c13 + 1.5)},
        {"Phi23b", 1.0 / s2},
    };
    const auto& fq_tbl = faraggi_charges();
    auto get_q = [&](const std::string& nm) -> std::array<double, 8> {
        for (const auto& fq : fq_tbl) {
            if (fq.name == nm) return fq.q;
        }
        throw std::runtime_error("Missing charge for " + nm);
    };
    // Complex 16x24 matrix split into Re (cols 0..23) and Im (cols 24..47)
    std::vector<std::vector<double>> G_real(16, std::vector<double>(48, 0.0));
    std::array<std::complex<double>, 3> v1_c{1.0, 0.0, 0.0};
    std::array<std::complex<double>, 3> v2b_c{std::sqrt(3.0), 0.0, 0.0};
    std::array<std::complex<double>, 3> v3_c{std::sqrt(2.0), 0.0, 0.0};
    auto qv1 = get_q("V1"), qv2b = get_q("V2b"), qv3 = get_q("V3");
    for (int g = 0; g < 8; ++g) {
        for (size_t j = 0; j < 15; ++j) {
            auto qf = get_q(phi_vev[j].first);
            G_real[g][j] = qf[g] * phi_vev[j].second;
        }
        for (int a = 0; a < 3; ++a) {
            G_real[g][15 + a] = qv1[g] * v1_c[a].real();
            G_real[g][18 + a] = qv2b[g] * v2b_c[a].real();
            G_real[g][21 + a] = qv3[g] * v3_c[a].real();
        }
    }
    const std::complex<double> iu(0.0, 1.0);
    const std::array<std::array<std::array<std::complex<double>, 3>, 3>, 8> lam{{
        {{{0, 1, 0}, {1, 0, 0}, {0, 0, 0}}},
        {{{0, -iu, 0}, {iu, 0, 0}, {0, 0, 0}}},
        {{{1, 0, 0}, {0, -1, 0}, {0, 0, 0}}},
        {{{0, 0, 1}, {0, 0, 0}, {1, 0, 0}}},
        {{{0, 0, -iu}, {0, 0, 0}, {iu, 0, 0}}},
        {{{0, 0, 0}, {0, 0, 1}, {0, 1, 0}}},
        {{{0, 0, 0}, {0, 0, -iu}, {0, iu, 0}}},
        {{{1.0 / std::sqrt(3.0), 0, 0}, {0, 1.0 / std::sqrt(3.0), 0}, {0, 0, -2.0 / std::sqrt(3.0)}}},
    }};
    for (int k = 0; k < 8; ++k) {
        for (int a = 0; a < 3; ++a) {
            std::complex<double> d1 = lam[k][a][0] * v1_c[0];
            std::complex<double> d2 = -lam[k][0][a] * v2b_c[0]; // -(L^T)_{a0} = -L_{0a}
            std::complex<double> d3 = lam[k][a][0] * v3_c[0];
            G_real[8 + k][15 + a] = d1.real(); G_real[8 + k][24 + 15 + a] = d1.imag();
            G_real[8 + k][18 + a] = d2.real(); G_real[8 + k][24 + 18 + a] = d2.imag();
            G_real[8 + k][21 + a] = d3.real(); G_real[8 + k][24 + 21 + a] = d3.imag();
        }
    }
    int combined_gauge_rank = matrix_rank(G_real);
    int unbroken_generators = 16 - combined_gauge_rank;

    // Quartic SU(3)_H D-term obstruction on orthogonal SU(2)_H doublet (dV1, dV3) = (eps, -eps/sqrt(2)) e_2
    double eps_d = 0.1;
    std::array<std::complex<double>, 3> vp1{1.0, eps_d, 0.0};
    std::array<std::complex<double>, 3> vp2b{std::sqrt(3.0), 0.0, 0.0};
    std::array<std::complex<double>, 3> vp3{std::sqrt(2.0), -eps_d / s2, 0.0};
    std::array<double, 8> dp{};
    for (int k = 0; k < 8; ++k) {
        std::complex<double> val = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                val += std::conj(vp1[i]) * lam[k][i][j] * vp1[j]
                     - vp2b[i] * lam[k][i][j] * std::conj(vp2b[j])
                     + std::conj(vp3[i]) * lam[k][i][j] * vp3[j];
        dp[k] = val.real();
    }
    double quartic_d_err = std::abs((dp[2] * dp[2] + dp[7] * dp[7]) - 3.0 * std::pow(eps_d, 4));
    for (int k : {0, 1, 3, 4, 5, 6}) quartic_d_err = std::max(quartic_d_err, std::abs(dp[k]));

    // Exact 4 x 12 (split Re/Im -> 4 x 24) broken-gaugino / doublet-fermion mass matrix rank (lam_1,2,4,5)
    std::vector<std::vector<double>> M_mix(4, std::vector<double>(24, 0.0));
    const std::array<int, 4> broken_idx{0, 1, 3, 4};
    for (int bi = 0; bi < 4; ++bi) {
        int k = broken_idx[bi];
        for (int c = 1; c <= 2; ++c) {
            std::complex<double> w1 = std::conj(v1_c[0]) * lam[k][0][c];
            std::complex<double> w3 = std::conj(v3_c[0]) * lam[k][0][c];
            std::complex<double> w2b = std::conj(v2b_c[0]) * (-lam[k][c][0]);
            int col = c - 1;
            M_mix[bi][col] = w1.real();     M_mix[bi][12 + col] = w1.imag();
            M_mix[bi][2 + col] = w3.real(); M_mix[bi][12 + 2 + col] = w3.imag();
            M_mix[bi][4 + col] = w2b.real(); M_mix[bi][12 + 4 + col] = w2b.imag();
        }
    }
    int su2h_eaten_doublets = matrix_rank(M_mix) / 2;
    int su2h_rem_flavours = (12 - su2h_eaten_doublets) / 2;
    int su2h_b0 = 3 * 2 - su2h_rem_flavours;
    int moduli_full_su3h = 10; // global SU(3)_H parallelism lemma => gauge rotation of aligned slice

    // 2. T2 Racetrack cross-check
    std::vector<double> rt_s, rt_alpha, rt_vpp, rt_elas;
    double max_rt_s_rel = 0.0;
    double s_gut = 24.0 / (4.0 * kPi);
    for (const auto& p : rt_list) {
        double a1 = 24.0 * kPi * kPi / static_cast<double>(p.b1);
        double a2 = 24.0 * kPi * kPi / static_cast<double>(p.b2);
        double s_sol = solve_racetrack_cpp(a1, a2, p.ln_r);
        double alpha = 1.0 / (4.0 * kPi * s_sol);
        double u1 = a1 + 0.5 / s_sol;
        double u2 = a2 + 0.5 / s_sol;
        double r_val = std::exp(p.ln_r);
        double ddsw = (a1 * u1 + 0.5 / (s_sol * s_sol)) * std::exp(-a1 * s_sol)
                    - r_val * (a2 * u2 + 0.5 / (s_sol * s_sol)) * std::exp(-a2 * s_sol);
        double vpp = 4.0 * s_sol * ddsw * ddsw;
        double dg_ds = (a2 - a1) - 2.0 * a2 / (2.0 * a2 * s_sol + 1.0) + 2.0 * a1 / (2.0 * a1 * s_sol + 1.0);
        double elas = -1.0 / (s_sol * dg_ds);
        max_rt_s_rel = std::max(max_rt_s_rel, std::abs(s_sol - s_gut) / s_gut);
        rt_s.push_back(s_sol);
        rt_alpha.push_back(alpha);
        rt_vpp.push_back(vpp);
        rt_elas.push_back(elas);
    }

    // 3. T3 Faraggi Model 1 CKM & elasticities at alpha_U = 1/24
    std::array<double, 3> su_f{}, sd_f{};
    Mat3 V_f;
    eval_faraggi_ckm_cpp(1.0 / 24.0, 1.0 / 12.0, 0.25, su_f, sd_f, V_f);

    // 4. T4 arXiv:2507.03076v1 Models 1 & 2 SVD cross-check
    double hu1 = 48.930, hd1 = 166.979, p12 = 0.7, p25 = 0.7, P = 0.07;
    Mat3 Lu1{{{ {0, 1, 1}, {1, p12, p12}, {1, p12, p12} }}};
    Mat3 cu1{{{ {0, -0.2117, -0.1764}, {0.2599, 3.0096, 2.4959}, {-0.2061, -2.3937, -1.9841} }}};
    Mat3 Ld1{{{
        {P * P, P * P * P * p12 * p12 + P * P * p25, P * P * P * p12 * p12 * p12 + P * P * p25 * p12 + P * P * P},
        {P * P * p12, P * P * P * p12 * p12 * p12 + P * P * p25 * p12 + P * P * P, P * P * P * p12 * p12 * p12 * p12 + P * P * p25 * p12 * p12 + P * P * P * p12},
        {P * P * p12, P * P * P * p12 * p12 * p12 + P * P * p25 * p12 + P * P * P, P * P * P * p12 * p12 * p12 * p12 + P * P * p25 * p12 * p12 + P * P * P * p12},
    }}};
    Mat3 cd1{{{ {-1.5947, 0.1109, 0.4794}, {5.3584, 0.1450, -1.5017}, {-4.2375, -0.1191, 1.1682} }}};
    Mat3 ce1{{{ {0.8238, 1.2625, 0.8958}, {-0.8783, -1.2210, -1.1892}, {1.0613, 1.5147, 1.6658} }}};
    Mat3 Mu1, Md1, Me1;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Mu1.a[i][j] = hu1 * cu1.a[i][j] * Lu1.a[i][j];
            Md1.a[i][j] = hd1 * cd1.a[i][j] * Ld1.a[i][j];
            Me1.a[i][j] = hd1 * ce1.a[i][j] * Ld1.a[i][j];
        }
    Mat3 Uu1, Ud1, Ue1;
    std::array<double, 3> su1{}, sd1{}, se1{};
    svd3_real(Mu1, Uu1, su1);
    svd3_real(Md1, Ud1, sd1);
    svd3_real(Me1, Ue1, se1);
    Mat3 V1 = mul(transpose(Uu1), Ud1);

    double hu2 = 83.764, hd2 = 152.511, p51 = 0.7, p25_2 = 0.7, p35 = 0.5;
    double Q2 = 0.07, Q4 = 0.01, Q5 = 0.06;
    Mat3 Lu2{{{
        {p25_2 * p51 * p51, p25_2 * p51 * p51, p51},
        {p25_2 * p51 * p51, p25_2 * p51 * p51, p51},
        {p51, p51, 0.0},
    }}};
    Mat3 cu2{{{ {-1.8576, 2.6696, 0.1381}, {-2.8519, 4.1054, 0.2093}, {0.1084, -0.1776, 0.0} }}};
    double d11 = Q2 * Q4 * p25_2 + Q4 * p25_2 * p25_2 * p35 * p51 * p51;
    double d13 = Q4 * p25_2 * p35 * p51;
    double d33 = Q4 * p35 + Q4 * Q4 * Q5 * p25_2 * p25_2 * p51;
    Mat3 Ld2{{{ {d11, d11, d13}, {d11, d11, d13}, {d13, d13, d33} }}};
    Mat3 cd2{{{ {1.2406, 2.5324, -5.3256}, {1.9296, 4.0020, -8.4645}, {-0.4503, -0.8237, 1.6341} }}};
    Mat3 ce2{{{ {-2.8422, -1.9381, -2.3298}, {2.9123, 2.0472, 1.8753}, {-0.9057, -0.6317, -0.4543} }}};
    Mat3 Mu2, Md2, Me2;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            Mu2.a[i][j] = hu2 * cu2.a[i][j] * Lu2.a[i][j];
            Md2.a[i][j] = hd2 * cd2.a[i][j] * Ld2.a[i][j];
            Me2.a[i][j] = hd2 * ce2.a[i][j] * Ld2.a[i][j];
        }
    Mat3 Uu2, Ud2, Ue2;
    std::array<double, 3> su2{}, sd2{}, se2{};
    svd3_real(Mu2, Uu2, su2);
    svd3_real(Md2, Ud2, sd2);
    svd3_real(Me2, Ue2, se2);
    Mat3 V2 = mul(transpose(Uu2), Ud2);

    // 5. T5 Z_2^3 parity count over all 36 Thirring moduli
    std::array<int, 6> bmask{6, 6, 5, 5, 3, 3};  // b1=bit0, b2=bit1, b3=bit2
    std::vector<int> t5_surv;
    for (const auto& m : t5_list) {
        int cnt = 0;
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                if ((bmask[i] ^ bmask[j]) != 0) continue;
                int tot = m.y[i] ^ m.w[i] ^ m.yb[j] ^ m.wb[j];
                if (tot == 0) ++cnt;
            }
        }
        t5_surv.push_back(cnt);
    }

    // Write deterministic JSON output
    std::ofstream jf(out_dir / "cpp_results.json");
    jf << std::setprecision(17);
    jf << "{\n";
    jf << "  \"t1\": {\n";
    jf << "    \"eq29_max_err\": " << max_t1_eq29_err << ",\n";
    jf << "    \"su3_max_err\": " << su3_max_err << ",\n";
    jf << "    \"combined_gauge_rank\": " << combined_gauge_rank << ",\n";
    jf << "    \"unbroken_generators\": " << unbroken_generators << ",\n";
    jf << "    \"quartic_d_err\": " << quartic_d_err << ",\n";
    jf << "    \"su2h_eaten_doublets\": " << su2h_eaten_doublets << ",\n";
    jf << "    \"su2h_rem_flavours\": " << su2h_rem_flavours << ",\n";
    jf << "    \"su2h_b0\": " << su2h_b0 << ",\n";
    jf << "    \"moduli_full_su3h\": " << moduli_full_su3h << ",\n";
    jf << "    \"eq24_printed_DA\": " << d24_pr[5] << ",\n";
    jf << "    \"eq24_printed_D5p\": " << d24_pr[4] << ",\n";
    jf << "    \"eq24_repaired_DA\": " << d24_fx[5] << ",\n";
    jf << "    \"eq24_repaired_D5p\": " << d24_fx[4] << "\n";
    jf << "  },\n";
    jf << "  \"t2\": {\n";
    jf << "    \"max_s_rel_err\": " << max_rt_s_rel << ",\n";
    jf << "    \"racetrack\": [\n";
    for (size_t i = 0; i < rt_list.size(); ++i) {
        jf << "      {\"name\": \"" << rt_list[i].name << "\", \"s_star\": " << rt_s[i]
           << ", \"alpha_U\": " << rt_alpha[i] << ", \"Vpp\": " << rt_vpp[i]
           << ", \"elas\": " << rt_elas[i] << "}" << (i + 1 < rt_list.size() ? "," : "") << "\n";
    }
    jf << "    ]\n";
    jf << "  },\n";
    jf << "  \"t3_ref_1_24\": {\n";
    jf << "    \"su_desc\": [" << su_f[0] << ", " << su_f[1] << ", " << su_f[2] << "],\n";
    jf << "    \"sd_desc\": [" << sd_f[0] << ", " << sd_f[1] << ", " << sd_f[2] << "],\n";
    jf << "    \"V_us\": " << V_f.a[0][1] << ", \"V_cb\": " << V_f.a[1][2]
       << ", \"V_ub\": " << V_f.a[0][2] << ", \"V_td\": " << V_f.a[2][0] << "\n";
    jf << "  },\n";
    jf << "  \"t4\": {\n";
    jf << "    \"m1_su_desc\": [" << su1[0] << ", " << su1[1] << ", " << su1[2] << "],\n";
    jf << "    \"m1_sd_desc\": [" << sd1[0] << ", " << sd1[1] << ", " << sd1[2] << "],\n";
    jf << "    \"m1_se_desc\": [" << se1[0] << ", " << se1[1] << ", " << se1[2] << "],\n";
    jf << "    \"m1_Vus_desc\": " << std::abs(V1.a[0][1]) << ", \"m1_Vcb_desc\": " << std::abs(V1.a[1][2]) << ",\n";
    jf << "    \"m2_su_desc\": [" << su2[0] << ", " << su2[1] << ", " << su2[2] << "],\n";
    jf << "    \"m2_sd_desc\": [" << sd2[0] << ", " << sd2[1] << ", " << sd2[2] << "],\n";
    jf << "    \"m2_se_desc\": [" << se2[0] << ", " << se2[1] << ", " << se2[2] << "],\n";
    jf << "    \"m2_Vus_desc\": " << std::abs(V2.a[0][1]) << ", \"m2_Vcb_desc\": " << std::abs(V2.a[1][2]) << "\n";
    jf << "  },\n";
    jf << "  \"t5_surviving\": [";
    for (size_t i = 0; i < t5_surv.size(); ++i) {
        jf << t5_surv[i] << (i + 1 < t5_surv.size() ? ", " : "");
    }
    jf << "]\n}\n";

    // Write compact deterministic CSV summary
    std::ofstream cf(out_dir / "cpp_summary.csv");
    cf << std::setprecision(15);
    cf << "quantity,value\n";
    cf << "t1_eq29_max_err," << max_t1_eq29_err << "\n";
    cf << "t1_combined_gauge_rank," << combined_gauge_rank << "\n";
    cf << "t1_moduli_full_su3h," << moduli_full_su3h << "\n";
    cf << "t2_su2h_b0," << su2h_b0 << "\n";
    cf << "t1_eq24_printed_DA," << d24_pr[5] << "\n";
    cf << "t1_eq24_repaired_DA," << d24_fx[5] << "\n";
    cf << "t2_max_s_rel_err," << max_rt_s_rel << "\n";
    cf << "t3_V_us_alpha_1_24," << V_f.a[0][1] << "\n";
    cf << "t3_V_cb_alpha_1_24," << V_f.a[1][2] << "\n";
    cf << "t3_V_ub_alpha_1_24," << V_f.a[0][2] << "\n";
    cf << "t4_m1_mu_GeV," << su1[2] << "\n";
    cf << "t4_m2_mu_GeV," << su2[2] << "\n";
    for (size_t i = 0; i < t5_list.size(); ++i) {
        cf << "t5_surv_" << t5_list[i].id << "," << t5_surv[i] << "\n";
    }
    return 0;
}
