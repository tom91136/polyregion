#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace polyregion::test::f64ref {

struct DD {
  double hi, lo;
};

inline double fromDD(DD a) { return a.hi + a.lo; }

inline DD quickTwoSum(double a, double b) {
  const double s = a + b;
  return {s, b - (s - a)};
}

inline DD twoSum(double a, double b) {
  const double s = a + b;
  const double bb = s - a;
  return {s, (a - (s - bb)) + (b - bb)};
}

inline DD twoProd(double a, double b) {
  const double p = a * b;
  return {p, std::fma(a, b, -p)};
}

inline DD add(DD a, DD b) {
  const DD s = twoSum(a.hi, b.hi), t = twoSum(a.lo, b.lo);
  const DD r = quickTwoSum(s.hi, s.lo + t.hi);
  return quickTwoSum(r.hi, r.lo + t.lo);
}

inline DD mul(DD a, DD b) {
  DD p = twoProd(a.hi, b.hi);
  p.lo += std::fma(a.hi, b.lo, a.lo * b.hi);
  return quickTwoSum(p.hi, p.lo);
}

inline DD recip(double d) {
  const double q0 = 1.0 / d;
  DD p = mul({d, 0.0}, {q0, 0.0});
  DD e = add({1.0, 0.0}, {-p.hi, -p.lo});
  DD r = add({q0, 0.0}, mul({q0, 0.0}, e));
  p = mul({d, 0.0}, r);
  e = add({1.0, 0.0}, {-p.hi, -p.lo});
  return add(r, mul(r, e));
}

inline DD div(DD a, double b) { return mul(a, recip(b)); }

inline DD neg(DD a) { return {-a.hi, -a.lo}; }

inline DD ddDiv(DD a, DD b) {
  const double q1 = a.hi / b.hi;
  DD r = add(a, neg(mul({q1, 0.0}, b)));
  const double q2 = r.hi / b.hi;
  r = add(r, neg(mul({q2, 0.0}, b)));
  const double q3 = r.hi / b.hi;
  return add(quickTwoSum(q1, q2), {q3, 0.0});
}

inline double bitsToDouble(std::uint64_t u) {
  double x;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}
inline std::uint64_t doubleToBits(double x) {
  std::uint64_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

static const DD InvOdd[] = {{0.3333333333333333, 1.850371707708594e-17},    {0.2, -1.1102230246251566e-17},
                            {0.14285714285714285, 7.93016446160826e-18},    {0.1111111111111111, 6.1679056923619804e-18},
                            {0.09090909090909091, -2.523234146875356e-18},  {0.07692307692307693, -4.270088556250602e-18},
                            {0.06666666666666667, 9.251858538542971e-19},   {0.058823529411764705, 8.163404592832033e-19},
                            {0.05263157894736842, 2.921639538487254e-18},   {0.047619047619047616, 2.64338815386942e-18},
                            {0.043478260869565216, 1.206764157201257e-18},  {0.04, -8.326672684688674e-19},
                            {0.037037037037037035, 2.05596856412066e-18},   {0.034482758620689655, 4.785444071660157e-19},
                            {0.03225806451612903, 8.953411488912552e-19},   {0.030303030303030304, -8.410780489584519e-19},
                            {0.02857142857142857, 8.921435019309293e-19},   {0.02702702702702703, -1.50030138462859e-18},
                            {0.02564102564102564, 8.896017825522087e-19},   {0.024390243902439025, -8.46206573647223e-19},
                            {0.023255813953488372, 3.2273925134452225e-19}, {0.022222222222222223, -8.480870326997723e-19},
                            {0.02127659574468085, 5.167261417803255e-19},   {0.02040816326530612, 1.6285159162231251e-18},
                            {0.0196078431372549, 2.7211348642773444e-19},   {0.018867924528301886, 7.20073895688486e-19},
                            {0.01818181818181818, 8.831319514063744e-19},   {0.017543859649122806, 9.73879846162418e-19},
                            {0.01694915254237288, 5.880418562633244e-20},   {0.01639344262295082, -8.531426931033477e-19},
                            {0.015873015873015872, 8.8112938462314e-19},    {0.015384615384615385, -8.540177112501205e-19},
                            {0.014925373134328358, 2.8480534680216236e-19}, {0.014492753623188406, -1.7598643959185e-19},
                            {0.014084507042253521, -3.17625425178852e-19},  {0.0136986301369863, 7.604267291953127e-19},
                            {0.013333333333333334, -8.557969148152249e-19}, {0.012987012987012988, -8.5609729983271e-19},
                            {0.012658227848101266, 1.9762672511128181e-19}, {0.012345679012345678, 6.853228547068867e-19}};
static const DD InvN[] = {{1.0, 0.0},
                          {0.5, 0.0},
                          {0.3333333333333333, 1.850371707708594e-17},
                          {0.25, 0.0},
                          {0.2, -1.1102230246251566e-17},
                          {0.16666666666666666, 9.25185853854297e-18},
                          {0.14285714285714285, 7.93016446160826e-18},
                          {0.125, 0.0},
                          {0.1111111111111111, 6.1679056923619804e-18},
                          {0.1, -5.551115123125783e-18},
                          {0.09090909090909091, -2.523234146875356e-18},
                          {0.08333333333333333, 4.625929269271485e-18},
                          {0.07692307692307693, -4.270088556250602e-18},
                          {0.07142857142857142, 3.96508223080413e-18},
                          {0.06666666666666667, 9.251858538542971e-19},
                          {0.0625, 0.0},
                          {0.058823529411764705, 8.163404592832033e-19},
                          {0.05555555555555555, 3.0839528461809902e-18},
                          {0.05263157894736842, 2.921639538487254e-18},
                          {0.05, -2.7755575615628915e-18},
                          {0.047619047619047616, 2.64338815386942e-18},
                          {0.045454545454545456, -1.261617073437678e-18},
                          {0.043478260869565216, 1.206764157201257e-18},
                          {0.041666666666666664, 2.3129646346357427e-18},
                          {0.04, -8.326672684688674e-19},
                          {0.038461538461538464, -2.135044278125301e-18},
                          {0.037037037037037035, 2.05596856412066e-18},
                          {0.03571428571428571, 1.982541115402065e-18},
                          {0.034482758620689655, 4.785444071660157e-19},
                          {0.03333333333333333, 4.625929269271486e-19},
                          {0.03225806451612903, 8.953411488912552e-19},
                          {0.03125, 0.0},
                          {0.030303030303030304, -8.410780489584519e-19},
                          {0.029411764705882353, 4.0817022964160166e-19},
                          {0.02857142857142857, 8.921435019309293e-19},
                          {0.027777777777777776, 1.5419764230904951e-18},
                          {0.02702702702702703, -1.50030138462859e-18},
                          {0.02631578947368421, 1.460819769243627e-18},
                          {0.02564102564102564, 8.896017825522087e-19},
                          {0.025, -1.3877787807814458e-18},
                          {0.024390243902439025, -8.46206573647223e-19},
                          {0.023809523809523808, 1.32169407693471e-18},
                          {0.023255813953488372, 3.2273925134452225e-19},
                          {0.022727272727272728, -6.30808536718839e-19},
                          {0.022222222222222223, -8.480870326997723e-19},
                          {0.021739130434782608, 6.033820786006285e-19},
                          {0.02127659574468085, 5.167261417803255e-19},
                          {0.020833333333333332, 1.1564823173178713e-18},
                          {0.02040816326530612, 1.6285159162231251e-18},
                          {0.02, -4.163336342344337e-19},
                          {0.0196078431372549, 2.7211348642773444e-19},
                          {0.019230769230769232, -1.0675221390626506e-18},
                          {0.018867924528301886, 7.20073895688486e-19},
                          {0.018518518518518517, 1.02798428206033e-18},
                          {0.01818181818181818, 8.831319514063744e-19},
                          {0.017857142857142856, 9.912705577010326e-19},
                          {0.017543859649122806, 9.73879846162418e-19},
                          {0.017241379310344827, 2.3927220358300787e-19},
                          {0.01694915254237288, 5.880418562633244e-20},
                          {0.016666666666666666, 2.312964634635743e-19}};

inline DD expm1Series(DD x) {
  DD term = {1.0, 0.0}, sum = {0.0, 0.0};
  for (int n = 1; n <= 60; ++n) {
    term = mul(term, x);
    term = mul(term, InvN[n - 1]);
    sum = add(sum, term);
  }
  return sum;
}

inline DD expDd(DD x) { return add({1.0, 0.0}, expm1Series(x)); }

static constexpr double InvLn2 = 1.4426950408889634;

inline DD scaleBy2(DD a, int e) { return {std::scalbn(a.hi, e), std::scalbn(a.lo, e)}; }

inline DD ln2Multiple(int k) { return mul({static_cast<double>(k), 0.0}, {0.6931471805599453, 2.3190468138462996e-17}); }

inline DD expm1Dd(DD x) {
  const int k = static_cast<int>(std::nearbyint(x.hi * InvLn2));
  const DD c = expm1Series(add(x, neg(ln2Multiple(k))));
  return add(twoSum(std::scalbn(1.0, k), -1.0), scaleBy2(c, k));
}

inline double logDd(double x) {
  const std::uint64_t u = doubleToBits(x);
  const int e = static_cast<int>((u >> 52) & 0x7ff) - 1023;
  const double m = bitsToDouble((u & 0x000fffffffffffffULL) | (0x3ffULL << 52));
  const DD z = div(add({m, 0.0}, {-1.0, 0.0}), m + 1.0);
  const DD z2 = mul(z, z);
  DD term = z, sum = z;
  for (int k = 1; k <= 40; ++k) {
    term = mul(term, z2);
    sum = add(sum, mul(term, InvOdd[k - 1]));
  }
  DD r = mul(sum, {2.0, 0.0});
  r = add(r, mul({static_cast<double>(e), 0.0}, {0.6931471805599453, 2.3190468138462996e-17}));
  return r.hi + r.lo;
}

inline double log1p(double x) {
  if (std::isnan(x)) return x;
  if (x == 0.0) return x;
  if (x < -1.0) return bitsToDouble(0x7ff8000000000000ULL);
  if (x == -1.0) return bitsToDouble(0xfff0000000000000ULL);
  if (std::isinf(x)) return x;
  const DD y = twoSum(1.0, x);
  if (y.hi == 1.0 && y.lo == 0.0) return x;
  const double r0 = logDd(y.hi) + y.lo / y.hi;
  const DD err = add(expDd({r0, 0.0}), {-y.hi, -y.lo});
  const DD corr = div(err, y.hi + y.lo);
  const DD r1 = add({r0, 0.0}, {-corr.hi, -corr.lo});
  return r1.hi + r1.lo;
}

inline double expm1(double x) {
  if (std::isnan(x)) return x;
  if (x == 0.0) return x;
  if (std::isinf(x)) return x > 0.0 ? x : -1.0;
  if (x < -50.0) return -1.0;
  const int k = static_cast<int>(std::nearbyint(x * InvLn2));
  const DD kr = mul({static_cast<double>(k), 0.0}, {0.6931471805599453, 2.3190468138462996e-17});
  const DD r = add({x, 0.0}, {-kr.hi, -kr.lo});
  const DD sum = expDd(r);
  const double hi = std::scalbn(sum.hi, k);
  const double lo = std::scalbn(sum.lo, k);
  if (!std::isfinite(hi)) return hi;
  return fromDD(add({hi, lo}, {-1.0, 0.0}));
}

static const DD PiOver2 = {1.5707963267948966, 6.123233995736766e-17};

inline DD sinSeries(DD r, bool hyperbolic) {
  const DD r2 = hyperbolic ? mul(r, r) : neg(mul(r, r));
  DD term = r, sum = r;
  for (int k = 1; k <= 29; ++k) {
    term = mul(mul(term, r2), InvN[2 * k - 1]);
    term = mul(term, InvN[2 * k]);
    sum = add(sum, term);
  }
  return sum;
}

inline DD cosSeries(DD r) {
  const DD nr2 = neg(mul(r, r));
  DD term = {1.0, 0.0}, sum = {1.0, 0.0};
  for (int k = 1; k <= 29; ++k) {
    term = mul(mul(term, nr2), InvN[2 * k - 2]);
    term = mul(term, InvN[2 * k - 1]);
    sum = add(sum, term);
  }
  return sum;
}

struct Reduced {
  int quadrant;
  DD r;
};

inline DD dd64(std::uint64_t v) { return twoSum(static_cast<double>(v >> 32) * 4294967296.0, static_cast<double>(v & 0xffffffffULL)); }

inline std::uint64_t bitsAt(const std::uint64_t *acc, int pos) {
  const int w = pos >> 5, b = pos & 31;
  const std::uint64_t lo = acc[w] | (acc[w + 1] << 32);
  return b == 0 ? lo : (lo >> b) | (acc[w + 2] << (64 - b));
}

static const std::uint32_t TwoOverPi[] = {
    0x9af4361dU, 0xf0cfbc20U, 0xfc7b6babU, 0x56033046U, 0x1f8d5d08U, 0x6bfb5fb1U, 0x8a5292eaU, 0x3d0739f7U, 0xebe5f17bU, 0x7527bac7U,
    0x9e5fea2dU, 0x4f463f66U, 0x27cb09b7U, 0x6d367ecfU, 0x5a0a6d1fU, 0xef2f118bU, 0xde05980fU, 0x1ff897ffU, 0xbdf9283bU, 0x9c845f8bU,
    0x835339f4U, 0x3991d639U, 0xb45f7e41U, 0xe99c7026U, 0x2ebb4484U, 0xe88235f5U, 0xb129a73eU, 0xfe1deb1cU, 0x09d1921cU, 0x06492eeaU,
    0x424dd2e0U, 0xb7246e3aU, 0xdebbc561U, 0xfe5163abU, 0x3c439041U, 0xdb629599U, 0xf534ddc0U, 0xfc2757d1U, 0x4e441529U, 0xa2f9836eU,
};

inline Reduced reducePio2(double x) {
  const std::uint64_t u = doubleToBits(x);
  const int e = static_cast<int>((u >> 52) & 0x7ff) - 1075;
  const std::uint64_t m = (u & 0x000fffffffffffffULL) | (1ULL << 52);
  const std::uint64_t mlo = m & 0xffffffffULL, mhi = m >> 32;
  std::uint64_t acc[48] = {};
  for (int i = 0; i < 40; ++i) {
    const std::uint64_t p0 = mlo * TwoOverPi[i], p1 = mhi * TwoOverPi[i];
    acc[i] += p0 & 0xffffffffULL;
    acc[i + 1] += (p0 >> 32) + (p1 & 0xffffffffULL);
    acc[i + 2] += p1 >> 32;
  }
  for (int i = 0; i < 47; ++i) {
    acc[i + 1] += acc[i] >> 32;
    acc[i] &= 0xffffffffULL;
  }
  const int unit = 1280 - e, base = unit - 192;
  std::uint64_t w[3] = {bitsAt(acc, base), bitsAt(acc, base + 64), bitsAt(acc, base + 128)};
  int quadrant = static_cast<int>(bitsAt(acc, unit) & 3);
  const bool up = w[2] >> 63;
  if (up) {
    std::uint64_t carry = 1;
    for (auto &v : w) {
      v = ~v + carry;
      carry = carry && v == 0;
    }
    quadrant = (quadrant + 1) & 3;
  }
  const DD f = add(add(scaleBy2(dd64(w[2]), -64), scaleBy2(dd64(w[1]), -128)), scaleBy2(dd64(w[0]), -192));
  DD r = mul(f, PiOver2);
  if (up) r = neg(r);
  if (u >> 63) return {(4 - quadrant) & 3, neg(r)};
  return {quadrant, r};
}

inline Reduced reduceArg(double x) {
  if (std::fabs(x) <= 0.7853981633974483) return {0, {x, 0.0}};
  return reducePio2(x);
}

inline double sin(double x) {
  if (!std::isfinite(x)) return x - x;
  if (x == 0.0) return x;
  const Reduced a = reduceArg(x);
  switch (a.quadrant) {
    case 0: return fromDD(sinSeries(a.r, false));
    case 1: return fromDD(cosSeries(a.r));
    case 2: return fromDD(neg(sinSeries(a.r, false)));
    default: return fromDD(neg(cosSeries(a.r)));
  }
}

inline double cos(double x) {
  if (!std::isfinite(x)) return x - x;
  const Reduced a = reduceArg(x);
  switch (a.quadrant) {
    case 0: return fromDD(cosSeries(a.r));
    case 1: return fromDD(neg(sinSeries(a.r, false)));
    case 2: return fromDD(neg(cosSeries(a.r)));
    default: return fromDD(sinSeries(a.r, false));
  }
}

inline double tan(double x) {
  if (!std::isfinite(x)) return x - x;
  if (x == 0.0) return x;
  const Reduced a = reduceArg(x);
  const DD s = sinSeries(a.r, false), c = cosSeries(a.r);
  return fromDD((a.quadrant & 1) ? neg(ddDiv(c, s)) : ddDiv(s, c));
}

inline DD atanCore(DD z) {
  const DD y = {std::atan(z.hi), 0.0};
  const DD s = sinSeries(y, false), c = cosSeries(y);
  return add(y, neg(mul(c, add(s, neg(mul(z, c))))));
}

inline double atan(double x) {
  if (std::isnan(x) || x == 0.0) return x;
  const double ax = std::fabs(x);
  if (ax > 1e150) return std::copysign(PiOver2.hi, x);
  const DD v = ax <= 1.0 ? atanCore({ax, 0.0}) : add(PiOver2, neg(atanCore(ddDiv({1.0, 0.0}, {ax, 0.0}))));
  return std::copysign(fromDD(v), x);
}

inline DD hyperbolicCore(double ax, bool subtract) {
  const int k = static_cast<int>(std::nearbyint(ax * InvLn2));
  const DD r = add({ax, 0.0}, neg(ln2Multiple(k)));
  const DD tail = scaleBy2(expDd(neg(r)), -2 * k);
  return scaleBy2(add(expDd(r), subtract ? neg(tail) : tail), k - 1);
}

inline double sinh(double x) {
  if (std::isnan(x) || x == 0.0) return x;
  const double ax = std::fabs(x);
  if (ax > 711.0) return std::copysign(std::numeric_limits<double>::infinity(), x);
  if (ax < 0.5) return fromDD(sinSeries({x, 0.0}, true));
  return std::copysign(fromDD(hyperbolicCore(ax, true)), x);
}

inline double cosh(double x) {
  if (std::isnan(x)) return x;
  const double ax = std::fabs(x);
  if (ax > 711.0) return std::numeric_limits<double>::infinity();
  return fromDD(hyperbolicCore(ax, false));
}

inline double tanh(double x) {
  if (std::isnan(x) || x == 0.0) return x;
  const double ax = std::fabs(x);
  if (ax >= 20.0) return std::copysign(1.0, x);
  const DD em = expm1Dd({2.0 * ax, 0.0});
  return std::copysign(fromDD(ddDiv(em, add(em, {2.0, 0.0}))), x);
}

} // namespace polyregion::test::f64ref
