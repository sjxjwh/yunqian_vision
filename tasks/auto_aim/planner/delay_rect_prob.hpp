#ifndef AUTO_AIM__DELAY_RECT_PROB_HPP
#define AUTO_AIM__DELAY_RECT_PROB_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace auto_aim
{

// 二维正态 + 秩一均匀分布 + 可选伯努利重尾尖峰的矩形命中概率求解器（零堆分配，全 double 精度）。
// 基于严格剪切变换（Exact Shear Reduction）：将共享均匀位移消去一维，另一维解析使用 Box-Gaussian CDF 积分，
// 仅保留一维正态加权积分（7 点 Gauss-Legendre 分段），精确保留原有相关系数 rho 与有界支撑边界。
namespace delay_prob
{

constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;

inline double normal_pdf(double x) noexcept
{
  return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

inline double normal_cdf(double x) noexcept
{
  return 0.5 * std::erfc(-x * kInvSqrt2);
}

inline double normal_interval(double lo, double hi) noexcept
{
  if (!(lo < hi)) return 0.0;
  // 避免在 1 附近做两个接近 1 的数相减
  if (lo > 0.0) {
    return 0.5 * (std::erfc(lo * kInvSqrt2) - std::erfc(hi * kInvSqrt2));
  }
  if (hi < 0.0) {
    return 0.5 * (std::erfc(-hi * kInvSqrt2) - std::erfc(-lo * kInvSqrt2));
  }
  return 0.5 * (std::erf(hi * kInvSqrt2) - std::erf(lo * kInvSqrt2));
}

inline double normal_primitive(double x) noexcept
{
  return x * normal_cdf(x) + normal_pdf(x);
}

// 计算 G(x; 0, sigma, D) = P(sigma*Z + U(-D,D) <= x)，要求 x <= 0, sigma > 0, D >= 0
inline double uniform_gaussian_left_cdf(double x, double sigma, double D) noexcept
{
  if (x == 0.0) return 0.5;
  if (D <= 0.0) return normal_cdf(x / sigma);
  if (sigma <= 0.0) return std::clamp((x + D) / (2.0 * D), 0.0, 0.5);

  const double b = D / sigma;
  const double q = x / sigma;
  if (b < 1e-3) {
    // 小 D/sigma 泰勒展开，避免分子相消
    const double ph = normal_pdf(q);
    const double b2 = b * b;
    const double ans =
      normal_cdf(q) - b2 * q * ph / 6.0 + b2 * b2 * (3.0 * q - q * q * q) * ph / 120.0;
    return std::clamp(ans, 0.0, 0.5);
  }
  const double qp = (x + D) / sigma;
  const double qm = (x - D) / sigma;
  const double ans = (normal_primitive(qp) - normal_primitive(qm)) / (2.0 * b);
  return std::clamp(ans, 0.0, 0.5);
}

inline double uniform_gaussian_interval(
  double lo, double hi, double mean, double sigma, double D) noexcept
{
  if (!(lo < hi)) return 0.0;
  lo -= mean;
  hi -= mean;

  if (D <= 0.0) {
    if (sigma <= 0.0) return (lo <= 0.0 && hi >= 0.0) ? 1.0 : 0.0;
    return normal_interval(lo / sigma, hi / sigma);
  }
  if (sigma <= 0.0) {
    const double inter = std::max(0.0, std::min(hi, D) - std::max(lo, -D));
    return std::clamp(inter / (2.0 * D), 0.0, 1.0);
  }

  if (hi <= 0.0) {
    return std::clamp(
      uniform_gaussian_left_cdf(hi, sigma, D) - uniform_gaussian_left_cdf(lo, sigma, D), 0.0, 1.0);
  }
  if (lo >= 0.0) {
    return std::clamp(
      uniform_gaussian_left_cdf(-lo, sigma, D) - uniform_gaussian_left_cdf(-hi, sigma, D), 0.0,
      1.0);
  }
  return std::clamp(
    1.0 - uniform_gaussian_left_cdf(lo, sigma, D) - uniform_gaussian_left_cdf(-hi, sigma, D), 0.0,
    1.0);
}

struct RectProblem
{
  double mu_y = 0.0;
  double mu_z = 0.0;
  double sigma_y = 1e-3;
  double sigma_z = 1e-3;
  double rho = 0.0;  // (-1, 1)
  double d_y = 0.0;  // a * j_y (其中 a = 0.5 * T_uniform)
  double d_z = 0.0;  // a * j_z
  double h_y = 0.0675;
  double h_z = 0.0625;
};

constexpr std::array<double, 7> kGL7Nodes{
  -0.9491079123427585, -0.7415311855993945, -0.4058451513773972, 0.0,
  0.4058451513773972,  0.7415311855993945,  0.9491079123427585};

constexpr std::array<double, 7> kGL7Weights{
  0.1294849661688697, 0.2797053914892766, 0.3818300505051189, 0.4179591836734694,
  0.3818300505051189, 0.2797053914892766, 0.1294849661688697};

struct ShearModel
{
  double mu_y = 0.0;
  double mu_t = 0.0;
  double sigma_t = 1e-3;
  double sigma_cond = 1e-3;
  double mean_slope = 0.0;
  double r = 0.0;
  double D = 0.0;
  double h_y = 0.0;
  double h_z = 0.0;
};

inline ShearModel make_shear(RectProblem p) noexcept
{
  if (std::abs(p.d_z) > std::abs(p.d_y)) {
    std::swap(p.mu_y, p.mu_z);
    std::swap(p.sigma_y, p.sigma_z);
    std::swap(p.d_y, p.d_z);
    std::swap(p.h_y, p.h_z);
  }
  const double sy = std::max(1e-9, p.sigma_y);
  const double sz = std::max(1e-9, p.sigma_z);
  const double rho = std::clamp(p.rho, -1.0 + 1e-12, 1.0 - 1e-12);
  const double r = (p.d_y == 0.0) ? 0.0 : (p.d_z / p.d_y);

  const double rho_res = std::max(0.0, (1.0 - rho) * (1.0 + rho));
  const double sqrt_rho_res = std::sqrt(rho_res);
  const double q = r * sy - rho * sz;
  const double sigma_t = std::max(1e-12, std::hypot(q, sz * sqrt_rho_res));
  const double cov_st = sy * (rho * sz - r * sy);
  const double sigma_cond = (sy * sz * sqrt_rho_res) / sigma_t;

  return {p.mu_y, p.mu_z - r * p.mu_y, sigma_t, sigma_cond, cov_st / sigma_t,
          r,      std::abs(p.d_y),     p.h_y,   p.h_z};
}

inline double shear_integrand(const ShearModel & m, double x) noexcept
{
  const double t = std::fma(m.sigma_t, x, m.mu_t);
  double lo = -m.h_y;
  double hi = m.h_y;
  if (m.r == 0.0) {
    if (std::abs(t) > m.h_z) return 0.0;
  } else {
    const double s1 = (-m.h_z - t) / m.r;
    const double s2 = (m.h_z - t) / m.r;
    lo = std::max(lo, std::min(s1, s2));
    hi = std::min(hi, std::max(s1, s2));
  }
  if (!(lo < hi)) return 0.0;
  const double mean = std::fma(m.mean_slope, x, m.mu_y);
  return normal_pdf(x) * uniform_gaussian_interval(lo, hi, mean, m.sigma_cond, m.D);
}

inline double shear_gl7_panel(const ShearModel & m, double a, double b) noexcept
{
  const double center = 0.5 * (a + b);
  const double radius = 0.5 * (b - a);
  double sum = 0.0;
  for (std::size_t k = 0; k < 7; ++k) {
    const double x = std::fma(radius, kGL7Nodes[k], center);
    sum = std::fma(kGL7Weights[k], shear_integrand(m, x), sum);
  }
  return radius * sum;
}

// 精确剪切降维计算 P(e_0 + d*U(-1,1) in [-h_y,h_y] x [-h_z,h_z])
inline double probability_shear(const RectProblem & p) noexcept
{
  if (!(std::isfinite(p.h_y) && std::isfinite(p.h_z) && p.h_y > 0.0 && p.h_z > 0.0)) return 0.0;
  if (!(std::isfinite(p.mu_y) && std::isfinite(p.mu_z) &&
        std::isfinite(p.sigma_y) && std::isfinite(p.sigma_z) &&
        std::isfinite(p.rho) && std::isfinite(p.d_y) && std::isfinite(p.d_z))) {
    return 0.0;
  }
  if (p.sigma_y < 0.0 || p.sigma_z < 0.0) return 0.0;

  // 特殊零耦合/零方差/退化快路径：无剪切且 sigma=0、rho=0 或 |rho|->1 时无需数值积分
  if (p.d_y == 0.0 && p.d_z == 0.0) {
    const bool sy_zero = (p.sigma_y == 0.0);
    const bool sz_zero = (p.sigma_z == 0.0);
    if (sy_zero && sz_zero) {
      return (std::abs(p.mu_y) <= p.h_y && std::abs(p.mu_z) <= p.h_z) ? 1.0 : 0.0;
    }
    if (sy_zero) {
      if (std::abs(p.mu_y) > p.h_y) return 0.0;
      return std::clamp(
        normal_interval((-p.h_z - p.mu_z) / p.sigma_z, (p.h_z - p.mu_z) / p.sigma_z), 0.0, 1.0);
    }
    if (sz_zero) {
      if (std::abs(p.mu_z) > p.h_z) return 0.0;
      return std::clamp(
        normal_interval((-p.h_y - p.mu_y) / p.sigma_y, (p.h_y - p.mu_y) / p.sigma_y), 0.0, 1.0);
    }
    if (std::abs(p.rho) < 1e-12) {
      return std::clamp(
        uniform_gaussian_interval(-p.h_y, p.h_y, p.mu_y, p.sigma_y, 0.0) *
          uniform_gaussian_interval(-p.h_z, p.h_z, p.mu_z, p.sigma_z, 0.0),
        0.0, 1.0);
    }
    // 近奇异 |rho| -> 1 投影到秩一极限分布（避免 sqrt(1 - rho^2) 病态消减）
    if (std::abs(p.rho) > 1.0 - 1e-6) {
      const double lo_y = (-p.h_y - p.mu_y) / p.sigma_y;
      const double hi_y = (p.h_y - p.mu_y) / p.sigma_y;
      double lo_z = (-p.h_z - p.mu_z) / p.sigma_z;
      double hi_z = (p.h_z - p.mu_z) / p.sigma_z;
      if (p.rho < 0.0) {
        const double tmp_lo = -hi_z;
        const double tmp_hi = -lo_z;
        lo_z = tmp_lo;
        hi_z = tmp_hi;
      }
      return std::clamp(normal_interval(std::max(lo_y, lo_z), std::min(hi_y, hi_z)), 0.0, 1.0);
    }
  }
  if (std::abs(p.rho) < 1e-12) {
    if (p.d_z == 0.0) {
      return std::clamp(
        uniform_gaussian_interval(-p.h_y, p.h_y, p.mu_y, p.sigma_y, std::abs(p.d_y)) *
          uniform_gaussian_interval(-p.h_z, p.h_z, p.mu_z, p.sigma_z, 0.0),
        0.0, 1.0);
    }
    if (p.d_y == 0.0) {
      return std::clamp(
        uniform_gaussian_interval(-p.h_y, p.h_y, p.mu_y, p.sigma_y, 0.0) *
          uniform_gaussian_interval(-p.h_z, p.h_z, p.mu_z, p.sigma_z, std::abs(p.d_z)),
        0.0, 1.0);
    }
  }

  const ShearModel m = make_shear(p);
  constexpr double kTruncSigma = 7.0;
  constexpr double kMaxPanelWidth = 1.0;

  const double extent = m.h_z + std::abs(m.r) * m.h_y;
  const double xmin = std::max(-kTruncSigma, (-extent - m.mu_t) / m.sigma_t);
  const double xmax = std::min(kTruncSigma, (extent - m.mu_t) / m.sigma_t);
  if (!(xmin < xmax)) return 0.0;

  std::array<double, 12> cut{};
  std::size_t count = 0;
  cut[count++] = xmin;
  cut[count++] = xmax;
  for (int sy : {-1, 1}) {
    for (int sz : {-1, 1}) {
      const double t = sz * m.h_z - m.r * sy * m.h_y;
      const double x = (t - m.mu_t) / m.sigma_t;
      if (x > xmin && x < xmax) cut[count++] = x;
    }
  }
  // 高相关近奇异时，条件 CDF 在 mean(x) = ±h_y (±D) 处形成陡峭阶跃/斜坡转折，加入断点消除 GL7 积分跳变
  if (std::abs(m.mean_slope) > 1e-12) {
    if (m.D == 0.0) {
      for (int sy : {-1, 1}) {
        const double x = (sy * m.h_y - m.mu_y) / m.mean_slope;
        if (x > xmin && x < xmax) cut[count++] = x;
      }
    } else {
      for (int sy : {-1, 1}) {
        for (int sd : {-1, 1}) {
          const double x = (sy * m.h_y + sd * m.D - m.mu_y) / m.mean_slope;
          if (x > xmin && x < xmax && count < cut.size()) cut[count++] = x;
        }
      }
    }
  }
  for (std::size_t i = 1; i < count; ++i) {
    const double v = cut[i];
    std::size_t j = i;
    while (j > 0 && cut[j - 1] > v) {
      cut[j] = cut[j - 1];
      --j;
    }
    cut[j] = v;
  }

  double result = 0.0;
  for (std::size_t i = 1; i < count; ++i) {
    const double a = cut[i - 1];
    const double b = cut[i];
    if (!(a < b)) continue;
    const int panels = std::max(1, static_cast<int>(std::ceil((b - a) / kMaxPanelWidth)));
    const double width = (b - a) / panels;
    for (int k = 0; k < panels; ++k) {
      result += shear_gl7_panel(m, a + k * width, a + (k + 1) * width);
    }
  }
  return std::clamp(result, 0.0, 1.0);
}

// 叠加独立伯努利重尾尖峰 B*Delta_s（精确二分量混合）
inline double probability_shear_with_spike(
  const RectProblem & p, double spike_prob, double spike_y, double spike_z) noexcept
{
  if (!(std::isfinite(spike_prob) && std::isfinite(spike_y) && std::isfinite(spike_z))) {
    return probability_shear(p);
  }
  const double prob = std::clamp(spike_prob, 0.0, 1.0);
  if (prob <= 0.0 || (spike_y == 0.0 && spike_z == 0.0)) {
    return probability_shear(p);
  }
  RectProblem shifted = p;
  shifted.mu_y += spike_y;
  shifted.mu_z += spike_z;
  if (prob >= 1.0) return probability_shear(shifted);
  const double p0 = probability_shear(p);
  const double p1 = probability_shear(shifted);
  return std::clamp(std::fma(prob, p1 - p0, p0), 0.0, 1.0);
}

}  // namespace delay_prob
}  // namespace auto_aim

#endif  // AUTO_AIM__DELAY_RECT_PROB_HPP
