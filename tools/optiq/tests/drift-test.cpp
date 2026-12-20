// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#include "../stage/optiq-drift.h"
#include <stdexcept>
#include <sstream>
#include <iostream>

static void check(bool ok) { if (!ok) throw std::runtime_error("drift check failed"); }

static optiq_drift::sample measure(const std::vector<double> & q, const std::vector<double> & v, double eps = 0) {
    double sd = 0, sx = 0, sq = 0, dot = 0;
    for (size_t i = 0; i < q.size(); ++i) {
        const double d = q[i] - v[i]; sd += d * d; sx += v[i] * v[i]; sq += q[i] * q[i]; dot += v[i] * d;
    }
    return optiq_drift::measure(sd, sx, sq, dot, q.size(), eps);
}
int main() {
    const auto radial = measure({110, 110}, {100, 100});
    check(std::fabs(radial.relative - 0.1) < 1e-6 && std::fabs(radial.radial - 0.1) < 1e-6);
    check(radial.perpendicular < 1e-6 && radial.normalized < 1e-6);
    const auto angular = measure({101, 99}, {100, 100});
    check(std::fabs(angular.radial) < 1e-6 && std::fabs(angular.perpendicular - 0.01) < 1e-6);
    check(angular.normalized > 0.009 && angular.normalized < 0.011);
    for (const auto & q : {std::vector<double>{3, 8}, std::vector<double>{-4, -2}, std::vector<double>{0, 0}}) {
        const auto x = measure(q, {2, -1}, 1e-6);
        check(std::fabs(x.relative * x.relative - x.radial * x.radial - x.perpendicular * x.perpendicular) < 1e-5);
    }
    const auto zero = measure({0, 0}, {0, 0}); check(zero.relative == 0 && zero.normalized == 0);
    const auto undefined = measure({1, 0}, {0, 0}); check(std::isinf(undefined.relative) && std::isnan(undefined.radial));
    std::vector<optiq_drift::sample> values(1000);
    values[0].relative = 1; values[512].relative = 2; values[999].relative = 10;
    const auto m = optiq_drift::summarize(values, 512, [](const auto & x) { return x.relative; });
    check(m.first_count == 2 && m.tail_count == 1 && m.tail_first == 0 && m.all999 == 10);
    check(m.first50 == 2 && m.first95 == 2 && m.firstmax == 2 && m.nonfirst999 == 10);
    values[0].relative = 20;
    const auto bos = optiq_drift::summarize(values, 512, [](const auto & x) { return x.relative; });
    check(bos.tail_first == 1 && optiq_drift::tail_share(bos) == 1);
    const auto one = optiq_drift::summarize(values, 1, [](const auto & x) { return x.relative; });
    check(std::isnan(one.nonfirst999));
    std::ostringstream json; optiq_drift::write(json, one); check(json.str().find("\"p999_nonfirst\":null") != std::string::npos);
    const auto empty = optiq_drift::summarize({}, 512, [](const auto & x) { return x.relative; }); check(empty.count == 0 && empty.tail_count == 0);
    std::cout << "drift: radial/angular decomposition, unit-RMS distance, zero norms, independent BOS quantiles and tail membership OK\n";
}
