// SPDX-FileCopyrightText: 2026 Ivan K
// SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
// See the repository LICENSING.md for mathematical and third-party material.

#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

struct position {
    int seq = 0, pos = 0, flip = 0;
    double tv = 0, ldd = 0, move = 0, rho = 0, margin = 0, dp = 0, p_rest = 0;
    double weight = 1, lost = 0, nll = 0;   // lost: the probability the model took from the reference's token, nll: -ln of the overlap 1 - TV
};

// the overlap of the two distributions, 1 - TV, floored so that a position with no overlap does not make the mean infinite
static double overlap_nll(double tv) { return -std::log(std::max(1.0 - tv, 1e-6)); }

// Each prompt has total weight one, regardless of its valid continuation length.
static double weighted_mean(const std::vector<position> & P, double position::* field) {
    double total = 0, weight = 0;
    for (const auto & p : P) { total += p.weight * (p.*field); weight += p.weight; }
    return weight > 0 ? total / weight : 0;
}

// The mean of the worst `fraction` of the total weight; the position on the boundary counts for the part of its weight that is inside.
static double weighted_cvar(const std::vector<position> & P, double position::* field, double fraction) {
    std::vector<std::pair<double, double>> values;
    double mass = 0;
    for (const auto & p : P) { values.emplace_back(p.*field, p.weight); mass += p.weight; }
    std::sort(values.begin(), values.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    const double target = mass * fraction;
    double left = target, total = 0;
    for (const auto & value : values) {
        const double take = std::min(left, value.second);
        total += take * value.first;
        left -= take;
        if (left <= 0) { break; }
    }
    return target > 0 ? total / target : 0;
}

static double weighted_geomean(const std::vector<position> & P, double position::* field) {
    double total = 0, weight = 0;
    for (const auto & p : P) { total += p.weight * std::log(std::max(p.*field, 1e-12)); weight += p.weight; }
    return weight > 0 ? std::exp(total / weight) : 0;
}

static double weighted_quantile(const std::vector<position> & P, double position::* field, double fraction) {
    std::vector<std::pair<double, double>> values;
    double mass = 0;
    for (const auto & p : P) { values.emplace_back(p.*field, p.weight); mass += p.weight; }
    std::sort(values.begin(), values.end());
    double cumulative = 0;
    for (const auto & value : values) {
        cumulative += value.second;
        if (cumulative >= fraction * mass) { return value.first; }
    }
    return values.empty() ? 0 : values.back().first;
}

// What the model gives to the reference's token more or less than the reference, in percentage points, over every position of the answer.
static double mean_abs_dp(const std::vector<position> & P) {
    double total = 0, weight = 0;
    for (const auto & p : P) { total += p.weight * std::fabs(p.dp); weight += p.weight; }
    return weight > 0 ? 100 * total / weight : 0;
}

static double rms_dp(const std::vector<position> & P) {
    double total = 0, weight = 0;
    for (const auto & p : P) { total += p.weight * p.dp * p.dp; weight += p.weight; }
    return weight > 0 ? 100 * std::sqrt(total / weight) : 0;
}

// The worst 1 % of the probability taken from the reference's token, as a negative number.
static double worst_lost_dp(const std::vector<position> & P) { return -100 * weighted_cvar(P, &position::lost, 0.01); }

static double flip_percent(const std::vector<position> & P) {
    double flips = 0, weight = 0;
    for (const auto & p : P) { flips += p.weight * p.flip; weight += p.weight; }
    return weight > 0 ? 100 * flips / weight : 0;
}

// What an answer costs in divergence from the reference: the sum over its positions of -ln(1 - TV), averaged over the answers (every answer
// weighs one, so the weights add up to their number). e^-x is the chance that the model, coupled with the reference, stays on its path.
static double answer_nats(const std::vector<position> & P) {
    double total = 0, answers = 0;
    for (const auto & p : P) { total += p.nll; answers += p.weight; }
    return answers > 0 ? total / answers : 0;
}

static double share_inside_room(const std::vector<position> & P) {
    double inside = 0, weight = 0;
    for (const auto & p : P) { inside += p.weight * (p.ldd < 1); weight += p.weight; }
    return weight > 0 ? 100 * inside / weight : 0;
}
