// Copyright © 2026 Apple Inc.

/// The Metal functions of the score of an expert, one place for the kernels that pick the
/// experts of a row.
///
/// `router_score(x)` is the sigmoid of a router logit, as MLX computes it. `router_key(sum)` is
/// the sort key of a score with its bias. A NaN compares false with each key, thus no rank and
/// no maximum finds it. As the lowest key it takes part, thus each chosen expert exists.
package let metalRouterScoreDeclaration = """
    inline float router_score(float x) {
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
        return x < 0.0f ? y : 1.0f - y;
    }

    inline float router_key(float sum) {
        return metal::isnan(sum) ? -INFINITY : sum;
    }

    """
