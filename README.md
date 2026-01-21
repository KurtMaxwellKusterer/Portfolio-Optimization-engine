# Portfolio Optimization Frameworks

This repository showcases the implementation and comparison of portfolio optimization models commonly used in quantitative finance and asset management.

The initial model implements Markowitz Mean–Variance Optimization on a portfolio of Apple, Microsoft, and Google (Alphabet). It serves as a baseline framework for analyzing the trade-off between expected returns and portfolio risk, highlighting key challenges such as estimation error, correlation instability, and sensitivity to input assumptions.

The repository then extends to the Black–Litterman model, a professional, industry-standard approach widely adopted by institutional investors. Black–Litterman improves allocation stability by combining market-implied equilibrium returns with investor views using a Bayesian framework. This model demonstrates practical portfolio construction under uncertainty and aligns theoretical optimization with real-world investment intuition.

Extensions and Future Work: 

 - The framework is designed for extensibility and may include:

 - Risk-focused allocations (Minimum Variance, Risk Parity)

 - Downside-risk optimization (CVaR, semi-variance)

 - Robust and regularized optimization to mitigate parameter uncertainty

 - Factor-based portfolio construction and exposure control

 - Machine learning–assisted allocation and dynamic rebalancing

Each implementation emphasizes model assumptions, numerical stability, and real-world applicability, making the repository suitable as a practical demonstration of quantitative portfolio construction skills.
