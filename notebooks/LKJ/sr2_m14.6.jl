### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 8e81757d-2da2-57e6-877d-bee43b5ac375
md"""
# An instrumental variable (Statistical Rethinking m14.6)

Education `E` and wages `W` share an unobserved confound `U`; the quarter of
birth `Q` affects `E` only, so it can serve as an instrument. The model fits
`E` and `W` jointly with a correlation matrix `Rho` (LKJ prior). In the
simulation `E` has no effect on `W`: `bEW` should be near zero, while the
confound shows up as a positive `Rho[1,2]`.

This notebook runs `examples/LKJ/sr2_m14.6.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ c2bb75e4-3bd2-5aba-a6f9-ea72e638e6ce
using Pkg

# ╔═╡ 7142764e-f399-50c1-9f2b-e9f65fc77b5a
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 397e1536-b97f-53a1-8ecd-ac523ded61fa
begin
	# Stan, and the examples' data files
	using CmdStan, CmdStanExamples
	# Results as tables
	using DataFrames, MCMCChains, Statistics
	# Graphics
	using CairoMakie, AlgebraOfGraphics
	# Plot helpers of this project, Pluto widgets, checks
	using CmdStanExamplesPluto, PlutoUI, Test
	# Page layout, from the StatisticalRethinking support package
	using StatisticalRethinkingCmdStanPlutoSupport: notebook_layout
	# Used by this example
	using Distributions, Random, StatsBase
end

# ╔═╡ fb3e7e17-32a5-5195-a6a6-4357a5871d5b
notebook_layout()

# ╔═╡ c39e238b-dae5-5ecf-a264-b1cd732a81ae
TableOfContents()

# ╔═╡ a719c4c6-660f-5f17-adcf-7b0f17bd7b3d
md"""
## Simulated data
"""

# ╔═╡ 872003fd-c6fa-5d61-9ee1-6b3c3e417439
iv = let
	Random.seed!(3)
	N = 500
	U_sim = rand(Normal(), N)
	Q_sim = sample(1:4, N; replace = true)
	E_sim = [rand(Normal(U_sim[i] + Q_sim[i])) for i in 1:N]
	W_sim = [rand(Normal(U_sim[i] + 0 * Q_sim[i])) for i in 1:N]
	DataFrame(W = standardize(ZScoreTransform, W_sim),
		E = standardize(ZScoreTransform, E_sim),
		Q = standardize(ZScoreTransform, Float64.(Q_sim)), quarter = Q_sim)
end

# ╔═╡ 588d2837-b307-54be-95b4-f245d48c87d7
draw(data(iv) * mapping(:E, :W, color = :quarter => nonnumeric => "quarter") *
	visual(Scatter; alpha = 0.6))

# ╔═╡ 4fe8e8ae-9a1d-56b0-b4aa-d8250b1e5443
md"""
## The Stan program
"""

# ╔═╡ e78c643b-fe66-5bd2-a654-e04d63ada7d3
m14_6_stan = "
data{
    vector[500] W;
    vector[500] E;
    vector[500] Q;
}
parameters{
    real aE;
    real aW;
    real bQE;
    real bEW;
    corr_matrix[2] Rho;
    vector<lower=0>[2] Sigma;
}
model{
    vector[500] muW;
    vector[500] muE;
    Sigma ~ exponential( 1 );
    Rho ~ lkj_corr( 2 );
    bEW ~ normal( 0 , 0.5 );
    bQE ~ normal( 0 , 0.5 );
    aW ~ normal( 0 , 0.2 );
    aE ~ normal( 0 , 0.2 );
    for ( i in 1:500 ) {
        muE[i] = aE + bQE * Q[i];
    }
    for ( i in 1:500 ) {
        muW[i] = aW + bEW * E[i];
    }
    {
        array[500] vector[2] YY;   // v10 had array[2] vector[500]
        array[500] vector[2] MU;
        for ( j in 1:500 ) MU[j] = [ muW[j] , muE[j] ]';
        for ( j in 1:500 ) YY[j] = [ W[j] , E[j] ]';
        YY ~ multi_normal( MU , quad_form_diag(Rho , Sigma) );
    }
}";

# ╔═╡ 266d1396-9e17-529b-9097-9e5e0b6a0966
md"""
## Sample
"""

# ╔═╡ 2cc632c6-9215-5e94-bdf2-9d9dcf57e62c
m14_6s = StanModel("m14_6s", m14_6_stan)

# ╔═╡ e1d6bad0-fcfe-5fd0-845a-037ca4d2bd9e
iv_fit = stan(m14_6s; data = (W = iv.W, E = iv.E, Q = iv.Q))

# ╔═╡ aa4d8767-31c0-5a67-a674-9786a33a4012
md"""
## Summary
"""

# ╔═╡ 1c26ecab-7309-5661-b0de-11de4f9397ee
summary_df(iv_fit, [:aE, :aW, :bQE, :bEW, :Rho, :Sigma])

# ╔═╡ 34c3ee18-076a-56de-8316-8d569f44985e
md"""
For comparison, `precis(m14.6, depth = 3)` in Statistical Rethinking (on its own simulated data):

| | mean | sd | 5.5% | 94.5% |
|---|---|---|---|---|
| aE | 0.00 | 0.04 | -0.06 | 0.06 |
| aW | 0.00 | 0.04 | -0.07 | 0.07 |
| bQE | 0.59 | 0.03 | 0.53 | 0.64 |
| bEW | -0.05 | 0.07 | -0.17 | 0.07 |
| Rho[1,2] | 0.54 | 0.05 | 0.46 | 0.62 |
| Sigma[1] | 1.02 | 0.04 | 0.96 | 1.10 |
| Sigma[2] | 0.81 | 0.03 | 0.77 | 0.85 |
"""

# ╔═╡ fbc76881-8721-5c81-a7f2-5183dfae1b4d
md"""
## `Rho` as a 2 × 2 matrix per draw
"""

# ╔═╡ ae00214a-0d17-5bdb-a52f-33efbcd8f49b
ndf = DataFrame(iv_fit; nested = true)

# ╔═╡ 9843af7b-ce3c-5920-9a07-49e77cf8d0c6
ndf.Rho[1]

# ╔═╡ 35445287-dd9d-5248-9887-9502a3a49fd6
md"""
## Plots
"""

# ╔═╡ 2529e43d-951b-53fe-8289-455661b17e6b
plot_density(iv_fit, [:bQE, :bEW, "Rho.1.2"])

# ╔═╡ 289ae1ca-5c12-507f-825b-bf2c71506d51
plot_pairs(iv_fit, "bEW", "Rho.1.2")

# ╔═╡ c92f72e6-d927-5e5c-b020-1d6b02578b00
plot_intervals(iv_fit, [:aE, :aW, :bQE, :bEW, :Sigma])

# ╔═╡ 5c7ff5f2-48b0-536e-b20a-0e08b1d23b64
md"""
## Checks
"""

# ╔═╡ cfd87b68-dd76-550d-b1a0-e965804a6f64
@testset "m14.6" begin
	@test size(ndf, 1) == 4000
	@test size(ndf.Rho[1]) == (2, 2)
	@test mean(stan_variable(iv_fit, :bQE)) > 0.3
end

# ╔═╡ Cell order:
# ╟─8e81757d-2da2-57e6-877d-bee43b5ac375
# ╠═c2bb75e4-3bd2-5aba-a6f9-ea72e638e6ce
# ╠═7142764e-f399-50c1-9f2b-e9f65fc77b5a
# ╠═397e1536-b97f-53a1-8ecd-ac523ded61fa
# ╠═fb3e7e17-32a5-5195-a6a6-4357a5871d5b
# ╠═c39e238b-dae5-5ecf-a264-b1cd732a81ae
# ╟─a719c4c6-660f-5f17-adcf-7b0f17bd7b3d
# ╠═872003fd-c6fa-5d61-9ee1-6b3c3e417439
# ╠═588d2837-b307-54be-95b4-f245d48c87d7
# ╟─4fe8e8ae-9a1d-56b0-b4aa-d8250b1e5443
# ╠═e78c643b-fe66-5bd2-a654-e04d63ada7d3
# ╟─266d1396-9e17-529b-9097-9e5e0b6a0966
# ╠═2cc632c6-9215-5e94-bdf2-9d9dcf57e62c
# ╠═e1d6bad0-fcfe-5fd0-845a-037ca4d2bd9e
# ╟─aa4d8767-31c0-5a67-a674-9786a33a4012
# ╠═1c26ecab-7309-5661-b0de-11de4f9397ee
# ╟─34c3ee18-076a-56de-8316-8d569f44985e
# ╟─fbc76881-8721-5c81-a7f2-5183dfae1b4d
# ╠═ae00214a-0d17-5bdb-a52f-33efbcd8f49b
# ╠═9843af7b-ce3c-5920-9a07-49e77cf8d0c6
# ╟─35445287-dd9d-5248-9887-9502a3a49fd6
# ╠═2529e43d-951b-53fe-8289-455661b17e6b
# ╠═289ae1ca-5c12-507f-825b-bf2c71506d51
# ╠═c92f72e6-d927-5e5c-b020-1d6b02578b00
# ╟─5c7ff5f2-48b0-536e-b20a-0e08b1d23b64
# ╠═cfd87b68-dd76-550d-b1a0-e965804a6f64
