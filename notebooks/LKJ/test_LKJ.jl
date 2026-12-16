### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 30bf8908-6356-544e-8e2d-5d0114aa8a71
md"""
# A covariance matrix two ways

Observations from a 3-dimensional normal with known correlations and scales.
The covariance is estimated twice: with a `corr_matrix` and an `lkj_corr`
prior, and with its Cholesky factor (`cholesky_factor_corr`,
`lkj_corr_cholesky`). Both should recover the true values and agree.

This notebook runs `examples/LKJ/test_LKJ.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 49ffb9af-0001-5e12-9dcc-687f8d46d45d
using Pkg

# ╔═╡ e2337ab5-2813-5a19-873d-7c2d4d936a12
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 3c800a30-6a1e-5e16-bc5d-3e7466814761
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
	using Distributions, LinearAlgebra, Random
end

# ╔═╡ fa19fee9-b229-5a9c-bdbd-0c2eb7f45602
notebook_layout()

# ╔═╡ d9b56fcb-db81-5a07-8408-1028c29f94e2
TableOfContents()

# ╔═╡ 1097bc7a-6abb-543d-87e0-f8e8beab2db6
md"""
## Simulated data
"""

# ╔═╡ bbc45a37-0158-56c1-81cf-3358e50af403
true_Omega = [1 0.3 0.2; 0.3 1 0.1; 0.2 0.1 1]

# ╔═╡ b24df019-a943-5f47-aa43-9fdd85506029
true_sigma = [1, 2, 3]

# ╔═╡ 56158c85-051b-5731-b174-9d50908fcced
lkj_y = let
	Random.seed!(4)
	Sigma = diagm(true_sigma) * true_Omega * diagm(true_sigma)
	rand(MvNormal([0, 0, 0], Sigma), 100)
end

# ╔═╡ 0edc0a6b-f4f5-560a-9b68-e3bd67bc3bdb
md"""
`array[N] vector[J] y` in Stan is an N × J matrix in Julia:
"""

# ╔═╡ 6d339735-5e30-5cc5-9792-aee01e731819
lkj_data = (N = 100, J = 3, y = Matrix(transpose(lkj_y)), Zero = zeros(3))

# ╔═╡ 714d1bbf-c2dc-59c4-9fc1-a0e04469afb4
md"""
## The two Stan programs
"""

# ╔═╡ f0b69f31-6806-564c-90b3-0530dcd63dc3
corr_stan = "
data {
  int<lower=1> N; // number of observations
  int<lower=1> J; // dimension of observations
  array[N] vector[J] y; // observations
  vector[J] Zero; // a vector of Zeros (fixed means of observations)
}
parameters {
  corr_matrix[J] Omega;
  vector<lower=0>[J] sigma; // v10 left sigma unbounded
}
transformed parameters {
  cov_matrix[J] Sigma;
  Sigma = quad_form_diag(Omega, sigma);
}
model {
  y ~ multi_normal(Zero,Sigma); // sampling distribution of the observations
  sigma ~ cauchy(0, 5); // prior on the standard deviations
  Omega ~ lkj_corr(1); // LKJ prior on the correlation matrix
}";

# ╔═╡ be13d2c2-6456-5db6-b240-d23853c92b07
cholesky_stan = "
data {
  int<lower=1> N; // number of observations
  int<lower=1> J; // dimension of observations
  array[N] vector[J] y; // observations
  vector[J] Zero; // a vector of Zeros (fixed means of observations)
}
parameters {
  cholesky_factor_corr[J] Lcorr;
  vector<lower=0>[J] sigma; // v10 left sigma unbounded
}
model {
  y ~ multi_normal_cholesky(Zero, diag_pre_multiply(sigma, Lcorr));
  sigma ~ cauchy(0, 5);
  Lcorr ~ lkj_corr_cholesky(1);
}
generated quantities {
  matrix[J,J] Omega;
  matrix[J,J] Sigma;
  Omega = multiply_lower_tri_self_transpose(Lcorr);
  Sigma = quad_form_diag(Omega, sigma);
}";

# ╔═╡ 104b8f41-8a55-5f22-a315-50f5c481c36f
md"""
## Sample both, 9000 draws per chain

The first run also asks CmdStan for 18 significant figures in its output.
"""

# ╔═╡ 32bc3bc5-851d-5208-9b9b-126c37c09200
lkj_fit1 = stan(StanModel("stan1_0s", corr_stan), Sample(num_samples = 9000);
	data = lkj_data, output = OutputSettings(sig_figs = 18))

# ╔═╡ 6e51af5a-ce77-5543-ab96-af82427c384d
lkj_fit2 = stan(StanModel("stan2_0s", cholesky_stan), Sample(num_samples = 9000); data = lkj_data)

# ╔═╡ bd450cbc-7db1-5fb0-90d6-22a1dc2cfe25
md"""
## Summaries
"""

# ╔═╡ a43a5c13-5795-5dc5-b04e-8f11397501a7
summary_df(lkj_fit1, [:Omega, :sigma])

# ╔═╡ d0ec7a89-12ac-52f4-a678-adb9fef7d7d8
summary_df(lkj_fit2, [:Omega, :sigma])

# ╔═╡ 0033a7b1-d47e-5231-8d6b-2eca24298c3c
md"""
## Nested: `Omega` as a 3 × 3 matrix per draw
"""

# ╔═╡ 3b59d3d1-0670-56b9-8beb-11197fcb9d99
ndf = DataFrame(lkj_fit2; nested = true)

# ╔═╡ bb6f8435-b160-5768-a9b0-26485e49e5da
Om = stan_variable(lkj_fit2, :Omega)

# ╔═╡ cfbb97ed-0adc-5dc8-96fa-2d233b6fb6d0
md"""
## Both models against the truth

The dashed lines are the true values.
"""

# ╔═╡ b2539a01-b0fa-54c1-b9ab-c2984ab7a639
let
	O1 = stan_variable(lkj_fit1, :Omega)
	O2 = stan_variable(lkj_fit2, :Omega)
	ij = [(1, 2), (1, 3), (2, 3)]
	el(i, j) = "Omega[$i,$j]"
	rows = vcat([vcat(
		DataFrame(value = O1[:, i, j], element = el(i, j), model = "corr_matrix"),
		DataFrame(value = O2[:, i, j], element = el(i, j), model = "cholesky_factor_corr"))
		for (i, j) in ij]...)
	truth = DataFrame(element = [el(i, j) for (i, j) in ij],
		value = [true_Omega[i, j] for (i, j) in ij])
	plt = data(rows) * mapping(:value, color = :model, layout = :element) *
			AlgebraOfGraphics.density() +
		data(truth) * mapping(:value, layout = :element) *
			visual(VLines; color = :black, linestyle = :dash)
	draw(plt; facet = (; linkxaxes = :none, linkyaxes = :none),
		figure = (; size = (1050, 360)))
end

# ╔═╡ d073a7ac-1656-50eb-b4db-46cacadf8868
let
	s1 = stan_variable(lkj_fit1, :sigma)
	s2 = stan_variable(lkj_fit2, :sigma)
	rows = vcat([vcat(
		DataFrame(value = s1[:, k], element = "sigma[$k]", model = "corr_matrix"),
		DataFrame(value = s2[:, k], element = "sigma[$k]", model = "cholesky_factor_corr"))
		for k in 1:3]...)
	truth = DataFrame(element = ["sigma[$k]" for k in 1:3], value = Float64.(true_sigma))
	plt = data(rows) * mapping(:value, color = :model, layout = :element) *
			AlgebraOfGraphics.density() +
		data(truth) * mapping(:value, layout = :element) *
			visual(VLines; color = :black, linestyle = :dash)
	draw(plt; facet = (; linkxaxes = :none, linkyaxes = :none),
		figure = (; size = (1050, 360)))
end

# ╔═╡ a6675078-c871-50d6-8b19-b811416e4909
md"""
## Checks
"""

# ╔═╡ d3ea8526-be99-5265-888d-aa4f590d43c2
@testset "LKJ" begin
	@test size(ndf, 1) == 36000
	@test all(ndf.Omega[i] == Om[i, :, :] for i in 1:10)
	@test vec(mean(stan_variable(lkj_fit2, :sigma); dims = 1)) ≈ [1, 2, 3] rtol = 0.3
	@test vec(mean(stan_variable(lkj_fit1, :sigma); dims = 1)) ≈
		vec(mean(stan_variable(lkj_fit2, :sigma); dims = 1)) rtol = 0.05
end

# ╔═╡ Cell order:
# ╟─30bf8908-6356-544e-8e2d-5d0114aa8a71
# ╠═49ffb9af-0001-5e12-9dcc-687f8d46d45d
# ╠═e2337ab5-2813-5a19-873d-7c2d4d936a12
# ╠═3c800a30-6a1e-5e16-bc5d-3e7466814761
# ╠═fa19fee9-b229-5a9c-bdbd-0c2eb7f45602
# ╠═d9b56fcb-db81-5a07-8408-1028c29f94e2
# ╟─1097bc7a-6abb-543d-87e0-f8e8beab2db6
# ╠═bbc45a37-0158-56c1-81cf-3358e50af403
# ╠═b24df019-a943-5f47-aa43-9fdd85506029
# ╠═56158c85-051b-5731-b174-9d50908fcced
# ╟─0edc0a6b-f4f5-560a-9b68-e3bd67bc3bdb
# ╠═6d339735-5e30-5cc5-9792-aee01e731819
# ╟─714d1bbf-c2dc-59c4-9fc1-a0e04469afb4
# ╠═f0b69f31-6806-564c-90b3-0530dcd63dc3
# ╠═be13d2c2-6456-5db6-b240-d23853c92b07
# ╟─104b8f41-8a55-5f22-a315-50f5c481c36f
# ╠═32bc3bc5-851d-5208-9b9b-126c37c09200
# ╠═6e51af5a-ce77-5543-ab96-af82427c384d
# ╟─bd450cbc-7db1-5fb0-90d6-22a1dc2cfe25
# ╠═a43a5c13-5795-5dc5-b04e-8f11397501a7
# ╠═d0ec7a89-12ac-52f4-a678-adb9fef7d7d8
# ╟─0033a7b1-d47e-5231-8d6b-2eca24298c3c
# ╠═3b59d3d1-0670-56b9-8beb-11197fcb9d99
# ╠═bb6f8435-b160-5768-a9b0-26485e49e5da
# ╟─cfbb97ed-0adc-5dc8-96fa-2d233b6fb6d0
# ╠═b2539a01-b0fa-54c1-b9ab-c2984ab7a639
# ╠═d073a7ac-1656-50eb-b4db-46cacadf8868
# ╟─a6675078-c871-50d6-8b19-b811416e4909
# ╠═d3ea8526-be99-5265-888d-aa4f590d43c2
