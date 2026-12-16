### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 895d9b79-c48a-5aa3-b362-1b62004b7b14
md"""
# quap: a quadratic approximation (Statistical Rethinking m4.1)

`quap` finds the posterior mode with `Optimize`, then runs CmdStan's
`Laplace` method there: a normal approximation of the posterior, as `quap` in
Statistical Rethinking. It replaces StanQuap.jl's `stan_quap`. The heights of
the !Kung adults are used, and the approximation is compared with NUTS.

This notebook runs `examples/Methods/Quap/howell1.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 2cd57dc1-6ec2-58c9-8730-ba745f92f2af
using Pkg

# ╔═╡ 0e0c3d4d-e1cc-5261-b91c-f7d13ce4ed2c
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ 46e5d23d-59e1-561b-93ac-bbcb42e82ad0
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
	using CSV
end

# ╔═╡ eae38ef0-37db-5b09-8f9a-4818495602d5
notebook_layout()

# ╔═╡ e24a6930-6047-54f6-8f91-bd90e7f89a77
TableOfContents()

# ╔═╡ 7f76c707-6df3-5b4b-bfcd-df2ff1a96af8
md"""
## The data: adult heights
"""

# ╔═╡ ca1b3b92-f00b-51cc-81e8-65f8762df776
howell = filter(row -> row.age >= 18, CSV.read(data_path("Howell1.csv"), DataFrame))

# ╔═╡ 27242dc1-2c43-52e7-81f2-44848857bb68
draw(data(howell) * mapping(:height => "height (cm)") *
	AlgebraOfGraphics.histogram(; bins = 30); figure = (; size = (650, 380)))

# ╔═╡ cbeb03a8-44cb-5555-bd1d-07160b709d51
md"""
## The Stan program
"""

# ╔═╡ 2f8ff447-e7b9-5147-986a-a44a619552a1
s4_1_stan = "
// Inferring the mean and std
data {
  int N;
  array[N] real<lower=0> h;
}
parameters {
  real<lower=0.1> sigma;
  real<lower=100,upper=180> mu;
}
model {
  // Priors for mu and sigma
  mu ~ normal(178, 20);
  sigma ~ exponential(1);
  // Observed heights
  h ~ normal(mu, sigma);
}
";

# ╔═╡ 2050aa87-d375-5257-8d8f-07f0099906cd
howell_data = (N = nrow(howell), h = howell.height)

# ╔═╡ 5b82fd55-c550-5e09-a6b5-7de472298619
inits = (mu = 160.0, sigma = 10.0)

# ╔═╡ 8dd5badb-d0f7-58b2-996e-f61043f1c715
m4_1 = StanModel("s4.1s", s4_1_stan)

# ╔═╡ 2b989e13-87d8-5526-923e-a5540300fd33
md"""
## The quadratic approximation
"""

# ╔═╡ 69f5d10d-1f64-5661-8d47-bdcdfa7b942c
q = quap(m4_1; data = howell_data, init = inits)

# ╔═╡ 36ea460e-edaf-5e01-8ef8-c8a0236b0aa3
md"""
The mode and the covariance at the mode:
"""

# ╔═╡ 5aacf8db-349a-5a03-a913-1fd674a2b4ba
q.coef

# ╔═╡ 5b0bc768-816f-55f8-bab9-d0c8d5c82e36
q.vcov

# ╔═╡ a7877e88-44fd-58cd-bf96-e4305270db4f
stan_variables(q.optimize)

# ╔═╡ b131d00b-c015-5707-9209-7ce6545c49da
md"""
## Draws from the approximation, as from any result
"""

# ╔═╡ d6cf5140-b42f-5918-ac16-047654cd2f08
post = DataFrame(q.laplace)

# ╔═╡ 85d4c2c3-cef7-5d68-bf77-c626c80d263f
md"""
## Compared with NUTS
"""

# ╔═╡ 148ab7f1-79f2-5b03-96c2-343720b93e19
nuts = stan(m4_1; data = howell_data, init = inits)

# ╔═╡ 566a6464-7702-5b89-bd00-51b2df5eb3d7
summary_df(nuts)

# ╔═╡ 41d0ed1c-bb23-5cc1-9aeb-91ca8ba9ea24
let
	rows = vcat(
		insertcols!(draws_long(post, [:mu, :sigma]), :method => "quap (Laplace)"),
		insertcols!(draws_long(nuts, [:mu, :sigma]), :method => "NUTS"))
	draw(data(rows) * mapping(:value, color = :method, layout = :parameter) *
		AlgebraOfGraphics.density();
		facet = (; linkxaxes = :none, linkyaxes = :none), figure = (; size = (900, 380)))
end

# ╔═╡ 1154c7ad-428f-5ddb-98e1-d49c6b89379a
plot_pairs(post, "mu", "sigma")

# ╔═╡ b55d3e32-a15f-50ac-aaca-d5f00716d8e0
md"""
## Checks

Statistical Rethinking: `mu` ≈ 154.61 (0.41), `sigma` ≈ 7.73 (0.29).
"""

# ╔═╡ 251dbdc3-6cc0-5bb9-b689-f3d7b3c30ea7
@testset "quap" begin
	@test q.coef.mu ≈ 154.6 atol = 0.5
	@test q.coef.sigma ≈ 7.73 atol = 0.3
	i = findfirst(==("mu"), q.names)
	@test sqrt(q.vcov[i, i]) ≈ 0.41 rtol = 0.2
	@test size(post, 1) == 4000
end

# ╔═╡ Cell order:
# ╟─895d9b79-c48a-5aa3-b362-1b62004b7b14
# ╠═2cd57dc1-6ec2-58c9-8730-ba745f92f2af
# ╠═0e0c3d4d-e1cc-5261-b91c-f7d13ce4ed2c
# ╠═46e5d23d-59e1-561b-93ac-bbcb42e82ad0
# ╠═eae38ef0-37db-5b09-8f9a-4818495602d5
# ╠═e24a6930-6047-54f6-8f91-bd90e7f89a77
# ╟─7f76c707-6df3-5b4b-bfcd-df2ff1a96af8
# ╠═ca1b3b92-f00b-51cc-81e8-65f8762df776
# ╠═27242dc1-2c43-52e7-81f2-44848857bb68
# ╟─cbeb03a8-44cb-5555-bd1d-07160b709d51
# ╠═2f8ff447-e7b9-5147-986a-a44a619552a1
# ╠═2050aa87-d375-5257-8d8f-07f0099906cd
# ╠═5b82fd55-c550-5e09-a6b5-7de472298619
# ╠═8dd5badb-d0f7-58b2-996e-f61043f1c715
# ╟─2b989e13-87d8-5526-923e-a5540300fd33
# ╠═69f5d10d-1f64-5661-8d47-bdcdfa7b942c
# ╟─36ea460e-edaf-5e01-8ef8-c8a0236b0aa3
# ╠═5aacf8db-349a-5a03-a913-1fd674a2b4ba
# ╠═5b0bc768-816f-55f8-bab9-d0c8d5c82e36
# ╠═a7877e88-44fd-58cd-bf96-e4305270db4f
# ╟─b131d00b-c015-5707-9209-7ce6545c49da
# ╠═d6cf5140-b42f-5918-ac16-047654cd2f08
# ╟─85d4c2c3-cef7-5d68-bf77-c626c80d263f
# ╠═148ab7f1-79f2-5b03-96c2-343720b93e19
# ╠═566a6464-7702-5b89-bd00-51b2df5eb3d7
# ╠═41d0ed1c-bb23-5cc1-9aeb-91ca8ba9ea24
# ╠═1154c7ad-428f-5ddb-98e1-d49c6b89379a
# ╟─b55d3e32-a15f-50ac-aaca-d5f00716d8e0
# ╠═251dbdc3-6cc0-5bb9-b689-f3d7b3c30ea7
