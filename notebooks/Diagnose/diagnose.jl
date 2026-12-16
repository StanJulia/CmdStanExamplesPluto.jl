### A Pluto.jl notebook ###
# v0.20.4

using Markdown
using InteractiveUtils

# ╔═╡ 15c22307-89c8-531a-b455-a440ce8fc5ef
md"""
# Neal's funnel: diagnosing a bad parameterization

Neal's funnel in its centered parameterization samples badly; the
non-centered version fixes it. `sampler_diagnostics` makes the checks of
CmdStan's `bin/diagnose` (v10's `diagnose(sm)`) and returns them as values;
`print = true` also shows its report (in the cell's log).

This notebook runs `examples/Diagnose/diagnose.jl` from [CmdStanExamples.jl](https://github.com/StanJulia/CmdStanExamples.jl).
"""

# ╔═╡ 1b723fb6-9c1b-56ca-bb19-bfeb9c9de534
using Pkg

# ╔═╡ af23b836-3312-5879-a883-8ffd27bba9b8
Pkg.activate(expanduser("~/.julia/dev/CmdStanExamplesPluto"))

# ╔═╡ dc73c5d6-2355-5af4-b217-088d4b055215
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
end

# ╔═╡ f347e3b1-1231-5660-bc27-4fd825e004a2
notebook_layout()

# ╔═╡ 97989a48-d776-5e2d-b337-3aeca6f3ad32
TableOfContents()

# ╔═╡ 5223dcd3-c7ad-57aa-b146-578f992a4657
md"""
## The two Stan programs
"""

# ╔═╡ 2c62fbde-106c-5c90-a463-03966ff70049
centered_stan = "
parameters {
  real y;
  vector[9] x;
}
model {
  y ~ normal(0, 3);
  x ~ normal(0, exp(y/2));
}
";

# ╔═╡ 6e74f18d-e622-5127-a1f4-2a4d8d139c55
noncentered_stan = "
parameters {
  real y_raw;
  vector[9] x_raw;
}
transformed parameters {
  real y;
  vector[9] x;
  y = 3.0 * y_raw;
  x = exp(y/2) * x_raw;
}
model {
  y_raw ~ std_normal(); // implies y ~ normal(0, 3)
  x_raw ~ std_normal(); // implies x ~ normal(0, exp(y/2))
}
";

# ╔═╡ d17e32d8-921d-5e6d-9d0a-951c90f4056c
md"""
## Centered
"""

# ╔═╡ 9d35648d-a0d0-5bde-a833-cafb97227de9
funnel_fit1 = stan(StanModel("diagnose_1", centered_stan); seed = 1)

# ╔═╡ 60eefeb2-3603-56f0-bf33-c6e8482c7e9b
d1 = sampler_diagnostics(funnel_fit1; print = true)

# ╔═╡ 8b872016-4a48-54b8-90ae-460e5ab2126e
md"""
## Non-centered
"""

# ╔═╡ b8948844-43e2-5782-8fec-5e9126d5ac11
funnel_fit2 = stan(StanModel("diagnose_2", noncentered_stan); seed = 1)

# ╔═╡ 539c78cc-78bb-59d1-98a5-985bff6a2aa9
d2 = sampler_diagnostics(funnel_fit2; print = true)

# ╔═╡ a7d80c4d-fd99-50ff-8586-fba8fcee466a
md"""
## Effective sample size of `y`
"""

# ╔═╡ 61961d2b-6737-5dec-8b72-0b7832386656
ess_of_y(r) = (s = DataFrame(stan_summary(r)); s[s.name .== "y", :ESS_bulk][1])

# ╔═╡ c079d0cf-99e7-5f29-a925-bf3a754b5cea
(centered = ess_of_y(funnel_fit1), noncentered = ess_of_y(funnel_fit2))

# ╔═╡ 21e05018-dc57-5115-8429-20e2a94058e4
summary_df(funnel_fit2, [:y, :x])

# ╔═╡ 2a4ce39e-d90c-59dc-b598-6895eca1f395
md"""
## The funnel

The centered sampler cannot get into the neck of the funnel (small `y`), and its divergent transitions cluster there.
"""

# ╔═╡ 8891dfa8-a36a-5996-86b4-f64f9556bbb1
let
	df1 = DataFrame(funnel_fit1)
	df2 = DataFrame(funnel_fit2)
	both = vcat(
		DataFrame(x1 = df1[!, "x.1"], y = df1.y, divergent = df1.divergent__,
			parameterization = "centered"),
		DataFrame(x1 = df2[!, "x.1"], y = df2.y, divergent = df2.divergent__,
			parameterization = "non-centered"))
	plt = data(both) *
		mapping(:x1 => "x[1]", :y, col = :parameterization,
			color = :divergent => nonnumeric => "divergent") *
		visual(Scatter; markersize = 4, alpha = 0.5)
	draw(plt; figure = (; size = (950, 420)))
end

# ╔═╡ 039905f1-b18f-5bac-80e5-f80dedbe5aaa
md"""
## Traces of `y`
"""

# ╔═╡ bf7196c5-c48e-56ab-9301-f52af653a671
plot_trace(funnel_fit1, [:y])

# ╔═╡ 16e2458f-b0bb-5891-a6d6-dc59d8670a32
plot_trace(funnel_fit2, [:y])

# ╔═╡ 864094be-4341-5119-a1de-11874fdb35cb
md"""
## Checks
"""

# ╔═╡ 63c438ce-bdcf-5ab0-aab7-6dbaca13eb1c
@testset "funnel" begin
	@test !d1.ok
	@test "y" in d1.high_rhat
	@test d2.ok
	@test ess_of_y(funnel_fit2) > 5 * ess_of_y(funnel_fit1)
end

# ╔═╡ Cell order:
# ╟─15c22307-89c8-531a-b455-a440ce8fc5ef
# ╠═1b723fb6-9c1b-56ca-bb19-bfeb9c9de534
# ╠═af23b836-3312-5879-a883-8ffd27bba9b8
# ╠═dc73c5d6-2355-5af4-b217-088d4b055215
# ╠═f347e3b1-1231-5660-bc27-4fd825e004a2
# ╠═97989a48-d776-5e2d-b337-3aeca6f3ad32
# ╟─5223dcd3-c7ad-57aa-b146-578f992a4657
# ╠═2c62fbde-106c-5c90-a463-03966ff70049
# ╠═6e74f18d-e622-5127-a1f4-2a4d8d139c55
# ╟─d17e32d8-921d-5e6d-9d0a-951c90f4056c
# ╠═9d35648d-a0d0-5bde-a833-cafb97227de9
# ╠═60eefeb2-3603-56f0-bf33-c6e8482c7e9b
# ╟─8b872016-4a48-54b8-90ae-460e5ab2126e
# ╠═b8948844-43e2-5782-8fec-5e9126d5ac11
# ╠═539c78cc-78bb-59d1-98a5-985bff6a2aa9
# ╟─a7d80c4d-fd99-50ff-8586-fba8fcee466a
# ╠═61961d2b-6737-5dec-8b72-0b7832386656
# ╠═c079d0cf-99e7-5f29-a925-bf3a754b5cea
# ╠═21e05018-dc57-5115-8429-20e2a94058e4
# ╟─2a4ce39e-d90c-59dc-b598-6895eca1f395
# ╠═8891dfa8-a36a-5996-86b4-f64f9556bbb1
# ╟─039905f1-b18f-5bac-80e5-f80dedbe5aaa
# ╠═bf7196c5-c48e-56ab-9301-f52af653a671
# ╠═16e2458f-b0bb-5891-a6d6-dc59d8670a32
# ╟─864094be-4341-5119-a1de-11874fdb35cb
# ╠═63c438ce-bdcf-5ab0-aab7-6dbaca13eb1c
