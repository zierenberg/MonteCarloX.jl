@inline _lattice_strides(dims::NTuple{D,Int}) where D =
    ntuple(d -> d == 1 ? 1 : prod(dims[1:d-1]), Val(D))

@inline _site_coords(site, strides, dims::NTuple{D,Int}) where D =
    ntuple(d -> ((site - 1) ÷ strides[d]) % dims[d], Val(D))

@inline _shift(site, coords, strides, dims, d, dir) =
    site + (mod(coords[d] + dir, dims[d]) - coords[d]) * strides[d]

"""
    lattice_partners(dims) -> Vector{NTuple{2D,Int}}

Partner table of a D-dimensional periodic hypercubic lattice, ordered −d, +d per axis, with
exactly 2D neighbors per site — known at compile time, hence the fixed-degree fast path in
[`PairInteraction`](@ref). Not derived from `Graphs.grid`: at L = 2 the + and − neighbor
coincide, and this table lists that bond twice as the PBC convention requires, where a
`SimpleGraph` collapses it to one edge.
"""
function lattice_partners(dims::NTuple{D,Int}) where D
    strides = _lattice_strides(dims)
    nbrs = Vector{NTuple{2D,Int}}(undef, prod(dims))
    for site in eachindex(nbrs)
        coords = _site_coords(site, strides, dims)
        nbrs[site] = ntuple(k -> _shift(site, coords, strides, dims,
                                        (k + 1) ÷ 2, iseven(k) ? 1 : -1), Val(2D))
    end
    return nbrs
end

"""
    oriented_partners(dims) -> (pos, neg)

Direction-resolved partner tables of the same lattice: `pos[i][d]` is site `i`'s neighbor in
the +direction of axis `d`, `neg[i][d]` the one in the −direction. Needed by
[`VisionConeInteraction`](@ref), which a graph cannot serve — edges carry no axis labels.
"""
function oriented_partners(dims::NTuple{D,Int}) where D
    strides = _lattice_strides(dims)
    N = prod(dims)
    pos = Vector{NTuple{D,Int}}(undef, N)
    neg = Vector{NTuple{D,Int}}(undef, N)
    for site in 1:N
        coords = _site_coords(site, strides, dims)
        pos[site] = ntuple(d -> _shift(site, coords, strides, dims, d, 1), Val(D))
        neg[site] = ntuple(d -> _shift(site, coords, strides, dims, d, -1), Val(D))
    end
    return pos, neg
end

"Variable-degree adjacency lists of an arbitrary graph, for `PairInteraction` off the lattice."
graph_partners(g::SimpleGraph) = [collect(Graphs.neighbors(g, i)) for i in 1:nv(g)]

_init_partners(dims::AbstractVector{<:Integer}) = lattice_partners(Tuple(Int.(dims)))
_init_partners(g::SimpleGraph) = graph_partners(g)

_geometry(dims::AbstractVector{<:Integer}) = Tuple(Int.(dims))
_geometry(g::SimpleGraph) = g

"""
    lattice_random_J(dims, rng; dist=randn, directed=false)

Random-J sparse coupling matrix on the bonds of a periodic hypercubic lattice. `directed=true`
draws J_ij and J_ji independently → asymmetric couplings, no Hamiltonian.
"""
function lattice_random_J(dims::NTuple{D,Int}, rng::AbstractRNG; dist=randn, directed=false) where D
    partners = lattice_partners(dims)
    N = prod(dims)
    rows = Int[]; cols = Int[]; vals = Float64[]
    for i in 1:N, j in partners[i]
        j > i || continue
        Jij = Float64(dist(rng))
        Jji = directed ? Float64(dist(rng)) : Jij
        push!(rows, i); push!(cols, j); push!(vals, Jij)
        push!(rows, j); push!(cols, i); push!(vals, Jji)
    end
    return sparse(rows, cols, vals, N, N)
end

"Hopfield couplings J_ij = (1/N) Σ_μ ξ_i^μ ξ_j^μ with zero diagonal, from patterns ξ (N×P)."
function hopfield_J(patterns::AbstractMatrix{<:Integer})
    J = (patterns * transpose(patterns)) ./ size(patterns, 1)
    J[diagind(J)] .= 0
    return sparse(J)
end
